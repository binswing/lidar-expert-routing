"""The router's per-point inputs (docs/PLAN.md §7).

Thirteen numbers per point, in the order of NAMES. With q_k = softmax(logp_k / T_k),
the distribution of expert k at its temperature:

    per expert   max probability; entropy -sum q ln q; margin (largest minus second largest probability)
    the pair     disagreement (1 if the two most likely classes differ, else 0);
                 Jensen-Shannon divergence between q_1 and q_2 (0 = equal, ln 2 = nothing in common)
    geometry     range sqrt(x^2 + y^2 + z^2) in metres; elevation angle atan2(z, sqrt(x^2 + y^2)) in radians;
                 intensity (the scan's remission value); density ln(1 + number of the scan's points in the
                 point's 0.5 m voxel, the point itself included)
    range expert lost_pixel (1 if a closer point occupies the point's pixel of the range image)

Logarithms are natural. Nothing here looks at a label. Before a model sees the
inputs they are standardised with the mean and standard deviation of router_train
(scripts/fit_feature_stats.py).

The stacking baselines also read the 38 values ln q_k(c) themselves (`log_q_table`).
They are standardised the same way, each with its own mean and standard deviation.

The neighbourhood ablation (RQ2, PLAN §7 and §10, decided 17 Nov) adds 76 inputs per
point (`context`, in the order of CONTEXT_NAMES): for each expert, the mean and the
largest value of q_k(c) over the point's 15 nearest other points of the scan (labelled
or not; router/neighbours.py), for each class c. They are standardised with their own
statistics of router_train (scripts/fit_neighbourhood_stats.py). The router, stacking
(baseline 6) and baseline 7 get them only in that ablation.
"""
from __future__ import annotations

import torch

from protocol import dumps

VOXEL_M = 0.5
EXPERT_FEATURES = ("max_prob", "entropy", "margin")
NAMES = (*(f"{expert}_{name}" for expert in dumps.EXPERTS for name in EXPERT_FEATURES),
         "disagreement", "js_divergence", "range_m", "elevation_rad", "intensity", "log_density", "lost_pixel")
# the groups of inputs that an ablation of PLAN §10 (RQ2) leaves out; lost_pixel belongs to neither
INPUT_GROUPS = {
    "uncertainty": (*(f"{expert}_{name}" for expert in dumps.EXPERTS for name in EXPERT_FEATURES),
                    "disagreement", "js_divergence"),
    "geometry": ("range_m", "elevation_rad", "intensity", "log_density"),
}
_VOXEL_OFFSET, _VOXEL_SPAN = 1 << 20, 1 << 21   # voxel indices are shifted to 0.._VOXEL_SPAN-1 before they are combined
CONTEXT_KINDS = ("mean", "max")   # over the neighbours of a point (the neighbourhood ablation)
CONTEXT_NAMES = tuple(f"{expert}_neighbours_{kind}_q{c:02d}" for expert in dumps.EXPERTS for kind in CONTEXT_KINDS
                      for c in range(dumps.NUM_CLASSES))


def columns_without(group: str) -> list[int]:
    """The indices into NAMES of every input outside `group` (a key of INPUT_GROUPS), in the order of NAMES."""
    if group not in INPUT_GROUPS:
        raise ValueError(f"unknown group of inputs '{group}'; expected one of {sorted(INPUT_GROUPS)}")
    return [index for index, name in enumerate(NAMES) if name not in INPUT_GROUPS[group]]


def tempered(logps: list[torch.Tensor], temperatures: list[float]) -> list[torch.Tensor]:
    """ln softmax(logp_k / T_k) for every expert, float32 (N, C). `logps` are the stored outputs (any float type)."""
    if len(logps) != len(temperatures) or any(not t > 0 for t in temperatures):
        raise ValueError(f"need one positive temperature per expert, got {temperatures} for {len(logps)} experts")
    return [torch.log_softmax(logp.to(torch.float32) / float(t), dim=1) for logp, t in zip(logps, temperatures)]


def entropy(log_q: torch.Tensor) -> torch.Tensor:
    """-sum q ln q per row, from log-probabilities. A class with q = 0 adds nothing."""
    return -(torch.exp(log_q) * log_q.clamp_min(-1e30)).sum(dim=1)


def log_density(xyz: torch.Tensor, voxel: float = VOXEL_M) -> torch.Tensor:
    """ln(1 + n) per point, n = the number of points of the scan in the point's voxel (itself included)."""
    index = torch.floor(xyz.to(torch.float64) / voxel).to(torch.int64) + _VOXEL_OFFSET
    if len(index) and (int(index.min()) < 0 or int(index.max()) >= _VOXEL_SPAN):
        raise ValueError("a coordinate is too far from the sensor to be put into a voxel")
    key = (index[:, 0] * _VOXEL_SPAN + index[:, 1]) * _VOXEL_SPAN + index[:, 2]
    _, inverse, counts = torch.unique(key, return_inverse=True, return_counts=True)
    return torch.log1p(counts[inverse].to(torch.float32))


def compute(log_q: list[torch.Tensor], xyz: torch.Tensor, intensity: torch.Tensor, lost_pixel: torch.Tensor) -> torch.Tensor:
    """The inputs of every point of one scan: float32 (N, 13), columns in the order of NAMES, not standardised.

    `log_q` holds ln q_k for the two experts (see `tempered`), `xyz` is (N, 3) in metres,
    `intensity` and `lost_pixel` are (N,).
    """
    if len(log_q) != 2:
        raise ValueError(f"the pair inputs are defined for two experts, got {len(log_q)}")
    n = len(xyz)
    if any(q.shape[0] != n for q in log_q) or xyz.shape != (n, 3) or intensity.shape != (n,) or lost_pixel.shape != (n,):
        raise ValueError("the experts' outputs, xyz, intensity and lost_pixel must describe the same points")
    columns, probs, entropies = [], [], []
    for q in log_q:
        prob = torch.exp(q)
        top = torch.topk(prob, 2, dim=1).values
        probs.append(prob)
        entropies.append(entropy(q))
        columns += [top[:, 0], entropies[-1], top[:, 0] - top[:, 1]]
    columns.append((log_q[0].argmax(dim=1) != log_q[1].argmax(dim=1)).to(torch.float32))
    mixture = 0.5 * (probs[0] + probs[1])
    mixture_entropy = -(mixture * torch.log(mixture.clamp_min(1e-30))).sum(dim=1)
    columns.append((mixture_entropy - 0.5 * (entropies[0] + entropies[1])).clamp_min(0.0))   # JS = H(m) - mean H(q_k)
    xyz = xyz.to(torch.float32)
    horizontal = torch.sqrt(xyz[:, 0] ** 2 + xyz[:, 1] ** 2)
    columns += [torch.sqrt((xyz**2).sum(dim=1)), torch.atan2(xyz[:, 2], horizontal), intensity.to(torch.float32),
                log_density(xyz), lost_pixel.to(torch.float32)]
    return torch.stack(columns, dim=1)


def range_bin(xyz: torch.Tensor, edges: list[float]) -> torch.Tensor:
    """Index of the range bin of every point, int64 (N,): bin i is [edges[i], edges[i+1]) of the 3D distance.

    The same rule as eval/metrics.py `range_bin`, on the device of `xyz`.
    """
    distance = torch.sqrt((xyz.to(torch.float64) ** 2).sum(dim=1))
    inner = torch.tensor(list(edges[1:-1]), dtype=torch.float64, device=xyz.device)
    return torch.bucketize(distance, inner, right=True)


def context(log_q: list[torch.Tensor], index: torch.Tensor) -> torch.Tensor:
    """The 76 neighbourhood inputs of every point, float32 (N, 76) in the order of CONTEXT_NAMES, not standardised.

    `log_q` holds ln q_k of every point for the two experts (see `tempered`); row i of `index` (N, k) holds the
    indices of point i's neighbours (router/neighbours.py `every_point`). Per expert: the mean over the neighbours
    of q_k(c), then the largest q_k(c) among them, for each class c.
    """
    if len(log_q) != len(dumps.EXPERTS):
        raise ValueError(f"the neighbourhood inputs are defined for {len(dumps.EXPERTS)} experts, got {len(log_q)}")
    n = len(index)
    if index.ndim != 2 or any(q.shape[0] != n for q in log_q):
        raise ValueError("the experts' outputs and the neighbours must describe the same points")
    if n and (int(index.min()) < 0 or int(index.max()) >= n):
        raise ValueError("a neighbour index points outside the scan")
    index = index.to(torch.int64)
    columns = []
    for q in log_q:
        around = torch.exp(q.to(torch.float32))[index]       # (N, k, C)
        columns += [around.mean(dim=1), around.amax(dim=1)]
    return torch.cat(columns, dim=1)


def log_q_table(log_q: list[torch.Tensor]) -> torch.Tensor:
    """(N, K * C): ln q_k(c), expert after expert in the order of dumps.EXPERTS, classes in train-id order."""
    return torch.cat(log_q, dim=1)


class Statistics:
    """Mean, standard deviation, smallest and largest value of every column over many scans, summed in float64."""

    def __init__(self, size: int = len(NAMES), device: str | torch.device = "cpu"):
        self.size = size
        self.points = 0
        self.total = torch.zeros(size, dtype=torch.float64, device=device)
        self.squares = torch.zeros(size, dtype=torch.float64, device=device)
        self.low = torch.full((size,), float("inf"), dtype=torch.float64, device=device)
        self.high = torch.full((size,), float("-inf"), dtype=torch.float64, device=device)

    def add(self, features: torch.Tensor) -> None:
        if features.ndim != 2 or features.shape[1] != self.size:
            raise ValueError(f"expected (N, {self.size}) inputs, got {tuple(features.shape)}")
        if not torch.isfinite(features).all():
            raise ValueError("an input is NaN or infinite")
        values = features.to(torch.float64)
        self.points += len(values)
        self.total += values.sum(dim=0)
        self.squares += (values**2).sum(dim=0)
        self.low = torch.minimum(self.low, values.min(dim=0).values)
        self.high = torch.maximum(self.high, values.max(dim=0).values)

    def result(self) -> dict:
        """Plain lists, one entry per column. The standard deviation is the one of all points (divided by N)."""
        if not self.points:
            raise ValueError("no point was added")
        mean = self.total / self.points
        std = torch.sqrt((self.squares / self.points - mean**2).clamp_min(0.0))
        return {"points": self.points, "mean": mean.tolist(), "std": std.tolist(),
                "min": self.low.tolist(), "max": self.high.tolist()}


def standardise(features: torch.Tensor, mean, std) -> torch.Tensor:
    """(features - mean) / std per column. An input that never varies (std 0) becomes 0."""
    mean = torch.as_tensor(mean, dtype=torch.float32, device=features.device)
    std = torch.as_tensor(std, dtype=torch.float32, device=features.device)
    return (features - mean) / torch.where(std > 0, std, torch.ones_like(std))
