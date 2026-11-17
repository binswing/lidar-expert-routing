"""What a trained router does with its weights on a split (docs/PLAN.md §10, RQ3).

Summed over every scored point:

    the mean weight of each expert, over all points and per range bin;
    the same, split by which expert's most likely class was the true one ("both
    right", "only spunet right", "only cenet right", "neither right"), with the
    share of points where each expert got the larger weight and the share where the
    fused prediction was right;
    a histogram of the first expert's weight.

The split by outcome shows whether the router sends a point to the expert that is
right there, which is what the routing loss asks of it.
"""
from __future__ import annotations

import numpy as np
import torch

from protocol import dumps


class RoutingSummary:
    def __init__(self, edges: list[float], experts: tuple[str, ...] = dumps.EXPERTS, histogram_bins: int = 10):
        if len(experts) != 2:
            raise ValueError(f"the summary by outcome is defined for two experts, got {experts}")
        self.edges, self.experts, self.histogram_bins = list(edges), tuple(experts), histogram_bins
        self.outcomes = ("both_right", f"only_{experts[0]}_right", f"only_{experts[1]}_right", "neither_right")
        bins = len(self.edges) - 1
        self.bin_points = np.zeros(bins, dtype=np.int64)
        self.bin_weight = np.zeros((bins, 2))
        self.outcome_points = np.zeros(4, dtype=np.int64)
        self.outcome_weight = np.zeros((4, 2))
        self.outcome_larger = np.zeros((4, 2), dtype=np.int64)     # points where expert k has the larger weight
        self.outcome_fused_right = np.zeros(4, dtype=np.int64)
        self.histogram = np.zeros(histogram_bins, dtype=np.int64)

    @torch.no_grad()
    def add(self, weights: torch.Tensor, log_q: torch.Tensor, target: torch.Tensor, range_bin: torch.Tensor,
            pred: torch.Tensor) -> None:
        """One scan's labelled points: `weights` (N, 2), `log_q` (N, 2, C), `target`, `range_bin` and the fused
        prediction `pred`, each (N,)."""
        n = len(target)
        if weights.shape != (n, 2) or log_q.shape[:2] != (n, 2) or range_bin.shape != (n,) or pred.shape != (n,):
            raise ValueError("weights, log_q, target, range_bin and pred must describe the same points")
        weights = weights.to(torch.float64)
        right = log_q.argmax(dim=2) == target.view(-1, 1)
        outcome = torch.where(right[:, 0] & right[:, 1], 0, torch.where(right[:, 0], 1, torch.where(right[:, 1], 2, 3)))
        larger = torch.stack([weights[:, 0] > weights[:, 1], weights[:, 1] > weights[:, 0]], dim=1).to(torch.float64)
        fused_right = (pred == target).to(torch.float64)

        def per(index: torch.Tensor, size: int, values: torch.Tensor | None = None) -> np.ndarray:
            return torch.bincount(index, weights=values, minlength=size).cpu().numpy()

        bins = len(self.edges) - 1
        self.bin_points += per(range_bin, bins)
        self.outcome_points += per(outcome, 4)
        self.outcome_fused_right += np.rint(per(outcome, 4, fused_right)).astype(np.int64)
        for k in range(2):
            self.bin_weight[:, k] += per(range_bin, bins, weights[:, k])
            self.outcome_weight[:, k] += per(outcome, 4, weights[:, k])
            self.outcome_larger[:, k] += np.rint(per(outcome, 4, larger[:, k])).astype(np.int64)
        cell = torch.clamp((weights[:, 0] * self.histogram_bins).to(torch.int64), max=self.histogram_bins - 1)
        self.histogram += per(cell, self.histogram_bins)

    def result(self) -> dict:
        """Plain JSON values. A mean or a share over no point is None."""
        def mean(total: np.ndarray, points: int) -> dict:
            return {expert: float(total[k] / points) if points else None for k, expert in enumerate(self.experts)}

        def share(part: int, points: int) -> float | None:
            return float(part / points) if points else None

        total = int(self.bin_points.sum())
        return {
            "experts": list(self.experts), "points": total,
            "mean_weight": mean(self.bin_weight.sum(axis=0), total),
            "range_bins": [{"from_m": self.edges[i], "to_m": None if np.isinf(self.edges[i + 1]) else self.edges[i + 1],
                            "points": int(self.bin_points[i]), "mean_weight": mean(self.bin_weight[i], int(self.bin_points[i]))}
                           for i in range(len(self.edges) - 1)],
            "outcomes": {name: {"points": int(self.outcome_points[i]), "share_of_points": share(int(self.outcome_points[i]), total),
                                "mean_weight": mean(self.outcome_weight[i], int(self.outcome_points[i])),
                                "larger_weight_on": {expert: share(int(self.outcome_larger[i, k]), int(self.outcome_points[i]))
                                                     for k, expert in enumerate(self.experts)},
                                "fused_right": share(int(self.outcome_fused_right[i]), int(self.outcome_points[i]))}
                         for i, name in enumerate(self.outcomes)},
            "weight_histogram": {"expert": self.experts[0],
                                 "edges": [i / self.histogram_bins for i in range(self.histogram_bins + 1)],
                                 "points": self.histogram.tolist()},
        }
