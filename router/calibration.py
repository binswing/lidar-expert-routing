"""Post-hoc calibration of a method's per-point class distribution (docs/PLAN.md §7, §8 baseline 8, §9, §10 RQ4).

A calibrator changes how sure a method is, never what it predicts. It divides the
method's log-probabilities by a positive temperature T, which may differ from point
to point, and renormalises:

    ln p_cal = log_softmax(ln p / T),   that is p_cal proportional to p^(1/T)

T > 1 flattens the distribution (the method was too sure), T < 1 sharpens it.
Dividing by a positive number keeps the order of the classes, so the most likely
class, and with it every IoU, stays the same. The three calibrators differ in what T
depends on:

    global   one T for every point: temperature scaling (Guo et al., ICML 2017)                1 parameter
    depts    T = T_j (k r + b), j = 1 where the entropy of p is below 0.3, j = 2 elsewhere:      4 parameters
             depth-aware scaling, DeptS (Kong et al., Calib3D), the form of `Depth_Aware_Scaling`
             in calib_model.py of github.com/worldbench/Calib3D (Apache-2.0, commit 88b73ec),
             with its start values T_1 = 1, T_2 = 0.9, k = 0.1, b = 0 and its threshold
    head     T = softplus(g(r, density)) + 0.05, g an MLP 2 -> 16 -> 1 with ReLU (PLAN §7)      65 parameters

r is the point's 3D distance from the sensor in metres; density is the router input
ln(1 + the number of the scan's points in the point's 0.5 m voxel) (router/features.py);
the entropy is -sum p ln p of the method's own distribution, before calibration. The
head reads r and density standardised with their mean and standard deviation over the
points it is fitted on; its last layer starts at zero with the bias that gives T = 1,
so before the fit it leaves the method as it is.

Two choices of ours (PLAN §16, 18 Nov). DeptS's temperature is kept at 0.05 or more,
the floor of the head: Calib3D has no floor, and a straight line in r fitted on points
up to 50 m could reach zero or below farther out and turn the order of the classes
round. And all three calibrators are fitted the same way, so that they differ only in
their form: full batch, LBFGS, the mean NLL over the labelled points with p clamped at
nll_eps as in the metric (§9), in float64 (the NLL of each point in float32 while fitting). Calib3D instead trains DeptS with AdamW on
all misclassified points and about half of the correct ones, and keeps the model with
the best ECE on a separate split, which this protocol does not have.
"""
from __future__ import annotations

import math
import time

import torch
from torch import nn

from router import features

KINDS = ("global", "depts", "head")
LABELS = {"global": "global temperature", "depts": "DeptS", "head": "calibration head"}
FLOOR = 0.05                      # the smallest temperature of the head (PLAN §7) and, by our choice, of DeptS
DEPTS_THRESHOLD = 0.3             # Calib3D's default: the entropy (nats) below which T_1 applies
DEPTS_START = {"t1": 1.0, "t2": 0.9, "k": 0.1, "b": 0.0}   # Calib3D's start values
HEAD_HIDDEN, HEAD_SEED = 16, 0
MAX_ITERATIONS = {"global": 100, "depts": 300, "head": 500}
FIT_DTYPE = torch.float32         # the per-point NLL inside a fit; sums, parameters and every reported NLL are float64
TOLERANCE_CHANGE, TOLERANCE_GRAD = 1e-10, 1e-7   # LBFGS stops when the mean NLL changes less, or the gradient is smaller
ROUND, ROUND_GAIN = 50, 1e-5      # and a fit stops when ROUND or more iterations lower the mean NLL by less than this
CHUNK = 2**21                     # rows per piece when the NLL is summed: bounds the working memory, changes no result
LOG_P_FLOOR = -1.0e4              # ln p of a class with p = 0 (see `calibrate`); exp(-1e4 / T) is 0 for any T below 1000
DTYPE = torch.float64
SOURCE = {"depts": "Depth_Aware_Scaling in calib_model.py, github.com/worldbench/Calib3D, commit "
                   "88b73ec9f796312b0d2732124e8c85770259063c (Apache-2.0)"}


class Global(nn.Module):
    """One temperature for every point, kept positive by fitting its logarithm."""

    kind = "global"

    def __init__(self):
        super().__init__()
        self.log_temperature = nn.Parameter(torch.zeros((), dtype=DTYPE))

    def temperature(self, range_m: torch.Tensor, density: torch.Tensor, entropy: torch.Tensor) -> torch.Tensor:
        return torch.exp(self.log_temperature).expand(len(range_m))

    def describe(self) -> dict:
        return {"temperature": float(torch.exp(self.log_temperature.detach()))}

    def load(self, values: dict) -> None:
        with torch.no_grad():
            self.log_temperature.fill_(math.log(values["temperature"]))


class DeptS(nn.Module):
    """T = T_j (k r + b), T_1 where the entropy is below the threshold and T_2 elsewhere, never below FLOOR."""

    kind = "depts"

    def __init__(self, threshold: float = DEPTS_THRESHOLD, start: dict = DEPTS_START):
        super().__init__()
        self.threshold = float(threshold)
        self.t1, self.t2, self.k, self.b = (nn.Parameter(torch.tensor(float(start[name]), dtype=DTYPE))
                                            for name in ("t1", "t2", "k", "b"))

    def temperature(self, range_m: torch.Tensor, density: torch.Tensor, entropy: torch.Tensor) -> torch.Tensor:
        factor = torch.where(entropy < self.threshold, self.t1, self.t2)
        return (factor * (self.k * range_m + self.b)).clamp_min(FLOOR)

    def describe(self) -> dict:
        return {"threshold": self.threshold, **{name: float(getattr(self, name).detach()) for name in ("t1", "t2", "k", "b")}}

    def load(self, values: dict) -> None:
        with torch.no_grad():
            for name in ("t1", "t2", "k", "b"):
                getattr(self, name).fill_(float(values[name]))
        self.threshold = float(values["threshold"])


class Head(nn.Module):
    """T = softplus(MLP 2 -> 16 -> 1 of the standardised r and density) + FLOOR; T = 1 everywhere before fitting."""

    kind = "head"

    def __init__(self, mean=(0.0, 0.0), std=(1.0, 1.0), hidden: int = HEAD_HIDDEN, seed: int = HEAD_SEED):
        super().__init__()
        with torch.random.fork_rng(devices=[]):   # the first layer is drawn from `seed`; the caller's random state stays
            torch.manual_seed(seed)
            self.net = nn.Sequential(nn.Linear(2, hidden), nn.ReLU(), nn.Linear(hidden, 1)).to(DTYPE)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, math.log(math.expm1(1.0 - FLOOR)))   # softplus(bias) + FLOOR = 1
        std = [s if s > 0 else 1.0 for s in std]
        self.register_buffer("mean", torch.tensor([float(m) for m in mean], dtype=DTYPE))
        self.register_buffer("std", torch.tensor([float(s) for s in std], dtype=DTYPE))
        self.hidden, self.seed = hidden, seed

    @classmethod
    def for_points(cls, range_m: torch.Tensor, density: torch.Tensor) -> "Head":
        """A head whose inputs are standardised with the mean and standard deviation of these points."""
        both = torch.stack([range_m, density], dim=1).to(DTYPE)
        return cls(both.mean(dim=0).tolist(), both.std(dim=0, unbiased=False).tolist()).to(range_m.device)

    def temperature(self, range_m: torch.Tensor, density: torch.Tensor, entropy: torch.Tensor) -> torch.Tensor:
        z = (torch.stack([range_m, density], dim=1).to(DTYPE) - self.mean) / self.std
        return nn.functional.softplus(self.net(z).squeeze(1)) + FLOOR

    def describe(self) -> dict:
        return {"hidden": self.hidden, "seed": self.seed, "input_mean": self.mean.tolist(), "input_std": self.std.tolist(),
                "state": {name: value.detach().cpu().tolist() for name, value in self.net.state_dict().items()}}

    def load(self, values: dict) -> None:
        self.net.load_state_dict({name: torch.tensor(value, dtype=DTYPE) for name, value in values["state"].items()})
        with torch.no_grad():
            self.mean.copy_(torch.tensor(values["input_mean"], dtype=DTYPE))
            self.std.copy_(torch.tensor(values["input_std"], dtype=DTYPE))


def build(kind: str, range_m: torch.Tensor | None = None, density: torch.Tensor | None = None) -> nn.Module:
    """A calibrator at its start. The head needs the points it will be fitted on, for its input statistics."""
    if kind not in KINDS:
        raise ValueError(f"unknown calibrator '{kind}'; expected one of {KINDS}")
    if kind == "head":
        if range_m is None or density is None:
            raise ValueError("the head needs the points it is fitted on")
        return Head.for_points(range_m, density)
    return (Global() if kind == "global" else DeptS()).to(DTYPE)


def from_dict(values: dict, device: str | torch.device = "cpu") -> nn.Module:
    """A fitted calibrator again, from what `to_dict` gave."""
    kind = values["kind"]
    if kind == "head":
        model = Head(values["input_mean"], values["input_std"], values["hidden"], values["seed"])
    else:
        model = build(kind)
    model.load(values)
    return model.to(device)


def to_dict(model: nn.Module) -> dict:
    return {"kind": model.kind, **model.describe()}


def entropy(log_p: torch.Tensor) -> torch.Tensor:
    """-sum p ln p of every row, float64: what DeptS reads."""
    return features.entropy(log_p.to(DTYPE))


def calibrate(log_p: torch.Tensor, temperature: torch.Tensor) -> torch.Tensor:
    """ln p_cal = log_softmax(ln p / T), float64 (M, C); `temperature` (M,) is positive.

    A class with p = 0 (ln p = -inf) is taken at ln p = LOG_P_FLOOR, whose share stays 0 at any temperature the
    calibrators reach; without it the gradient of -inf / T is not a number.
    """
    return torch.log_softmax(log_p.to(DTYPE).clamp_min(LOG_P_FLOOR) / temperature.to(DTYPE).unsqueeze(1), dim=1)


def apply(model: nn.Module, log_p: torch.Tensor, range_m: torch.Tensor, density: torch.Tensor) -> torch.Tensor:
    """The calibrated log-probabilities of M points. No label is read."""
    with torch.no_grad():
        return calibrate(log_p, model.temperature(range_m.to(DTYPE), density.to(DTYPE), entropy(log_p)))


def _nll_sum(model, log_p, target, range_m, density, entropy_, log_eps: float, dtype=DTYPE) -> torch.Tensor:
    temperature = model.temperature(range_m, density, entropy_).to(dtype).unsqueeze(1)
    scaled = torch.log_softmax(log_p.to(dtype).clamp_min(LOG_P_FLOOR) / temperature, dim=1)
    picked = scaled.gather(1, target.view(-1, 1)).squeeze(1).to(DTYPE)
    return -picked.clamp_min(log_eps).sum()


def _check(log_p: torch.Tensor, target: torch.Tensor, range_m: torch.Tensor, density: torch.Tensor) -> None:
    m = len(target)
    if log_p.ndim != 2 or log_p.shape[0] != m or range_m.shape != (m,) or density.shape != (m,) or m == 0:
        raise ValueError(f"expected log_p (M, C) and target, range_m, density (M,), got {tuple(log_p.shape)}, "
                         f"{tuple(target.shape)}, {tuple(range_m.shape)}, {tuple(density.shape)}")
    if target.dtype != torch.int64 or int(target.min()) < 0 or int(target.max()) >= log_p.shape[1]:
        raise ValueError("target must hold class ids 0..C-1 as int64: pass labelled points only")


def mean_nll(model: nn.Module | None, log_p: torch.Tensor, target: torch.Tensor, range_m: torch.Tensor,
             density: torch.Tensor, eps: float, chunk: int = CHUNK, entropy_: torch.Tensor | None = None) -> float:
    """The mean NLL of the calibrated points, p clamped at `eps` (the metric of §9). `model` None: the method as it is."""
    _check(log_p, target, range_m, density)
    total = 0.0
    with torch.no_grad():
        for i in range(0, len(target), chunk):
            part = slice(i, i + chunk)
            if model is None:
                picked = torch.log_softmax(log_p[part].to(DTYPE), dim=1).gather(1, target[part].view(-1, 1))
                total += float(-picked.clamp_min(math.log(eps)).sum())
            else:
                e = entropy(log_p[part]) if entropy_ is None else entropy_[part]
                total += float(_nll_sum(model, log_p[part], target[part], range_m[part].to(DTYPE),
                                        density[part].to(DTYPE), e, math.log(eps)))
    return total / len(target)


def fit(kind: str, log_p: torch.Tensor, target: torch.Tensor, range_m: torch.Tensor, density: torch.Tensor, eps: float,
        max_iter: int | None = None, chunk: int = CHUNK, log=None, dtype=FIT_DTYPE) -> dict:
    """Fit one calibrator by the mean NLL of every row: full batch, LBFGS with a strong Wolfe line search.

    `log_p` is (M, C) (float64 keeps the method's own ranking of the classes exactly), `target` (M,) int64
    class ids (labelled points only), `range_m` and `density` (M,). Returns the fitted model, its parameters
    (`to_dict`), the mean NLL at its start and after the fit, the number of evaluations and of LBFGS
    iterations, why it stopped, whether it reached the cap of iterations (then it may not have settled), the
    largest gradient at the end, the seconds, and the temperatures it gives these points (smallest, mean, largest,
    and for DeptS how many are held at the floor). `log(line)`, if given, gets the NLL every 100 evaluations.
    The NLL of each point is computed in `dtype` while fitting (float32 is many times faster on the GPU and
    changes the fitted values far less than they matter); the sums, the parameters and the NLL values returned
    are float64.

    LBFGS runs in rounds of up to ROUND iterations, keeping what it learnt of the curvature from round to round.
    The fit stops when LBFGS stops by itself (its tolerances), when the iterations since the NLL was last
    measured, ROUND or more, lowered it by less than ROUND_GAIN, or at `max_iter` iterations. The head, a small ReLU network, otherwise goes on for hundreds of iterations
    that each lower the NLL by about 2e-7.
    """
    _check(log_p, target, range_m, density)
    max_iter = MAX_ITERATIONS[kind] if max_iter is None else max_iter
    started = time.time()
    range_m, density = range_m.to(DTYPE), density.to(DTYPE)
    entropies = torch.cat([entropy(log_p[i:i + chunk]) for i in range(0, len(target), chunk)])
    model = build(kind, range_m, density).to(log_p.device)
    log_eps = math.log(eps)
    start = mean_nll(model, log_p, target, range_m, density, eps, chunk, entropies)
    parameters = list(model.parameters())
    optimizer = torch.optim.LBFGS(parameters, lr=1.0, max_iter=max_iter, tolerance_grad=TOLERANCE_GRAD,
                                  tolerance_change=TOLERANCE_CHANGE, history_size=20, line_search_fn="strong_wolfe")
    evaluations = 0

    def closure() -> torch.Tensor:
        nonlocal evaluations
        evaluations += 1
        optimizer.zero_grad()
        total = torch.zeros((), dtype=DTYPE, device=log_p.device)
        for i in range(0, len(target), chunk):   # one backward pass per piece: the gradient adds up, the memory does not
            part = slice(i, i + chunk)
            piece = _nll_sum(model, log_p[part], target[part], range_m[part], density[part], entropies[part], log_eps,
                             dtype)
            piece = piece / len(target)
            piece.backward()
            total += piece.detach()
        if log is not None and evaluations % 100 == 0:
            log(f"    {LABELS[kind]}: {evaluations} evaluations, NLL {float(total):.6f}")
        return total

    group, iterations, stopped = optimizer.param_groups[0], 0, "cap"
    anchor = (0, float(closure()))                             # (iterations, NLL) from which the gain is measured
    rounds = [[0, evaluations, anchor[1]]]                     # iterations, evaluations, NLL after each round
    while iterations < max_iter:
        size = min(ROUND, max_iter - iterations)
        group["max_iter"], group["max_eval"] = size, size * 5 // 4
        evaluated = evaluations
        optimizer.step(closure)
        state = optimizer.state[parameters[0]]
        done, iterations = int(state["n_iter"]) - iterations, int(state["n_iter"])
        evaluated = evaluations - evaluated                    # in this round (LBFGS counts them over all rounds)
        after = float(closure())                               # the NLL and the gradient where the round ended
        rounds.append([iterations, evaluations, after])
        if done < size and evaluated < group["max_eval"]:      # neither cap of the round stopped it: LBFGS did
            stopped = "its own tolerances"
            break
        if iterations - anchor[0] >= ROUND:                    # a round can end early, at its cap of evaluations
            if anchor[1] - after < ROUND_GAIN:
                stopped = f"{iterations - anchor[0]} iterations lowered the NLL by less than {ROUND_GAIN:g}"
                break
            anchor = (iterations, after)
    capped = stopped == "cap"
    largest = max(float(p.grad.abs().max()) for p in parameters)
    with torch.no_grad():
        temperatures = torch.cat([model.temperature(range_m[i:i + chunk], density[i:i + chunk], entropies[i:i + chunk])
                                  for i in range(0, len(target), chunk)])
    spread = {"smallest": float(temperatures.min()), "mean": float(temperatures.mean()),
              "largest": float(temperatures.max())}
    if kind == "depts":
        spread["at_floor"] = int((temperatures <= FLOOR).sum())
        spread["below_threshold"] = int((entropies < model.threshold).sum())
    return {"model": model, "parameters": to_dict(model), "nll_start": start,
            "nll_fitted": mean_nll(model, log_p, target, range_m, density, eps, chunk, entropies),
            "points": len(target), "evaluations": evaluations, "iterations": iterations, "stopped": stopped,
            "reached_cap": capped, "rounds": rounds,
            "max_iterations": max_iter, "largest_gradient": largest, "temperatures": spread,
            "seconds": round(time.time() - started, 1)}


def settings() -> dict:
    """What decides a fit, for the recipe of a stored result."""
    return {"kinds": list(KINDS), "floor": FLOOR, "depts_threshold": DEPTS_THRESHOLD, "depts_start": DEPTS_START,
            "depts_source": SOURCE["depts"], "head": f"softplus(MLP 2 -> {HEAD_HIDDEN} -> 1, ReLU) + {FLOOR}, inputs "
            "r and density standardised over the fitted points, last layer from zero with T = 1, first layer drawn "
            f"with seed {HEAD_SEED}", "max_iterations": MAX_ITERATIONS,
            "fit": "full batch LBFGS (strong Wolfe), mean NLL of the labelled points with p clamped at nll_eps; "
                   f"per-point NLL in {str(FIT_DTYPE).replace('torch.', '')}, sums and parameters in float64",
            "tolerance_change": TOLERANCE_CHANGE, "tolerance_grad": TOLERANCE_GRAD,
            "rounds": f"stop when {ROUND} or more iterations lower the mean NLL by less than {ROUND_GAIN:g}"}
