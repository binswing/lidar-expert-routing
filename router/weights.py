"""The fitted weights of baselines 4 and 5 (docs/PLAN.md §8).

    baseline 4, class-wise static weights   p(c) proportional to sum_k a_kc q_k(c), a softmax over the experts per class
    baseline 5, global learned weights      p(c) = sum_k w_k q_k(c), a softmax over the experts

q_k is expert k's distribution at its temperature, softmax(logp_k / T_k), as for the
router (PLAN §7). Both are "fitted by NLL" (§8): the weights that give the labelled
points of router_train the highest likelihood, the experts frozen. The fit is
deterministic: full batch over every labelled point, LBFGS on the logits of the
weights, from all logits 0, which is the mean of probabilities (baseline 2). So
there is no seed; a second fit gives the same weights.

A class with no labelled point in the fit data keeps the weights 1/K of the mean of
probabilities (18 Nov, PLAN §16): no label says which expert to trust for it, and
fitting it anyway only pushes its weights towards 0 or 1 without end (through the
renormalisation), so the fit could never settle.

router/fusion.py applies fitted weights to a scan with numpy; this module fits them
(needs torch). The two compute the same distribution (tests/test_weights.py).
"""
from __future__ import annotations

import torch
from torch import nn

METHODS = {"class_weights": "baseline 4, class-wise static weights", "global_weights": "baseline 5, global learned weights"}
CHUNK = 2**21  # rows per piece when the NLL is summed: bounds the working memory, changes no result
MAX_ITERATIONS = 300
FIT_SETTINGS = {"max_iterations": MAX_ITERATIONS, "optimizer": "LBFGS, strong Wolfe line search, from all logits 0",
                "classes_without_points": "weights fixed at 1/K, not fitted"}


class ClassWeights(nn.Module):
    """Baseline 4: one weight per expert and class, the weights of a class summing to 1."""

    def __init__(self, experts: int = 2, classes: int = 19):
        super().__init__()
        self.logits = nn.Parameter(torch.zeros(experts, classes, dtype=torch.float64))
        self.register_buffer("fixed", torch.zeros(classes, dtype=torch.bool))   # classes whose weights stay 1/K

    def used_logits(self) -> torch.Tensor:
        return torch.where(self.fixed.unsqueeze(0), torch.zeros_like(self.logits), self.logits)

    def weights(self) -> torch.Tensor:
        """(K, C): a_kc."""
        return torch.softmax(self.used_logits(), dim=0)

    def log_prob(self, log_q: torch.Tensor) -> torch.Tensor:
        """(M, C) ln p from the experts' ln q, (M, K, C)."""
        mixed = torch.logsumexp(torch.log_softmax(self.used_logits(), dim=0).unsqueeze(0) + log_q, dim=1)
        return torch.log_softmax(mixed, dim=1)


class GlobalWeights(nn.Module):
    """Baseline 5: one weight per expert, summing to 1."""

    def __init__(self, experts: int = 2, classes: int = 19):
        super().__init__()
        self.logits = nn.Parameter(torch.zeros(experts, dtype=torch.float64))

    def weights(self) -> torch.Tensor:
        """(K,): w_k."""
        return torch.softmax(self.logits, dim=0)

    def log_prob(self, log_q: torch.Tensor) -> torch.Tensor:
        return torch.logsumexp(torch.log_softmax(self.logits, dim=0).view(1, -1, 1) + log_q, dim=1)


def build(method: str, experts: int = 2, classes: int = 19) -> nn.Module:
    if method == "class_weights":
        return ClassWeights(experts, classes)
    if method == "global_weights":
        return GlobalWeights(experts, classes)
    raise ValueError(f"unknown method {method!r}; expected one of {list(METHODS)}")


def tempered(logps: list[torch.Tensor], temperatures: list[float], start: int, stop: int) -> torch.Tensor:
    """(m, K, C) ln softmax(logp_k / T_k) of rows start..stop, in float64."""
    return torch.stack([torch.log_softmax(logp[start:stop].to(torch.float64) / t, dim=1)
                        for logp, t in zip(logps, temperatures)], dim=1)


def check(logps: list[torch.Tensor], target: torch.Tensor, temperatures: list[float]) -> None:
    rows = len(target)
    if not logps or any(logp.ndim != 2 or logp.shape != logps[0].shape or len(logp) != rows for logp in logps) or rows == 0:
        raise ValueError("expected one (M, C) array of log-probabilities per expert and a target (M,), M > 0")
    if len(temperatures) != len(logps) or not all(t > 0 for t in temperatures):
        raise ValueError(f"expected one positive temperature per expert, got {temperatures}")
    if target.dtype != torch.int64 or int(target.min()) < 0 or int(target.max()) >= logps[0].shape[1]:
        raise ValueError("target must hold class ids 0..C-1 as int64: pass labelled points only")


def nll_sum(model: nn.Module, logps: list[torch.Tensor], target: torch.Tensor, temperatures: list[float],
            start: int, stop: int) -> torch.Tensor:
    log_p = model.log_prob(tempered(logps, temperatures, start, stop))
    return -log_p.gather(1, target[start:stop].view(-1, 1)).sum()


def mean_nll(model: nn.Module, logps: list[torch.Tensor], target: torch.Tensor, temperatures: list[float],
             chunk: int = CHUNK) -> float:
    """Mean of -ln p(true class) over the rows."""
    check(logps, target, temperatures)
    with torch.no_grad():
        total = sum(float(nll_sum(model, logps, target, temperatures, i, i + chunk)) for i in range(0, len(target), chunk))
    return total / len(target)


def fit(method: str, logps: list[torch.Tensor], target: torch.Tensor, temperatures: list[float],
        max_iter: int = MAX_ITERATIONS, chunk: int = CHUNK, log=None) -> dict:
    """Fit the weights of `method` by NLL on every row.

    `logps` holds one (M, C) tensor per expert, as stored (float16 is fine), `target` (M,) int64 class ids
    (labelled points only), `temperatures` one T_k per expert. Returns the model, its weights as plain lists,
    the mean NLL at the start (the mean of probabilities) and after the fit, the number of evaluations and of
    LBFGS iterations, whether the iterations reached `max_iter` (then the fit may not have settled), the largest
    gradient at the end, and the classes whose weights were fixed. `log(line)`, if given, gets the NLL every
    25 evaluations.
    """
    check(logps, target, temperatures)
    model = build(method, len(logps), logps[0].shape[1]).to(logps[0].device)
    fixed = []
    if method == "class_weights":
        model.fixed = torch.bincount(target, minlength=logps[0].shape[1]) == 0
        fixed = torch.nonzero(model.fixed).flatten().cpu().tolist()
    start = mean_nll(model, logps, target, temperatures, chunk)
    optimizer = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=max_iter, tolerance_grad=1e-9, tolerance_change=1e-12,
                                  history_size=20, line_search_fn="strong_wolfe")
    evaluations = 0

    def closure() -> torch.Tensor:
        nonlocal evaluations
        evaluations += 1
        optimizer.zero_grad()
        total = torch.zeros((), dtype=torch.float64, device=target.device)
        for i in range(0, len(target), chunk):   # one backward pass per piece: the gradient adds up, the memory does not
            part = nll_sum(model, logps, target, temperatures, i, i + chunk) / len(target)
            part.backward()
            total += part.detach()
        if log is not None and evaluations % 25 == 0:
            log(f"    {evaluations} evaluations: NLL {float(total):.6f}")
        return total

    optimizer.step(closure)
    state = optimizer.state[model.logits]
    iterations = int(state["n_iter"])
    # LBFGS also stops after max_eval evaluations of the NLL (by default 1.25 times max_iter): that is a cap too
    capped = iterations >= max_iter or int(state["func_evals"]) >= optimizer.defaults["max_eval"]
    closure()                                                  # the gradient at the end
    largest = float(model.logits.grad.abs().max())
    return {"model": model, "weights": model.weights().detach().cpu().tolist(), "nll_start": start,
            "nll_fitted": mean_nll(model, logps, target, temperatures, chunk), "points": len(target),
            "evaluations": evaluations - 1, "iterations": iterations, "reached_cap": capped,
            "largest_gradient": largest, "fixed_classes": fixed}
