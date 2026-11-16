"""Per-expert temperatures T_k (docs/PLAN.md §7).

An expert's stored output for a point is a row of log-probabilities, logp. Its
distribution at temperature T is softmax(logp / T): T > 1 flattens it (the expert
was too sure), T < 1 sharpens it, T = 1 leaves it as stored. The most likely class
never changes, so a temperature changes no IoU; it changes how far the expert's
confidence can be trusted.

T_k is the single number that gives the labels the highest likelihood (the lowest
NLL, the mean of -ln p(true class)), found with LBFGS on ln T starting from T = 1.
The expert itself stays frozen. The NLL is convex in 1 / T, so there is one minimum.
"""
from __future__ import annotations

import math

import torch

CHUNK = 2**22  # rows per step when the NLL is summed: bounds the working memory, changes no result


def nll_sum(logp: torch.Tensor, target: torch.Tensor, log_temperature: torch.Tensor) -> torch.Tensor:
    """Sum over the rows of -ln softmax(logp / T)[target], with T = exp(log_temperature). Computed in float64."""
    scaled = logp.to(torch.float64) * torch.exp(-log_temperature)
    return -torch.log_softmax(scaled, dim=1).gather(1, target.view(-1, 1)).sum()


def check(logp: torch.Tensor, target: torch.Tensor) -> None:
    if logp.ndim != 2 or target.shape != (len(logp),) or len(logp) == 0:
        raise ValueError(f"expected logp (M, C) and target (M,), got {tuple(logp.shape)} and {tuple(target.shape)}")
    if target.dtype != torch.int64 or int(target.min()) < 0 or int(target.max()) >= logp.shape[1]:
        raise ValueError("target must hold class ids 0..C-1 as int64: pass labelled points only")


def mean_nll(logp: torch.Tensor, target: torch.Tensor, temperature: float, chunk: int = CHUNK) -> float:
    """Mean of -ln softmax(logp / T)[target] over the rows. `logp` is (M, C), `target` (M,) with class ids."""
    check(logp, target)
    log_t = torch.tensor(math.log(temperature), dtype=torch.float64, device=logp.device)
    with torch.no_grad():
        total = sum(float(nll_sum(logp[i:i + chunk], target[i:i + chunk], log_t)) for i in range(0, len(logp), chunk))
    return total / len(logp)


def fit(logp: torch.Tensor, target: torch.Tensor, max_iter: int = 100, chunk: int = CHUNK) -> dict:
    """The temperature with the lowest NLL on (logp, target).

    `logp` is (M, C) in any float type (float16 as stored is fine), `target` is (M,)
    int64 with every entry a class id: pass labelled points only.
    Returns the temperature, the mean NLL at T = 1 and at the fitted T, the number
    of points, and how many times the NLL was evaluated.
    """
    check(logp, target)
    log_t = torch.zeros((), dtype=torch.float64, device=logp.device, requires_grad=True)   # T = 1
    optimizer = torch.optim.LBFGS([log_t], lr=1.0, max_iter=max_iter, tolerance_grad=1e-10, tolerance_change=1e-14,
                                  line_search_fn="strong_wolfe")
    evaluations = 0

    def closure() -> torch.Tensor:
        nonlocal evaluations
        evaluations += 1
        optimizer.zero_grad()
        total = torch.zeros((), dtype=torch.float64, device=logp.device)
        for i in range(0, len(logp), chunk):   # one backward pass per chunk: the gradient adds up, the memory does not
            part = nll_sum(logp[i:i + chunk], target[i:i + chunk], log_t) / len(logp)
            part.backward()
            total += part.detach()
        return total

    optimizer.step(closure)
    temperature = float(torch.exp(log_t.detach()))
    return {"temperature": temperature, "nll_before": mean_nll(logp, target, 1.0, chunk),
            "nll_after": mean_nll(logp, target, temperature, chunk), "points": len(logp), "evaluations": evaluations}
