"""The learned fusion models (docs/PLAN.md §7, §8).

Stacking (baseline 6): a small network reads, for every point, both experts'
log-probabilities and all router inputs, and outputs the class scores itself.

    x = [ln q_1 (19), ln q_2 (19), the 13 router inputs], every column standardised
    logits = MLP(x),   MLP: 51 -> 128 -> 128 -> 19 with ReLU

Residual stacking (baseline 6b): the same network corrects the mean of the experts'
log-probabilities instead of replacing it,

    logits = mean_k ln q_k + MLP(x)

and its last layer starts at zero, so before training it is exactly baseline 3 (the
mean of log-probabilities). It can keep predicting a class that router_train never
shows, because the experts' own scores pass through.

The router (the method of this project, PLAN §7): a smaller network reads only the 13
router inputs and decides, per point, how much to trust each expert. It never
outputs class scores of its own:

    w = softmax(g(s)),   g: 13 -> 64 -> 64 -> 2 with ReLU      (one weight per expert, summing to 1)
    p = sum_k w_k * q_k                                         (a weighted average of the experts)

Its last layer starts at zero, so before training w = 1/2 for both experts and the
router is exactly the mean of probabilities at the temperatures.
"""
from __future__ import annotations

import torch
from torch import nn

from protocol import dumps
from router import features

STACKING_INPUTS = len(dumps.EXPERTS) * dumps.NUM_CLASSES + len(features.NAMES)   # 38 + 13
STACKING_METHODS = ("stacking", "stacking_residual")
METHODS = (*STACKING_METHODS, "router")


class Stacking(nn.Module):
    def __init__(self, residual: bool, inputs: int = STACKING_INPUTS, hidden: int = 128, classes: int = dumps.NUM_CLASSES):
        super().__init__()
        self.residual = residual
        self.net = nn.Sequential(nn.Linear(inputs, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, classes))
        if residual:
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
        """ln p, (N, classes). `x` is (N, inputs); `base` is mean_k ln q_k, (N, classes), used by the residual form only."""
        logits = self.net(x)
        if self.residual:
            logits = logits + base
        return torch.log_softmax(logits, dim=1)

    def log_prob(self, points) -> torch.Tensor:
        """ln p for the points of a scan (router/training.py: Points)."""
        return self(points.x, points.base)


class Router(nn.Module):
    def __init__(self, inputs: int = len(features.NAMES), hidden: int = 64, experts: int = len(dumps.EXPERTS)):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(inputs, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, experts))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def log_weights(self, s: torch.Tensor) -> torch.Tensor:
        """ln w, (N, experts). `s` is (N, inputs), the standardised router inputs."""
        return torch.log_softmax(self.net(s), dim=1)

    @staticmethod
    def mix(log_w: torch.Tensor, log_q: torch.Tensor) -> torch.Tensor:
        """ln sum_k w_k q_k, (N, classes). `log_w` is (N, experts), `log_q` is (N, experts, classes)."""
        return torch.logsumexp(log_w.unsqueeze(2) + log_q, dim=1)

    def forward(self, s: torch.Tensor, log_q: torch.Tensor) -> torch.Tensor:
        return self.mix(self.log_weights(s), log_q)

    def log_prob(self, points) -> torch.Tensor:
        """ln p for the points of a scan (router/training.py: Points)."""
        return self(points.inputs, points.log_q)


def build(method: str) -> nn.Module:
    if method not in METHODS:
        raise ValueError(f"unknown method '{method}'; expected one of {METHODS}")
    if method == "router":
        return Router()
    return Stacking(residual=method == "stacking_residual")


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())
