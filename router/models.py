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

The neighbourhood ablation (RQ2, PLAN §7): built with context=True, each of the three
models also reads the 76 neighbourhood inputs of a point (router/features.py
`context`), appended to what it reads otherwise: the router 13 + 76 = 89 inputs,
stacking 51 + 76 = 127, baseline 7's head 42 + 76 = 118 inputs of the point itself.
Without context=True a model never reads them, even when the points carry them.
"""
from __future__ import annotations

import torch
from torch import nn

from protocol import dumps
from router import features

STACKING_INPUTS = len(dumps.EXPERTS) * dumps.NUM_CLASSES + len(features.NAMES)   # 38 + 13
STACKING_METHODS = ("stacking", "stacking_residual")
METHODS = (*STACKING_METHODS, "router", "amvnet")
HEAD_POINT_INPUTS = len(dumps.EXPERTS) * dumps.NUM_CLASSES + 4       # both q_k, xyz / 10 m, intensity: 42
HEAD_NEIGHBOUR_INPUTS = len(dumps.EXPERTS) * dumps.NUM_CLASSES + 3   # both q_k of the neighbour, its offset in m: 41
CONTEXT_INPUTS = len(features.CONTEXT_NAMES)   # the neighbourhood ablation: 76


def with_context(base: torch.Tensor, points) -> torch.Tensor:
    """`base` with the points' neighbourhood inputs appended as columns; refuses points that do not carry them."""
    if points.context is None:
        raise ValueError("this model reads the neighbourhood inputs: build the points with the neighbours of every point")
    return torch.cat([base, points.context], dim=1)


class Stacking(nn.Module):
    def __init__(self, residual: bool, inputs: int = STACKING_INPUTS, hidden: int = 128, classes: int = dumps.NUM_CLASSES,
                 context: bool = False):
        super().__init__()
        self.residual, self.context = residual, context
        if context:
            inputs += CONTEXT_INPUTS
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
        return self(with_context(points.x, points) if self.context else points.x, points.base)


class Router(nn.Module):
    """`columns`, if given, are the indices of the 13 router inputs this router reads (an ablation of PLAN §10,
    RQ2); it is still handed all 13 and picks those columns itself. Without `columns` it reads all of them.
    With `context` it also reads the 76 neighbourhood inputs (another ablation of RQ2; not with `columns`)."""

    def __init__(self, inputs: int = len(features.NAMES), hidden: int = 64, experts: int = len(dumps.EXPERTS),
                 columns: list[int] | None = None, context: bool = False):
        super().__init__()
        if context and columns is not None:
            raise ValueError("the neighbourhood inputs are added to all 13 router inputs, not to a part of them")
        self.context = context
        if context:
            inputs += CONTEXT_INPUTS
        self.columns = None if columns is None else [int(c) for c in columns]
        if self.columns is not None:
            if not self.columns or len(set(self.columns)) != len(self.columns) or not all(
                    0 <= c < len(features.NAMES) for c in self.columns):
                raise ValueError(f"columns must be distinct indices into the {len(features.NAMES)} router inputs, got {columns}")
            inputs = len(self.columns)
        self.net = nn.Sequential(nn.Linear(inputs, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, experts))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def read(self, points) -> torch.Tensor:
        """What this router reads for the points of a scan: the 13 standardised inputs, and the 76 neighbourhood
        inputs after them if it was built with `context`."""
        return with_context(points.inputs, points) if self.context else points.inputs

    def log_weights(self, s: torch.Tensor) -> torch.Tensor:
        """ln w, (N, experts). `s` is what `read` gives: (N, 13) the standardised router inputs, (N, 89) with context."""
        if self.columns is not None:
            s = s[:, self.columns]
        return torch.log_softmax(self.net(s), dim=1)

    @staticmethod
    def mix(log_w: torch.Tensor, log_q: torch.Tensor) -> torch.Tensor:
        """ln sum_k w_k q_k, (N, classes). `log_w` is (N, experts), `log_q` is (N, experts, classes)."""
        return torch.logsumexp(log_w.unsqueeze(2) + log_q, dim=1)

    def forward(self, s: torch.Tensor, log_q: torch.Tensor) -> torch.Tensor:
        return self.mix(self.log_weights(s), log_q)

    def log_prob(self, points) -> torch.Tensor:
        """ln p for the points of a scan (router/training.py: Points)."""
        return self(self.read(points), points.log_q)


class AMVNetHead(nn.Module):
    """Baseline 7, AMVNet-style refinement (PLAN §8; router/neighbours.py).

    Where the experts agree, the prediction is their renormalised geometric mean at the
    temperatures, softmax(mean_k ln q_k). A disputed point goes to the head: a shared
    MLP reads each of its 15 neighbours (both experts' distributions and the offset to
    the point), a max-pool over the neighbours keeps the largest value of every
    feature, and one linear layer turns the point's own inputs and the pooled features
    into 19 class scores.
    """

    def __init__(self, hidden: int = 64, classes: int = dumps.NUM_CLASSES, context: bool = False):
        super().__init__()
        self.context = context
        self.shared = nn.Sequential(nn.Linear(HEAD_NEIGHBOUR_INPUTS, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.fc = nn.Linear(HEAD_POINT_INPUTS + (CONTEXT_INPUTS if context else 0) + hidden, classes)

    def head(self, point_input: torch.Tensor, neighbour_input: torch.Tensor) -> torch.Tensor:
        """ln p of the disputed points, (H, classes), from (H, 42) (118 with context) and (H, k, 41)."""
        pooled = self.shared(neighbour_input).max(dim=1).values
        return torch.log_softmax(self.fc(torch.cat([point_input, pooled], dim=1)), dim=1)

    def log_prob(self, points) -> torch.Tensor:
        """ln p for the points of a scan; the points must carry the head's inputs (router/training.py: Points)."""
        if points.head is None:
            raise ValueError("baseline 7 needs the disputed points and their neighbours: build the points with them")
        out = torch.log_softmax(points.base, dim=1)
        if len(points.head_input):
            point_input = points.head_input
            if self.context:
                if points.context is None:
                    with_context(point_input, points)   # refuses
                point_input = torch.cat([point_input, points.context[points.head]], dim=1)
            out = out.clone()
            out[points.head] = self.head(point_input, points.neighbour_input)
        return out


def build(method: str, context: bool = False, **options) -> nn.Module:
    """The model of a method. `context` adds the 76 neighbourhood inputs (the neighbourhood ablation, any method);
    `options` go to the router only (its `columns`, or its `hidden` width); the other methods take none."""
    if method not in METHODS:
        raise ValueError(f"unknown method '{method}'; expected one of {METHODS}")
    if method == "router":
        return Router(context=context, **options)
    if options:
        raise ValueError(f"{method} takes no options, got {sorted(options)}")
    if method == "amvnet":
        return AMVNetHead(context=context)
    return Stacking(residual=method == "stacking_residual", context=context)


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())
