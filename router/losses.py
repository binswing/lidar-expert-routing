"""The losses of the router side (docs/PLAN.md §7).

    L_seg = class-weighted cross-entropy on ln p  +  Lovasz-Softmax on p

for the labelled points of one scan, where p is a method's class distribution per
point. The stacking baselines and the router train with this same loss (PLAN §8).
The router adds two terms on its weights w (one weight per expert and point,
summing to 1), described at `routing_loss` and `balance_loss`:

    L = L_seg + lambda_r * L_route + lambda_b * L_bal

Cross-entropy rewards probability on the true class, point by point. The
Lovasz-Softmax loss (Berman, Triki and Blaschko, CVPR 2018; written here from the
paper's definition) is a smooth stand-in for 1 - IoU per class, so it pushes on
the measure we report; for predictions that are 0 or 1 it equals the mean of
1 - IoU over the classes present in the scan.
"""
from __future__ import annotations

import torch


def lovasz_gradient(truth_sorted: torch.Tensor) -> torch.Tensor:
    """The weights of the sorted errors: how much the Jaccard loss grows as each error is added, largest error first.

    `truth_sorted` is 1 where the point belongs to the class and 0 elsewhere, in the order of decreasing error,
    along the first axis. With a second axis, every column is a class of its own.
    """
    total = truth_sorted.sum(dim=0)
    intersection = total - truth_sorted.cumsum(dim=0)
    union = total + (1.0 - truth_sorted).cumsum(dim=0)
    jaccard = 1.0 - intersection / union
    return torch.cat([jaccard[:1], jaccard[1:] - jaccard[:-1]], dim=0)


def lovasz_softmax(prob: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean over the classes present in `target` of the Lovasz extension of that class's Jaccard loss.

    `prob` is (N, C) with rows summing to 1, `target` is (N,) with a class id for every row (labelled points only).
    """
    if prob.ndim != 2 or target.shape != (len(prob),):
        raise ValueError(f"expected prob (N, C) and target (N,), got {tuple(prob.shape)} and {tuple(target.shape)}")
    per_class = []
    for class_id in torch.unique(target).tolist():     # one sort per class; a single sort of all columns was slower
        truth = (target == class_id).to(prob.dtype)
        errors, order = torch.sort((truth - prob[:, class_id]).abs(), descending=True)
        per_class.append(torch.dot(errors, lovasz_gradient(truth[order])))
    if not per_class:
        return prob.sum() * 0.0
    return torch.stack(per_class).mean()


def weighted_cross_entropy(log_prob: torch.Tensor, target: torch.Tensor, class_weights: torch.Tensor) -> torch.Tensor:
    """sum_i w[y_i] * (-ln p_i[y_i]) / sum_i w[y_i]: the weighted mean of the points' negative log-likelihoods."""
    weights = class_weights[target]
    picked = log_prob.gather(1, target.view(-1, 1)).squeeze(1)
    total = weights.sum()
    if not total > 0:
        return log_prob.sum() * 0.0
    return -(weights * picked).sum() / total


def segmentation_loss(log_prob: torch.Tensor, target: torch.Tensor, class_weights: torch.Tensor) -> tuple[torch.Tensor, dict]:
    """L_seg of one scan and its two parts. `log_prob` is ln p, (N, C); `target` holds a class id for every row."""
    cross_entropy = weighted_cross_entropy(log_prob, target, class_weights)
    lovasz = lovasz_softmax(torch.exp(log_prob), target)
    return cross_entropy + lovasz, {"cross_entropy": float(cross_entropy.detach()), "lovasz": float(lovasz.detach())}


def routing_targets(log_q: torch.Tensor, target: torch.Tensor, tau: float) -> torch.Tensor:
    """ln of the weights the routing loss asks for: per point, each expert's share of q_k(y)^(1/tau).

    `log_q` is (N, K, C), ln q_k of every expert at its temperature; `target` is (N,) with the true class y.
    The result is (N, K) and carries no gradient. An expert that gave the true class more probability gets
    the larger share; equal experts get equal shares; a small tau sharpens the shares towards 0 and 1.
    (PLAN §7 writes these targets q_i; here q_k already names expert k's distribution.)
    """
    if log_q.ndim != 3 or target.shape != (len(log_q),):
        raise ValueError(f"expected log_q (N, K, C) and target (N,), got {tuple(log_q.shape)} and {tuple(target.shape)}")
    if not tau > 0:
        raise ValueError(f"tau must be positive, got {tau}")
    index = target.view(-1, 1, 1).expand(-1, log_q.shape[1], 1)
    true_class = log_q.detach().gather(2, index).squeeze(2)            # (N, K): ln q_k(y)
    return torch.log_softmax(true_class / tau, dim=1)


def routing_loss(log_w: torch.Tensor, log_q: torch.Tensor, target: torch.Tensor, tau: float) -> torch.Tensor:
    """L_route: the mean over the points of KL(r_i || w_i), r_i the routing targets above.

    `log_w` is (N, K), the logarithm of the router's weights. The loss is 0 when the weights equal the
    targets and grows as weight moves to the expert that gave the true class less probability.
    """
    log_r = routing_targets(log_q, target, tau)
    if log_w.shape != log_r.shape:
        raise ValueError(f"expected log_w {tuple(log_r.shape)}, got {tuple(log_w.shape)}")
    if len(log_w) == 0:
        return log_w.sum() * 0.0
    return (torch.exp(log_r) * (log_r - log_w)).sum(dim=1).mean()


def balance_loss(log_w: torch.Tensor, range_bin: torch.Tensor, bins: int, h_floor: float) -> torch.Tensor:
    """L_bal: the sum over the range bins of max(0, h_floor - H(mean weight in the bin)).

    `range_bin` is (N,) with the bin of every point. H is the entropy of the bin's mean weights over the
    experts: ln K when the bin uses all experts equally, 0 when every point of the bin has all its weight
    on the same expert. A bin adds to the loss only while its entropy is below `h_floor`, so the term
    acts only against a router that drops one expert inside a distance band. A bin without points adds nothing.
    """
    if log_w.ndim != 2 or range_bin.shape != (len(log_w),):
        raise ValueError(f"expected log_w (N, K) and range_bin (N,), got {tuple(log_w.shape)} and {tuple(range_bin.shape)}")
    weights = torch.exp(log_w)
    sums = torch.zeros(bins, weights.shape[1], dtype=weights.dtype, device=weights.device).index_add_(0, range_bin, weights)
    counts = torch.bincount(range_bin, minlength=bins)
    filled = counts > 0
    mean = sums[filled] / counts[filled].unsqueeze(1).to(weights.dtype)
    entropy = -(mean * torch.log(mean.clamp_min(1e-30))).sum(dim=1)
    return torch.clamp(h_floor - entropy, min=0.0).sum()
