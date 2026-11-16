"""The segmentation loss L_seg of the router side (docs/PLAN.md §7).

    L_seg = class-weighted cross-entropy on ln p  +  Lovasz-Softmax on p

for the labelled points of one scan, where p is a method's class distribution per
point. The stacking baselines and the router train with this same loss (PLAN §8).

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
