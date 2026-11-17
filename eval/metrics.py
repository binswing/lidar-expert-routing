"""Metrics, exactly as defined in docs/PLAN.md §9. Fixed values come from configs/metrics.yaml.

Conventions used everywhere in this module:

    target  (N,)    train ids 0..18; unlabeled points carry IGNORE (255) and are never scored
    prob    (N, C)  a probability distribution per point (rows sum to 1)
    pred    (N,)    predicted train id, the argmax of prob
    xyz     (N, 3)  point coordinates in metres; range = 3D distance from the sensor

IoU (intersection over union) of a class is TP / (TP + FP + FN): of all points that
are of the class or were predicted as it, the share where both hold. mIoU is the mean
over classes. Everything is accumulated over a whole split before any ratio is taken,
so frames with many points count more than frames with few.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

IGNORE = 255
CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@lru_cache(maxsize=1)
def load_config() -> dict:
    """configs/metrics.yaml plus the class names and the indices of the seen classes (S4)."""
    cfg = yaml.safe_load((CONFIGS / "metrics.yaml").read_text(encoding="utf-8"))
    names = yaml.safe_load((CONFIGS / "semantickitti_classes.yaml").read_text(encoding="utf-8"))["class_names"]
    if cfg["far"] not in cfg["range_bins"] or len(names) != cfg["num_classes"]:
        raise ValueError("metrics.yaml: `far` must be a bin edge and num_classes must match the class list")
    cfg["class_names"] = names
    cfg["seen_classes"] = [i for i, name in enumerate(names) if name not in cfg["seen_class_miou_excludes"]]
    return cfg


def train_ids(mapped_labels: np.ndarray) -> np.ndarray:
    """Mapped labels 0..19 (0 = unlabeled) -> train ids 0..18 with IGNORE for unlabeled."""
    mapped_labels = np.asarray(mapped_labels)
    return np.where(mapped_labels == 0, IGNORE, mapped_labels.astype(np.int64) - 1).astype(np.uint8)


# ---------------------------------------------------------------------------- IoU

def confusion_matrix(target: np.ndarray, pred: np.ndarray, num_classes: int) -> np.ndarray:
    """(C, C) counts: row = true class, column = predicted class. Unlabeled points are left out."""
    target, pred = np.asarray(target).astype(np.int64), np.asarray(pred).astype(np.int64)
    if target.shape != pred.shape:
        raise ValueError(f"target {target.shape} and pred {pred.shape} differ in shape")
    keep = target != IGNORE
    target, pred = target[keep], pred[keep]
    if target.size and (target.max() >= num_classes or pred.min() < 0 or pred.max() >= num_classes):
        raise ValueError("class id outside 0..num_classes-1")
    return np.bincount(target * num_classes + pred, minlength=num_classes**2).reshape(num_classes, num_classes)


def iou_per_class(confusion: np.ndarray) -> np.ndarray:
    """IoU of every class; NaN ("n/a") for a class with no ground-truth point."""
    confusion = np.asarray(confusion, dtype=np.float64)
    tp = np.diag(confusion)
    truth, predicted = confusion.sum(axis=1), confusion.sum(axis=0)
    union = truth + predicted - tp  # TP + FN + FP
    return np.where(truth > 0, tp / np.maximum(union, 1), np.nan)


def miou(confusion: np.ndarray, classes: list[int] | None = None) -> float:
    """Mean IoU over the classes that have a ground-truth point (optionally only among `classes`)."""
    iou = iou_per_class(confusion)
    if classes is not None:
        iou = iou[classes]
    return float(np.nanmean(iou)) if np.isfinite(iou).any() else float("nan")


def accuracy(confusion: np.ndarray) -> float:
    total = np.asarray(confusion).sum()
    return float(np.trace(confusion) / total) if total else float("nan")


# ---------------------------------------------------------------------------- range

def point_range(xyz: np.ndarray) -> np.ndarray:
    """3D distance of every point from the sensor, in metres."""
    return np.sqrt((np.asarray(xyz, dtype=np.float64) ** 2).sum(axis=1))


def range_bin(xyz: np.ndarray, edges: list[float]) -> np.ndarray:
    """Index of the range bin of every point; bin i is [edges[i], edges[i+1])."""
    return np.searchsorted(np.asarray(edges[1:-1], dtype=np.float64), point_range(xyz), side="right")


# ---------------------------------------------------------------------------- calibration

def calibration_sums(prob: np.ndarray, target: np.ndarray, n_bins: int, eps: float) -> dict:
    """The sums from which ECE, NLL and Brier are computed, over the labelled points.

    ECE bins are equal-width on the confidence (the largest probability):
    bin b holds confidences in (b / n_bins, (b + 1) / n_bins].
    """
    target = np.asarray(target).astype(np.int64)
    keep = target != IGNORE
    prob, target = np.asarray(prob, dtype=np.float64)[keep], target[keep]
    confidence = prob.max(axis=1) if len(prob) else np.zeros(0)
    correct = (prob.argmax(axis=1) == target) if len(prob) else np.zeros(0, dtype=bool)
    p_true = prob[np.arange(len(prob)), target]
    bins = np.clip(np.ceil(confidence * n_bins).astype(np.int64) - 1, 0, n_bins - 1)
    return {
        "n": int(len(prob)),
        "nll": float(-np.log(np.maximum(p_true, eps)).sum()),
        "brier": float(((prob**2).sum(axis=1) - 2 * p_true + 1).sum()),   # sum_c (p_c - 1[c = y])^2
        "bin_n": np.bincount(bins, minlength=n_bins).astype(np.int64),
        "bin_confidence": np.bincount(bins, weights=confidence, minlength=n_bins),
        "bin_correct": np.bincount(bins, weights=correct, minlength=n_bins),
    }


def ece(sums: dict) -> float:
    """Expected calibration error: sum over bins of (n_b / N) * |accuracy_b - mean confidence_b|."""
    return float(np.abs(sums["bin_correct"] - sums["bin_confidence"]).sum() / sums["n"]) if sums["n"] else float("nan")


def nll(sums: dict) -> float:
    """Mean negative log-likelihood of the true class."""
    return sums["nll"] / sums["n"] if sums["n"] else float("nan")


def brier(sums: dict) -> float:
    """Mean squared distance between the distribution and the one-hot truth."""
    return sums["brier"] / sums["n"] if sums["n"] else float("nan")


# ---------------------------------------------------------------------------- oracle

def oracle_prediction(probs: np.ndarray, target: np.ndarray) -> np.ndarray:
    """PLAN §9 oracle: per point, the argmax of the expert that gives the true class more probability.

    `probs` is (K, N, C), one distribution per expert. If experts tie on the true
    class, one whose argmax is right is taken. This is the result of an ideal hard
    router that picks by likelihood. It is not a strict upper bound: an expert can be
    right with a lower probability on the true class than a wrong expert gives it.
    Unlabeled points get the first expert's prediction (they are never scored).
    """
    probs = np.asarray(probs)
    target = np.asarray(target).astype(np.int64)
    n = probs.shape[1]
    labelled = target != IGNORE
    preds = probs.argmax(axis=2)                                             # (K, N)
    p_true = probs[:, np.arange(n), np.where(labelled, target, 0)]           # (K, N)
    tied = p_true == p_true.max(axis=0)
    tied_and_right = tied & (preds == target)
    choice = np.where(tied_and_right.any(axis=0), tied_and_right.argmax(axis=0), tied.argmax(axis=0))
    return np.where(labelled, preds[choice, np.arange(n)], preds[0])


def either_right_prediction(probs: np.ndarray, target: np.ndarray) -> np.ndarray:
    """PLAN §9 "either expert right" bound: the true class wherever any expert's argmax is right.

    Where every expert is wrong the oracle's prediction is used.
    """
    target = np.asarray(target).astype(np.int64)
    any_right = (np.asarray(probs).argmax(axis=2) == target).any(axis=0)
    return np.where(any_right, target, oracle_prediction(probs, target))


def gap_closed(miou_method: float, miou_best_single: float, miou_oracle: float) -> float:
    """Share of the distance from the best single expert to the oracle that a method covers."""
    return (miou_method - miou_best_single) / (miou_oracle - miou_best_single)


# ---------------------------------------------------------------------------- seeds and the claim

def seed_stats(values) -> dict:
    """Mean and range (max - min) over seeds."""
    values = [float(v) for v in values]
    return {"mean": float(np.mean(values)), "range": max(values) - min(values), "values": values}


def better_stacking(dev_miou_6, dev_miou_6b) -> str:
    """PLAN §6: the stacking variant with the higher mean router_dev mIoU over the seeds ("6" on an exact tie)."""
    return "6b" if seed_stats(dev_miou_6b)["mean"] > seed_stats(dev_miou_6)["mean"] else "6"


def primary_rule(router_miou, stacking_miou) -> dict:
    """PLAN §6 decision rule: mean(router) - mean(stacking) > max(range(router), range(stacking))."""
    router, stacking = seed_stats(router_miou), seed_stats(stacking_miou)
    difference, threshold = router["mean"] - stacking["mean"], max(router["range"], stacking["range"])
    return {"win": bool(difference > threshold), "difference": difference, "threshold": threshold,
            "router": router, "stacking": stacking}


def block_bootstrap_difference(confusions_a: np.ndarray, confusions_b: np.ndarray, groups: np.ndarray, *,
                               block_frames: int, resamples: int, seed: int = 0,
                               classes: list[int] | None = None) -> dict:
    """95% interval of mIoU(a) - mIoU(b) from resampling blocks of consecutive frames.

    `confusions_a` and `confusions_b` are per-frame confusion matrices (F, C, C) of two
    methods on the same frames, in driving order; `groups` (F,) is the sequence of each
    frame. Frames are cut into blocks of `block_frames` consecutive frames that never
    cross a sequence. Each resample draws as many blocks as there are, with
    replacement, and uses the same blocks for both methods.

    A method with several seeds passes (S, F, C, C), one stack per seed. Its mIoU in a
    resample is then the mean over its seeds, each seed scored on the same blocks: the
    mean that the rule of PLAN §6 compares. "difference" is that mean on all frames.
    """
    confusions_a, confusions_b, groups = np.asarray(confusions_a), np.asarray(confusions_b), np.asarray(groups)
    confusions_a, confusions_b = (c[None] if c.ndim == 3 else c for c in (confusions_a, confusions_b))
    if confusions_a.ndim != 4 or confusions_a.shape[1:] != confusions_b.shape[1:] or len(groups) != confusions_a.shape[1]:
        raise ValueError("the two methods must cover the same frames")
    starts = sorted(int(i) for g in set(groups.tolist()) for i in np.flatnonzero(groups == g)[::block_frames])
    owner = np.searchsorted(np.array(starts), np.arange(len(groups)), side="right") - 1   # block of every frame
    if any(len(set(groups[owner == b].tolist())) != 1 for b in range(len(starts))):
        raise ValueError("frames of a sequence must be consecutive")
    # (S, blocks, C, C): the confusion matrix of every block, per seed
    blocks_a, blocks_b = (np.stack([c[:, owner == b].sum(axis=1) for b in range(len(starts))], axis=1)
                          for c in (confusions_a, confusions_b))

    def score(blocks: np.ndarray, drawn) -> float:
        return float(np.mean([miou(per_seed[drawn].sum(axis=0), classes) for per_seed in blocks]))

    everything = np.arange(len(starts))
    rng = np.random.default_rng(seed)
    differences = np.empty(resamples)
    for r in range(resamples):
        drawn = rng.integers(0, len(starts), len(starts))
        differences[r] = score(blocks_a, drawn) - score(blocks_b, drawn)
    low, high = np.percentile(differences, [2.5, 97.5])
    return {"difference": score(blocks_a, everything) - score(blocks_b, everything),
            "ci95": [float(low), float(high)], "share_above_zero": float((differences > 0).mean()),
            "blocks": len(starts), "block_frames": block_frames,
            "frames_per_block": sorted({int((owner == b).sum()) for b in range(len(starts))}),
            "seeds": [len(confusions_a), len(confusions_b)], "resamples": resamples, "seed": seed}


# ---------------------------------------------------------------------------- accumulation over a split

class Evaluator:
    """Accumulates one method's results over the frames of a split, then reports every §9 metric.

    Feed frames with `add`. Pass `prob` for a method that outputs distributions
    (calibration metrics need them) or `pred` for one that only has labels, such as
    the oracle. With `per_frame=True` the confusion matrix of every frame is kept for
    the block bootstrap.
    """

    def __init__(self, config: dict | None = None, per_frame: bool = False):
        self.cfg = config or load_config()
        self.classes, self.edges = self.cfg["num_classes"], self.cfg["range_bins"]
        bins, ece_bins = len(self.edges) - 1, self.cfg["ece_bins"]
        self.confusion = np.zeros((bins, self.classes, self.classes), dtype=np.int64)   # one matrix per range bin
        self.calibration = {"n": 0, "nll": 0.0, "brier": 0.0, "bin_n": np.zeros(ece_bins, dtype=np.int64),
                            "bin_confidence": np.zeros(ece_bins), "bin_correct": np.zeros(ece_bins)}
        self.has_prob: bool | None = None
        self.frames = 0
        self.per_frame: list[np.ndarray] | None = [] if per_frame else None
        self.groups: list[int] = []

    def add(self, target: np.ndarray, xyz: np.ndarray, prob: np.ndarray | None = None,
            pred: np.ndarray | None = None, group: int = 0) -> None:
        """Add one frame. `group` is its sequence number (used by the bootstrap)."""
        if (prob is None) == (pred is None):
            raise ValueError("pass exactly one of prob and pred")
        if self.has_prob is not None and self.has_prob != (prob is not None):
            raise ValueError("an Evaluator takes either prob for every frame or pred for every frame")
        target = np.asarray(target)
        if np.asarray(xyz).shape != (len(target), 3):
            raise ValueError(f"xyz must be ({len(target)}, 3), got {np.asarray(xyz).shape}")
        if prob is not None:
            prob = np.asarray(prob, dtype=np.float64)
            if prob.shape != (len(target), self.classes):
                raise ValueError(f"prob must be ({len(target)}, {self.classes}), got {prob.shape}")
            if len(prob) and (prob.min() < 0 or np.abs(prob.sum(axis=1) - 1).max() > 1e-3):
                raise ValueError("prob rows must be probabilities that sum to 1 (did you pass logits or log-probabilities?)")
            pred = prob.argmax(axis=1)
        elif np.asarray(pred).shape != target.shape:
            raise ValueError(f"pred must be {target.shape}, got {np.asarray(pred).shape}")

        frame = np.zeros_like(self.confusion)
        bins = range_bin(xyz, self.edges)
        for b in np.unique(bins):
            frame[b] = confusion_matrix(target[bins == b], np.asarray(pred)[bins == b], self.classes)
        # everything above only checks and computes; the totals change from here on
        if prob is not None:
            sums = calibration_sums(prob, target, self.cfg["ece_bins"], self.cfg["nll_eps"])
            for key, value in sums.items():
                self.calibration[key] = self.calibration[key] + value
        self.has_prob = prob is not None
        self.confusion += frame
        self.frames += 1
        if self.per_frame is not None:
            self.per_frame.append(frame.sum(axis=0).astype(np.int32))
            self.groups.append(group)

    def summary(self) -> dict:
        """Every metric of PLAN §9 for what was added, as plain JSON values.

        IoU values are fractions in 0..1. None means n/a (and, for `to_m`, "no upper limit").
        """
        def clean(x: float) -> float | None:
            return None if np.isnan(x) else float(x)

        total = self.confusion.sum(axis=0)
        far = self.confusion[[i for i, low in enumerate(self.edges[:-1]) if low >= self.cfg["far"]]].sum(axis=0)
        out = {
            "frames": self.frames, "points": int(total.sum()),
            "miou": clean(miou(total)), "accuracy": clean(accuracy(total)),
            "miou_seen_classes": clean(miou(total, self.cfg["seen_classes"])),
            "iou": {name: clean(v) for name, v in zip(self.cfg["class_names"], iou_per_class(total))},
            "range_bins": [{"from_m": self.edges[i], "to_m": None if np.isinf(self.edges[i + 1]) else self.edges[i + 1],
                            "points": int(self.confusion[i].sum()),
                            "miou": clean(miou(self.confusion[i]))} for i in range(len(self.edges) - 1)],
            "far": {"from_m": self.cfg["far"], "points": int(far.sum()), "miou": clean(miou(far))},
        }
        if self.has_prob:
            c = self.calibration
            filled = c["bin_n"] > 0   # an empty confidence bin has no mean: reported as None
            out.update(ece=ece(c), nll=nll(c), brier=brier(c), reliability={
                "bin_points": c["bin_n"].tolist(),
                "bin_confidence": [float(s / n) if ok else None for s, n, ok in zip(c["bin_confidence"], c["bin_n"], filled)],
                "bin_accuracy": [float(s / n) if ok else None for s, n, ok in zip(c["bin_correct"], c["bin_n"], filled)]})
        return out
