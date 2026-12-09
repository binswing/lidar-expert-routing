"""The points baseline 7 refines and their nearest neighbours (docs/PLAN.md §8, item 7).

Baseline 7, a simplified AMVNet (Liong et al. 2020), keeps the experts' fused
prediction where the experts agree and sends the other points, the "disputed" ones,
to a small point head that also looks at the 15 nearest neighbours of the point.
Two experts agree on a point when the cosine similarity of their distributions
(at their temperatures) is at least 0.85.

The neighbours are the 15 points of the same scan, labelled or not, that are
closest to the point in 3D, the point itself left out; they are found with a k-d
tree on the CPU (scipy), which runs in the threads that read the scans, beside the
GPU. The same search serves the neighbourhood ablation (PLAN §7): there every point of
a scan gets its 15 neighbours (`every_point`), and baseline 7 takes its disputed
points' rows from those (`disputed_among`), which gives exactly what `of_frame` finds.
Needs no torch.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

K = 15             # neighbours per disputed point (PLAN §8)
AGREEMENT = 0.85   # cosine similarity below which a point is disputed (PLAN §8)


def probabilities(logp: np.ndarray, temperature: float) -> np.ndarray:
    """softmax(logp / T) as float32, from the stored float16 log-probabilities."""
    scaled = np.asarray(logp, dtype=np.float32) / np.float32(temperature)
    prob = np.exp(scaled - scaled.max(axis=1, keepdims=True))
    return prob / prob.sum(axis=1, keepdims=True)


def cosine(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """(N,) cosine similarity of two (N, C) arrays of distributions, row by row."""
    dot = (first * second).sum(axis=1)
    return dot / np.maximum(np.linalg.norm(first, axis=1) * np.linalg.norm(second, axis=1), 1e-12)


def disputed(probs: list[np.ndarray], threshold: float = AGREEMENT) -> np.ndarray:
    """(N,) True where the two experts' distributions have a cosine similarity below `threshold`."""
    if len(probs) != 2:
        raise ValueError(f"the agreement test is defined for two experts, got {len(probs)}")
    return cosine(*probs) < threshold


def nearest(xyz: np.ndarray, rows: np.ndarray, k: int = K) -> np.ndarray:
    """(len(rows), k) int64: for each point `rows[i]`, the indices of the k other points of `xyz` closest to it in 3D,
    nearest first. A point at exactly the same place as the query counts as a neighbour; the query itself does not."""
    xyz, rows = np.asarray(xyz, dtype=np.float64), np.asarray(rows, dtype=np.int64)
    if len(xyz) <= k:
        raise ValueError(f"a scan needs more than {k} points to have {k} neighbours, got {len(xyz)}")
    if len(rows) == 0:
        return np.zeros((0, k), dtype=np.int64)
    _, index = cKDTree(xyz).query(xyz[rows], k=k + 1, workers=1)
    keep = index != rows[:, None]                     # the query itself, wherever the tree put it among equal distances
    keep[keep.all(axis=1), -1] = False                # rows where it was not among the k + 1: drop the farthest instead
    return index[keep].reshape(len(rows), k).astype(np.int64)


@dataclass
class Neighbours:
    """For one scan: the disputed points in increasing order of their index, and their k nearest neighbours."""
    rows: np.ndarray    # (H,) int64, increasing
    index: np.ndarray   # (H, k) int64


def of_frame(xyz: np.ndarray, logps: list[np.ndarray], temperatures: list[float], k: int = K,
             threshold: float = AGREEMENT) -> Neighbours:
    """The disputed points of a scan and their neighbours, from its points and the experts' stored outputs."""
    probs = [probabilities(logp, t) for logp, t in zip(logps, temperatures)]
    rows = np.flatnonzero(disputed(probs, threshold)).astype(np.int64)
    return Neighbours(rows, nearest(xyz, rows, k))


def every_point(xyz: np.ndarray, k: int = K) -> np.ndarray:
    """(N, k) int32: the k nearest other points of every point of a scan, nearest first (the neighbourhood ablation)."""
    return nearest(xyz, np.arange(len(xyz), dtype=np.int64), k).astype(np.int32)


def disputed_among(index: np.ndarray, logps: list[np.ndarray], temperatures: list[float],
                   threshold: float = AGREEMENT) -> Neighbours:
    """Baseline 7's disputed points and their neighbours, taken from the neighbours of every point (`every_point`)."""
    probs = [probabilities(logp, t) for logp, t in zip(logps, temperatures)]
    rows = np.flatnonzero(disputed(probs, threshold)).astype(np.int64)
    if len(index) != len(probs[0]):
        raise ValueError(f"the neighbours describe {len(index)} points, the experts' outputs {len(probs[0])}")
    return Neighbours(rows, np.asarray(index, dtype=np.int64)[rows])
