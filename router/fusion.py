"""Fusion rules that need no training (docs/PLAN.md §8, baselines 2 and 3).

Every function takes the experts' stored outputs for one frame: a list with one
array per expert, each the log-probabilities of shape (N, 19) in the scan's point
order (protocol/dumps.py). Every function returns distributions, float64 (N, 19).
"""
from __future__ import annotations

import numpy as np


def probabilities(logp: np.ndarray) -> np.ndarray:
    """softmax(logp): the expert's distribution, without the rounding error of the stored float16 values."""
    logp = np.asarray(logp, dtype=np.float64)
    prob = np.exp(logp - logp.max(axis=1, keepdims=True))
    return prob / prob.sum(axis=1, keepdims=True)


def mean_of_probabilities(logps: list[np.ndarray]) -> np.ndarray:
    """Baseline 2: the plain average of the experts' distributions."""
    return np.mean([probabilities(logp) for logp in logps], axis=0)


def mean_of_log_probabilities(logps: list[np.ndarray]) -> np.ndarray:
    """Baseline 3: softmax of the average log-probability.

    This is the geometric mean of the experts' distributions, renormalised. A class
    that one expert rules out stays unlikely, however sure the other expert is.
    """
    return probabilities(np.mean([np.asarray(logp, dtype=np.float64) for logp in logps], axis=0))
