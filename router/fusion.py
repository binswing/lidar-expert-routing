"""Fusion rules that need no training (docs/PLAN.md §8, baselines 2 and 3).

Every function takes the experts' stored outputs for one frame: a list with one
array per expert, each the log-probabilities of shape (N, 19) in the scan's point
order (protocol/dumps.py). Every function returns distributions, float64 (N, 19).

`temperatures` holds one positive number per expert (PLAN §7, router/temperature.py):
expert k's distribution is softmax(logp_k / T_k). Without it every T_k is 1, which
is the output as stored.
"""
from __future__ import annotations

import numpy as np


def probabilities(logp: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """softmax(logp / T): the expert's distribution, without the rounding error of the stored float16 values."""
    if not temperature > 0:
        raise ValueError(f"a temperature must be positive, got {temperature}")
    logp = np.asarray(logp, dtype=np.float64) / temperature
    prob = np.exp(logp - logp.max(axis=1, keepdims=True))
    return prob / prob.sum(axis=1, keepdims=True)


def _temperatures(logps: list[np.ndarray], temperatures) -> list[float]:
    temperatures = [1.0] * len(logps) if temperatures is None else list(temperatures)
    if len(temperatures) != len(logps):
        raise ValueError(f"{len(temperatures)} temperatures for {len(logps)} experts")
    return temperatures


def mean_of_probabilities(logps: list[np.ndarray], temperatures=None) -> np.ndarray:
    """Baseline 2: the plain average of the experts' distributions."""
    return np.mean([probabilities(logp, t) for logp, t in zip(logps, _temperatures(logps, temperatures))], axis=0)


def mean_of_log_probabilities(logps: list[np.ndarray], temperatures=None) -> np.ndarray:
    """Baseline 3: softmax of the average log-probability.

    This is the geometric mean of the experts' distributions, renormalised. A class
    that one expert rules out stays unlikely, however sure the other expert is.
    """
    scaled = [np.asarray(logp, dtype=np.float64) / t for logp, t in zip(logps, _temperatures(logps, temperatures))]
    return probabilities(np.mean(scaled, axis=0))
