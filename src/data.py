"""Synthetic regression data with a known ground truth.

    y = sin(2*pi*x) + eps,   eps ~ N(0, 0.2^2),   x in [0, 1]

A known truth and known noise level let us check the Bayesian machinery
honestly: a well-specified 95% credible interval should contain the true
function (plus noise) about 95% of the time.
"""
from __future__ import annotations

import numpy as np

NOISE_STD = 0.2


def true_function(x: np.ndarray) -> np.ndarray:
    return np.sin(2 * np.pi * np.asarray(x, dtype=float))


def make_data(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 1, size=n)
    y = true_function(x) + rng.normal(0, NOISE_STD, size=n)
    return x, y
