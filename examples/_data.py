"""Synthetic data shared by the examples: clusters of very different sizes, queries spread evenly.

Uneven list sizes are where per-list biases help; on i.i.d. data fit() usually declines, safely.
"""

from __future__ import annotations

import numpy as np


def skewed(n: int = 100_000, nq: int = 25_000, d: int = 32, clusters: int = 64, seed: int = 0):  # type: ignore[no-untyped-def]
    rng = np.random.default_rng(seed)
    centers = 1.5 * rng.normal(size=(clusters, d))
    weights = rng.pareto(0.8, clusters) + 0.05
    which = rng.choice(clusters, size=n, p=weights / weights.sum())
    xb = (centers[which] + rng.normal(size=(n, d))).astype(np.float32)
    xq = (centers[rng.integers(0, clusters, nq)] + rng.normal(size=(nq, d))).astype(np.float32)
    return xb, xq
