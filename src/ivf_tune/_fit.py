"""Fitting one bias per list with a size-weighted softmax loss.

For a query with label weights T_c (share of its exact top-k held by list c) and logits
z_c = score_c / tau, the loss is

    L = -sum_c T_c z_c + log sum_c w_c exp(z_c + b_c / tau),     w_c = (size_c / mean size)^gamma,

plus (lam / tau) |b|^2 / 2. gamma = 1 charges each list its size, matching how work is counted.
The softmax runs over a candidate set per query (top CAND lists by centroid score plus the label
lists), found with one top-k call, so fitting never holds a dense (queries x nlist) matrix.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._kernels import topk
from ._types import F32, I32, I64
from .partition import Partition

CAND = 96
SPREAD_RANK = 32


@dataclass(frozen=True)
class Arm:
    """One hyperparameter setting: temperature as a fraction of the score spread, size weight, ridge."""

    tau_frac: float
    gamma: float
    lam: float = 1e-4

    def __post_init__(self) -> None:
        if not (self.tau_frac > 0 and self.gamma >= 0 and self.lam >= 0):
            raise ValueError(f"invalid arm {self}: need tau_frac > 0, gamma >= 0, lam >= 0")


DEFAULT_ARMS: tuple[Arm, ...] = tuple(Arm(t, g) for t in (0.1, 0.2, 0.3, 0.5) for g in (0.5, 1.0))


@dataclass(frozen=True)
class Candidates:
    lists: I64
    """(n, w) candidate list ids per query, sorted; duplicates carry raw = -inf and target = 0."""
    raw: F32
    """(n, w) unbiased routing score of each candidate."""
    target: F32
    """(n, w) label weight of each candidate; rows sum to 1."""
    spread: float
    """Median gap between a query's best and SPREAD_RANK-th list score: the temperature scale."""


def candidates(part: Partition, x: F32, labels: I32, cand: int = CAND) -> Candidates:
    k = labels.shape[1]
    cand = min(cand, part.nlist)
    top_score, top = topk(part.augment(x), part.router(), cand, "ip")
    r = min(SPREAD_RANK, cand) - 1
    gaps = top_score[:, 0] - top_score[:, r]
    spread = float(np.median(gaps)) if len(gaps) else 1.0
    if not np.isfinite(spread) or spread <= 0:
        spread = 1.0

    lab = labels.astype(np.int64)
    cc = np.concatenate([top, lab], axis=1)
    raw = np.concatenate([top_score, part.label_scores(x, lab)], axis=1)
    order = np.argsort(cc, axis=1, kind="stable")
    cc = np.take_along_axis(cc, order, axis=1)
    raw = np.take_along_axis(raw, order, axis=1)
    first = np.ones(cc.shape, dtype=bool)
    first[:, 1:] = cc[:, 1:] != cc[:, :-1]
    # Count, for each candidate, how many of the query's k labels it is, one label column at a time:
    # memory stays at (n, w) instead of an (n, w, k) boolean block.
    hits = np.zeros(cc.shape, dtype=np.int64)
    for j in range(k):
        hits += cc == lab[:, j : j + 1]
    target = (hits / k * first).astype(np.float32)
    raw = np.where(first, raw, np.float32(-np.inf)).astype(np.float32)
    return Candidates(np.ascontiguousarray(cc), raw, target, spread)


def fit_bias(c: Candidates, sizes: I64, arm: Arm, steps: int = 400) -> F32:
    """Full-batch Adam on the weighted-softmax loss; returns float32 biases with mean zero."""
    nlist = len(sizes)
    n = len(c.lists)
    tau = arm.tau_frac * c.spread
    logw = (arm.gamma * np.log(np.maximum(sizes, 1) / max(float(sizes.mean()), 1.0))).astype(np.float32)
    base = c.raw / np.float32(tau) + logw[c.lists]  # constant part of the logits
    flat = c.lists.ravel()
    target = c.target / np.float32(n)
    b = np.zeros(nlist)
    m = np.zeros(nlist)
    v = np.zeros(nlist)
    lr, l2 = 0.05 * tau, arm.lam / tau
    z = np.empty_like(base)
    for t in range(1, steps + 1):
        np.add(base, (b / tau).astype(np.float32)[c.lists], out=z)
        z -= z.max(axis=1, keepdims=True)
        np.exp(z, out=z)
        z /= z.sum(axis=1, keepdims=True)
        z *= np.float32(1.0 / n)
        z -= target
        g = np.bincount(flat, weights=z.ravel(), minlength=nlist) / tau + l2 * b
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        b -= lr * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-12)
    return (b - b.mean()).astype(np.float32)
