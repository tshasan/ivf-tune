"""Recall and work of a routing, measured by list coverage or by real search.

Work per query = nlist centroid scores + the sizes of the probed lists (distance evaluations): a
hardware-independent count. Coverage at p probes = share of a query's true top-k whose list is among
its first p lists; for uncompressed (flat) lists it equals recall@k exactly, otherwise an upper bound.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from ._types import F32, F64, I32, I64
from .partition import Partition

Z_ONE_SIDED_95 = 1.645


@dataclass(frozen=True)
class Curve:
    """Mean coverage and mean work at every probe count; index p - 1 holds p probes."""

    recall: F64
    work: F64
    ranks: I64
    """(n, k) zero-based rank of each true neighbor's list under the routing."""


def coverage_curve(part: Partition, x: F32, labels: I32, bias: F32 | None = None) -> Curve:
    """Coverage and work curves of routing `x` by `part` (+ `bias`), chunked over queries."""
    n, k = labels.shape
    nlist = part.nlist
    hits = np.zeros(nlist, dtype=np.int64)
    scanned = np.zeros(nlist, dtype=np.float64)
    ranks = np.empty((n, k), dtype=np.int64)
    sizes = part.sizes.astype(np.float64)
    step = part.chunk_rows()
    for s in range(0, n, step):
        e = min(n, s + step)
        S = part.scores(x[s:e], bias)
        ranked = np.argsort(-S, axis=1, kind="stable")
        pos = np.empty_like(ranked)
        np.put_along_axis(pos, ranked, np.arange(nlist)[None, :], axis=1)
        r = np.take_along_axis(pos, labels[s:e].astype(np.int64), axis=1)
        ranks[s:e] = r
        hits += np.bincount(r.ravel(), minlength=nlist)
        scanned += sizes[ranked].cumsum(axis=1).sum(axis=0)
    recall = hits.cumsum() / max(1, labels.size)
    work = nlist + scanned / max(1, n)
    return Curve(recall, work, ranks)


def interp_work(curve: Curve, target: float, nlist: int) -> float:
    """Work linearly interpolated to exactly `target` coverage, with no one-probe steps.

    Coverage reaches 1 when every list is probed, so any target in (0, 1] is reachable."""
    r = np.concatenate([[0.0], curve.recall])
    w = np.concatenate([[float(nlist)], curve.work])
    p = int(np.searchsorted(r, target))
    if p >= len(r):
        raise ValueError(f"coverage never reaches {target:g} (best {r[-1]:.4f}); are the labels right?")
    f = (target - r[p - 1]) / max(r[p] - r[p - 1], 1e-12)
    return float(w[p - 1] + f * (w[p] - w[p - 1]))


def per_query_recall(found: I64, truth: I64) -> F64:
    """Share of each query's true top-k present in its result row (ids; -1 never matches)."""
    k = truth.shape[1]
    hit = np.zeros(truth.shape, dtype=bool)
    for j in range(found.shape[1]):  # one result column at a time: (n, k) memory, not (n, k, k)
        hit |= found[:, j : j + 1] == truth
    hit &= truth >= 0
    r: F64 = hit.sum(axis=1) / k
    return r


def lower_bound(r: F64) -> float:
    """One-sided 95% lower confidence bound on the mean of per-query recalls."""
    if len(r) < 2:
        return float(r.mean()) if len(r) else 0.0
    return float(r.mean() - Z_ONE_SIDED_95 * r.std(ddof=1) / np.sqrt(len(r)))


class Evaluator(Protocol):
    """Per-query recall and work of a routing at a whole probe count."""

    def recall(self, bias: F32, nprobe: int) -> F64: ...
    def work(self, bias: F32, nprobe: int) -> F64: ...


class CoverageEvaluator:
    """Recall as list coverage: exact for flat lists, needs no search backend."""

    def __init__(self, part: Partition, x: F32, labels: I32) -> None:
        self._part, self._x, self._labels = part, x, labels
        self._ranks: tuple[bytes, I64] | None = None

    def _rank(self, bias: F32) -> I64:
        key = bias.tobytes()
        if self._ranks is None or self._ranks[0] != key:
            self._ranks = (key, coverage_curve(self._part, self._x, self._labels, bias).ranks)
        return self._ranks[1]

    def recall(self, bias: F32, nprobe: int) -> F64:
        r: F64 = (self._rank(bias) < nprobe).mean(axis=1)
        return r

    def work(self, bias: F32, nprobe: int) -> F64:
        lists, _ = self._part.route(self._x, nprobe, bias)
        return self._part.nlist + self._part.sizes[lists].sum(axis=1).astype(np.float64)


def choose_nprobe(ev: Evaluator, bias: F32, target: float, nlist: int, start: int = 1) -> int:
    """Smallest nprobe >= start whose one-sided 95% lower bound on recall reaches `target`.

    Recall grows with nprobe (up to ties): exponential search for a probe count that clears the
    target, then binary search between the last miss and that count."""

    def clears(p: int) -> bool:
        return lower_bound(ev.recall(bias, p)) >= target

    start = max(1, min(int(start), nlist))
    if clears(start):
        return start
    miss, hit, p = start, 0, start
    while p < nlist:
        p = min(nlist, 2 * p)
        if clears(p):
            hit = p
            break
        miss = p
    if not hit:
        best = float(ev.recall(bias, nlist).mean())
        raise ValueError(
            f"recall target {target:g} is out of reach: probing all {nlist} lists gives {best:.4f} "
            "(lower bound below target). Compressed codes cap recall; lower the target, re-rank "
            "with exact vectors, or check the truth ids"
        )
    while miss + 1 < hit:
        mid = (miss + hit) // 2
        if clears(mid):
            hit = mid
        else:
            miss = mid
    return hit
