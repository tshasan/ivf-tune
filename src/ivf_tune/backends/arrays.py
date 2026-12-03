"""Backend from plain arrays: fit biases for any engine that exposes centroids and list assignments."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from .._kernels import topk
from .._types import F32, I32, I64, Metric, as_queries
from ..partition import Partition


def owners_from_sorted(ids: I64, sorted_ids: I64, sorted_owners: I32) -> I32:
    """List of each id given (sorted stored ids, their lists); ValueError on ids not stored."""
    if len(sorted_ids) == 0:
        raise ValueError("the index stores no vectors")
    pos = np.minimum(np.searchsorted(sorted_ids, ids), len(sorted_ids) - 1)
    if np.any(sorted_ids[pos] != ids):
        raise ValueError("ground-truth ids missing from the index (use the index's own ids, no -1)")
    return sorted_owners[pos]


class ArrayBackend:
    """Partition given as arrays, for engines other than Faiss (LanceDB, cuVS, ScaNN, pgvector, ...).

    centroids: (nlist, d) list representatives the engine routes by.
    assignments: (ntotal,) list of each stored vector.
    ids: (ntotal,) stored id of each vector; defaults to 0..ntotal-1.
    base: optional (ntotal, d) stored vectors, row-aligned with `ids`, to compute exact ground truth.

    It has no search of its own, so `fit` picks the probe count by list coverage (exact for flat lists).
    Apply the fitted biases in the engine with `ivf_tune.route`, or add `tuning.bias` to its list scores.
    """

    def __init__(
        self,
        centroids: ArrayLike,
        assignments: ArrayLike,
        metric: Metric,
        ids: ArrayLike | None = None,
        base: ArrayLike | None = None,
    ) -> None:
        a = np.ascontiguousarray(assignments, dtype=np.int64).ravel()
        c = np.ascontiguousarray(centroids, dtype=np.float32)
        nlist = len(c)
        if a.size and (int(np.min(a)) < 0 or int(np.max(a)) >= nlist):
            raise ValueError(f"assignments must lie in [0, {nlist})")
        self._partition = Partition(c, np.bincount(a, minlength=nlist), metric)
        i = np.arange(len(a), dtype=np.int64) if ids is None else np.ascontiguousarray(ids, dtype=np.int64)
        if i.shape != a.shape:
            raise ValueError(f"ids must have shape {a.shape}; got {i.shape}")
        order = np.argsort(i, kind="stable")
        self._ids: I64 = i[order]
        self._owners: I32 = a[order].astype(np.int32)
        if np.any(self._ids[1:] == self._ids[:-1]):
            raise ValueError("ids contain duplicates")
        self._row_ids: I64 = i
        self._base: F32 | None = None
        if base is not None:
            self._base = as_queries(base, self._partition.dim, "base")
            if len(self._base) != len(a):
                raise ValueError(f"base has {len(self._base):,} rows but assignments has {len(a):,}")

    @property
    def partition(self) -> Partition:
        return self._partition

    def owners(self, ids: I64) -> I32:
        return owners_from_sorted(ids, self._ids, self._owners)

    def exact_neighbors(self, x: F32, k: int) -> I64:
        if self._base is None:
            raise ValueError("ArrayBackend needs base= vectors to compute exact neighbors; or pass truth=")
        _, rows = topk(x, self._base, k, self._partition.metric)
        return self._row_ids[rows]
