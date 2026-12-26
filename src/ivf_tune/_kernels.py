"""Dense top-k kernels. Faiss's C++ BLAS + heap routines when Faiss is installed, numpy otherwise.

Every hot loop in fitting and routing is one of two calls: the top-k rows of a small matrix by inner
product (routing over centroids), or exact k-NN over the base vectors (ground truth). Both go straight
to ``faiss::knn_inner_product`` / ``faiss::knn_L2sqr`` without building an index, so no data is copied.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._types import F32, I64, Metric

faiss: Any
try:
    import faiss
except ImportError:  # pragma: no cover - exercised only without the faiss extra
    faiss = None

DENSE_CELLS = 1 << 24
"""Upper bound on query x row cells held at once by the numpy fallbacks and dense scoring."""


def has_faiss() -> bool:
    return faiss is not None


def rows_per_chunk(width: int, depth: int = 1) -> int:
    """Rows per chunk so a (rows, width, depth) block stays under DENSE_CELLS cells."""
    return max(1, DENSE_CELLS // max(1, width * depth))


def topk(x: F32, y: F32, k: int, metric: Metric = "ip") -> tuple[F32, I64]:
    """The k rows of `y` closest to each row of `x`, best first, with their scores.

    ip: largest inner product. l2: smallest squared distance. Inputs must be float32 C-contiguous."""
    n, d = x.shape
    m = y.shape[0]
    k = min(int(k), m)
    D = np.empty((n, k), dtype=np.float32)
    I = np.empty((n, k), dtype=np.int64)
    if n == 0 or k == 0:
        return D, I
    if faiss is not None:
        fn = faiss.knn_inner_product if metric == "ip" else faiss.knn_L2sqr
        fn(faiss.swig_ptr(x), faiss.swig_ptr(y), d, n, m, k, faiss.swig_ptr(D), faiss.swig_ptr(I))
        return D, I
    y2 = None if metric == "ip" else np.einsum("md,md->m", y, y)
    for s in range(0, n, rows_per_chunk(m)):
        e = min(n, s + rows_per_chunk(m))
        S = x[s:e] @ y.T
        if y2 is not None:  # rank by -|x - y|^2 = 2<x, y> - |y|^2 - |x|^2
            S = 2 * S - y2[None, :]
        part = np.argpartition(-S, k - 1, axis=1)[:, :k] if k < m else np.broadcast_to(np.arange(m), S.shape)
        order = np.argsort(-np.take_along_axis(S, part, axis=1), axis=1, kind="stable")
        idx = np.take_along_axis(part, order, axis=1)
        top = np.take_along_axis(S, idx, axis=1)
        if y2 is not None:
            top = np.einsum("nd,nd->n", x[s:e], x[s:e])[:, None] - top
        D[s:e], I[s:e] = top, idx
    return D, I


def merge(d0: F32, i0: I64, d1: F32, i1: I64, metric: Metric) -> tuple[F32, I64]:
    """Merge two sorted (rows, k) result sets into one sorted (rows, k): Faiss's C++ merge, else numpy."""
    if faiss is not None:
        out_d, out_i = faiss.merge_knn_results(
            np.ascontiguousarray(np.stack([d0, d1])),
            np.ascontiguousarray(np.stack([i0, i1])),
            keep_max=metric == "ip",
        )
        return out_d, out_i
    md, mi = np.concatenate([d0, d1], axis=1), np.concatenate([i0, i1], axis=1)
    sel = np.argsort(-md if metric == "ip" else md, axis=1, kind="stable")[:, : d0.shape[1]]
    return np.take_along_axis(md, sel, axis=1), np.take_along_axis(mi, sel, axis=1)
