"""Per-query early stopping for IVF search: the patience rule.

Lists are probed in routing order, `chunk` lists per step, through the backend's own scan
(Faiss search_preassigned). A query stops once `patience` consecutive steps leave its running top-k
unchanged, or after `max_probes` lists. Queries that stop drop out of the batch, so later Faiss calls
only scan the still-active rows.

The rule is from Busolin et al., "Early Exit Strategies for Approximate k-NN Search in Dense
Retrieval", CIKM 2024 (arXiv:2408.04981).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from ._kernels import topk
from ._types import F32, I64, as_queries
from .backends.base import Searchable


def _merge(d0: F32, i0: I64, d1: F32, i1: I64, ip: bool) -> tuple[F32, I64]:
    """Merge two sorted (rows, k) result sets into one: Faiss's C++ shard merge, else numpy."""
    try:
        import faiss
    except ImportError:  # pragma: no cover
        md, mi = np.concatenate([d0, d1], axis=1), np.concatenate([i0, i1], axis=1)
        sel = np.argsort(-md if ip else md, axis=1, kind="stable")[:, : d0.shape[1]]
        return np.take_along_axis(md, sel, axis=1), np.take_along_axis(mi, sel, axis=1)
    out_d, out_i = faiss.merge_knn_results(
        np.ascontiguousarray(np.stack([d0, d1])), np.ascontiguousarray(np.stack([i0, i1])), keep_max=ip
    )
    return out_d, out_i


def search_patience(
    index: Any,
    x: ArrayLike,
    k: int,
    patience: int,
    *,
    max_probes: int,
    chunk: int = 8,
    bias: ArrayLike | None = None,
    stop_k: int | None = None,
) -> tuple[F32, I64, I64]:
    """(D, I, probes): top-k like index.search, plus the number of lists each query opened.

    index: a Faiss IndexIVF or an ivf_tune Searchable backend. bias: per-list routing biases (for
    example Tuning.bias), or None for plain centroid order. patience counts steps of `chunk` lists.
    stop_k: a step counts as a change only if it alters the running top-`stop_k` (default k). Set it
    to the final answer size when k is a larger candidate pool for reranking, so that patience
    watches the answer rather than the tail of the pool.
    """
    from .api import as_backend

    backend = as_backend(index)
    if not isinstance(backend, Searchable):
        raise TypeError(f"{type(backend).__name__} cannot search")
    if patience < 1 or chunk < 1 or max_probes < 1 or k < 1:
        raise ValueError("patience, chunk, max_probes and k must be at least 1")
    sk = k if stop_k is None else int(stop_k)
    if not 1 <= sk <= k:
        raise ValueError(f"stop_k must be between 1 and k; got {stop_k}")
    part = backend.partition
    q = as_queries(x, part.dim)
    b = None if bias is None else part.check_bias(bias)
    pmax = min(int(max_probes), part.nlist)
    # Coarse distances only for the lists a step opens: with a bias, the routing score is not one.
    xa = part.augment(q)
    score, lists = topk(xa, part.router(b), pmax, "ip")
    biased = b is not None and bool(b.any())
    x2 = None if part.metric == "ip" else np.einsum("nd,nd->n", xa[:, :-1], xa[:, :-1])
    n = len(q)
    ip = part.metric == "ip"
    worst = np.float32(-np.inf) if ip else np.float32(np.inf)
    D = np.full((n, k), worst, dtype=np.float32)
    I = np.full((n, k), -1, dtype=np.int64)
    probes = np.zeros(n, dtype=np.int64)
    calm = np.zeros(n, dtype=np.int64)
    active = np.arange(n)
    for s in range(0, pmax, chunk):
        if len(active) == 0:
            break
        e = min(pmax, s + chunk)
        step_lists = np.ascontiguousarray(lists[active, s:e])
        plain = part.label_scores(q[active], step_lists) if biased else score[active, s:e]
        coarse = plain if x2 is None else np.subtract(x2[active, None], plain, dtype=np.float32)
        d, i = backend.search_lists(
            np.ascontiguousarray(q[active]), step_lists, np.ascontiguousarray(coarse, dtype=np.float32), k
        )
        old_d, old_i = D[active], I[active]
        # Results are sorted, so the step's best decides whether it changes the top-sk and the pool.
        valid = i[:, 0] >= 0
        sign = np.float32(1.0 if ip else -1.0)  # compare as higher-is-better
        best = sign * d[:, 0]
        changed = valid & (best > sign * old_d[:, sk - 1])
        rows = np.nonzero(valid & (best > sign * old_d[:, -1]))[0]
        if len(rows):
            md, mi = _merge(old_d[rows], old_i[rows], d[rows], i[rows], ip)
            D[active[rows]] = md
            I[active[rows]] = mi
        probes[active] += e - s
        calm[active] = np.where(changed, 0, calm[active] + 1)
        active = active[calm[active] < patience]
    return D, I, probes
