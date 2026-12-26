"""Per-query early stopping for IVF search: a variant of the patience rule.

Lists are probed in routing order, `chunk` lists per step, through the backend's own scan
(Faiss search_preassigned). A query stops once `patience` consecutive steps leave its running top-k
unchanged, or after `max_probes` lists. Queries that stop drop out of the batch, so later Faiss calls
only scan the still-active rows.

The rule is from Busolin et al., "Early Exit Strategies for Approximate k-NN Search in Dense
Retrieval", CIKM 2024 (arXiv:2408.04981). Their rule stops when the top-k overlap between checks stays
above a threshold for a number of clusters; here any change of the top-`stop_k` resets the count
(threshold 1), and the count moves in steps of `chunk` lists.

Use it through ivf_tune.search(..., stop=ivf_tune.Patience(...)). search_patience is the 0.2 entry
point, kept as a deprecated alias.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from ._kernels import merge, rows_per_chunk, topk
from ._types import F32, I64, as_queries
from .backends.base import Searchable
from .partition import Partition
from .tuning import Patience, Tuning


def patience_search(
    backend: Searchable, part: Partition, q: F32, k: int, bias: F32 | None, stop: Patience
) -> tuple[F32, I64, I64]:
    """(D, I, probes) for validated queries `q`. Routes `max_probes` lists per query up front, in blocks
    of rows so the (rows, max_probes) routing buffers stay under the dense-cell budget."""
    sk = k if stop.stop_k is None else int(stop.stop_k)
    if not 1 <= sk <= k:
        raise ValueError(f"stop_k must be between 1 and k; got {stop.stop_k}")
    pmax = min(int(stop.max_probes), part.nlist)
    n = len(q)
    D = np.empty((n, k), dtype=np.float32)
    I = np.empty((n, k), dtype=np.int64)
    probes = np.empty(n, dtype=np.int64)
    rows = rows_per_chunk(pmax)
    for s in range(0, n, rows):
        e = min(n, s + rows)
        D[s:e], I[s:e], probes[s:e] = _block(backend, part, q[s:e], k, sk, bias, pmax, stop)
    return D, I, probes


def _block(
    backend: Searchable,
    part: Partition,
    q: F32,
    k: int,
    sk: int,
    bias: F32 | None,
    pmax: int,
    stop: Patience,
) -> tuple[F32, I64, I64]:
    xa = part.augment(q)
    score, lists = topk(xa, part.router(bias), pmax, "ip")
    biased = bias is not None and bool(bias.any())
    n = len(q)
    ip = part.metric == "ip"
    worst = np.float32(-np.inf) if ip else np.float32(np.inf)
    sign = np.float32(1.0 if ip else -1.0)  # compare as higher-is-better
    D = np.full((n, k), worst, dtype=np.float32)
    I = np.full((n, k), -1, dtype=np.int64)
    probes = np.zeros(n, dtype=np.int64)
    calm = np.zeros(n, dtype=np.int64)
    active = np.arange(n)
    chunk = int(stop.chunk)
    for s in range(0, pmax, chunk):
        if len(active) == 0:
            break
        e = min(pmax, s + chunk)
        step_lists = np.ascontiguousarray(lists[active, s:e])
        # Coarse distances only for the lists a step opens: with a bias, the routing score is not one.
        coarse = part.coarse(xa[active], step_lists, None if biased else score[active, s:e])
        d, i = backend.search_lists(np.ascontiguousarray(q[active]), step_lists, coarse, k)
        old_d, old_i = D[active], I[active]
        # Results are sorted, so the step's best decides whether it changes the top-sk and the pool.
        valid = i[:, 0] >= 0
        best = sign * d[:, 0]
        changed = valid & (best > sign * old_d[:, sk - 1])
        moved = np.nonzero(valid & (best > sign * old_d[:, -1]))[0]
        if len(moved):
            md, mi = merge(old_d[moved], old_i[moved], d[moved], i[moved], part.metric)
            D[active[moved]] = md
            I[active[moved]] = mi
        probes[active] += e - s
        calm[active] = np.where(changed, 0, calm[active] + 1)
        active = active[calm[active] < stop.patience]
    return D, I, probes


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
    tuning: Tuning | None = None,
) -> tuple[F32, I64, I64]:
    """Deprecated since 0.3: use ivf_tune.search(index, tuning, x, k, stop=Patience(...),
    return_probes=True).

    (D, I, probes): top-k like index.search, plus the number of lists each query opened. tuning: the
    routing to follow, checked against the index like in ivf_tune.search. bias: a raw per-list bias
    array instead (checked only for shape), or neither for plain centroid order.
    """
    warnings.warn(
        "search_patience is deprecated; use ivf_tune.search(index, tuning, x, k, "
        "stop=ivf_tune.Patience(patience, chunk, max_probes, stop_k), return_probes=True)",
        DeprecationWarning,
        stacklevel=2,
    )
    from .api import as_backend

    backend = as_backend(index)
    if not isinstance(backend, Searchable):
        raise TypeError(f"{type(backend).__name__} cannot search")
    stop = Patience(int(patience), int(chunk), int(max_probes), stop_k)  # validates its own fields
    if k < 1:
        raise ValueError(f"k must be at least 1; got {k}")
    part = backend.partition
    if tuning is not None:
        if bias is not None:
            raise ValueError("pass tuning= or bias=, not both")
        tuning.check(part)
        bias = tuning.bias
    q = as_queries(x, part.dim)
    b = None if bias is None else part.check_bias(bias)
    return patience_search(backend, part, q, int(k), b, stop)
