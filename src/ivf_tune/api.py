"""Public entry points: fit, search, route."""

from __future__ import annotations

import logging
import warnings
import weakref
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import Any, Literal, overload

import numpy as np
from numpy.typing import ArrayLike

from ._eval import CoverageEvaluator, Evaluator, choose_nprobe, coverage_curve, interp_work, per_query_recall
from ._fit import DEFAULT_ARMS, Arm, candidates, fit_bias
from ._types import F32, F64, I32, I64, UnsupportedIndexError, as_queries
from .backends.base import Backend, ExactSearch, NativeSearch, Searchable
from .partition import Partition
from .tuning import ArmResult, Patience, ProbeSummary, Report, Routing, ShiftResult, Tuning

Log = Callable[[str], None]

logger = logging.getLogger("ivf_tune")

DEFAULT_WORKERS = 4
"""Arms fitted at once. Each arm's numpy and BLAS work is itself multithreaded, so more threads than
this oversubscribe the cores without finishing sooner."""


class _Unset:
    def __repr__(self) -> str:
        return "<unset>"


_UNSET: Any = _Unset()

_FAISS_BACKENDS: weakref.WeakKeyDictionary[Any, Any] = weakref.WeakKeyDictionary()


def as_backend(index: Any, base: ArrayLike | None = None, base_ids: ArrayLike | None = None) -> Backend:
    """`index` itself if it is a Backend, else a FaissIVF over a Faiss IndexIVF.

    Without base vectors, the FaissIVF is cached per index object (weakly, so the index can still be
    freed) and rebuilt when the index is retrained, grown or given new inverted lists."""
    return _backend(index, base, base_ids)


def _backend(index: Any, base: ArrayLike | None, base_ids: ArrayLike | None, deep: bool = False) -> Backend:
    if isinstance(index, Backend):
        if base is not None or base_ids is not None:
            raise ValueError("pass base vectors to the backend itself, not to fit()")
        return index
    try:
        from .backends.faiss_ivf import FaissIVF
    except ImportError as error:
        raise UnsupportedIndexError(
            f"{type(index).__name__} is not an ivf_tune Backend, and faiss is not installed "
            "to read it as a Faiss index"
        ) from error
    if base is not None or base_ids is not None:
        return FaissIVF(index, base, base_ids)
    cached = _FAISS_BACKENDS.get(index) if _weakrefable(index) else None
    if cached is None or not cached.is_current(deep):
        cached = FaissIVF(index)
        if _weakrefable(index):
            _FAISS_BACKENDS[index] = cached
    backend: Backend = cached
    return backend


def _weakrefable(obj: Any) -> bool:
    try:
        weakref.ref(obj)
    except TypeError:
        return False
    return True


def route(index: Any, tuning: Tuning, x: ArrayLike, nprobe: int | None = None) -> tuple[I64, F32]:
    """Lists to probe per query, best first, and their plain centroid distances.

    This is the integration point for engines without a search backend here: scan these lists with
    the engine's own code. `index` may be a Backend, a Partition, or a Faiss IndexIVF."""
    part = index if isinstance(index, Partition) else as_backend(index).partition
    tuning.check(part)
    q = as_queries(x, part.dim)
    return part.route(q, _nprobe(tuning, nprobe), tuning.bias)


@overload
def search(
    index: Any,
    tuning: Tuning,
    x: ArrayLike,
    k: int,
    nprobe: int | None = None,
    *,
    stop: Patience | None = None,
    return_probes: Literal[False] = False,
) -> tuple[F32, I64]: ...


@overload
def search(
    index: Any,
    tuning: Tuning,
    x: ArrayLike,
    k: int,
    nprobe: int | None = None,
    *,
    stop: Patience | None = None,
    return_probes: Literal[True],
) -> tuple[F32, I64, I64]: ...


def search(
    index: Any,
    tuning: Tuning,
    x: ArrayLike,
    k: int,
    nprobe: int | None = None,
    *,
    stop: Patience | None = None,
    return_probes: bool = False,
) -> tuple[F32, I64] | tuple[F32, I64, I64]:
    """Search with the tuned routing. Returns (D, I) exactly like index.search.

    nprobe defaults to the tuned probe count; values above nlist are clamped, as in Faiss.
    stop: per-query early stopping (default: tuning.stopping, usually None for a fixed nprobe). With
    stopping, nprobe if given replaces stop.max_probes. return_probes: also return the number of lists
    each query opened, as (D, I, probes)."""
    backend = as_backend(index)
    if not isinstance(backend, Searchable):
        raise TypeError(
            f"{type(backend).__name__} cannot search; use ivf_tune.route and the engine's own scan"
        )
    part = backend.partition
    tuning.check(part)
    if int(k) < 1:
        raise ValueError(f"k must be at least 1; got {k}")
    q = as_queries(x, part.dim)
    stop = tuning.stopping if stop is None else stop
    if stop is not None:
        from .stopping import patience_search

        if nprobe is not None:
            stop = replace(stop, max_probes=_nprobe(tuning, nprobe))
        D, I, probes = patience_search(backend, part, q, int(k), tuning.bias, stop)
        return (D, I, probes) if return_probes else (D, I)
    p = _nprobe(tuning, nprobe)
    if not tuning.uses_bias and isinstance(backend, NativeSearch):  # identical results, zero overhead
        D, I = backend.search_native(q, int(k), p)
    else:
        lists, coarse = part.route(q, p, tuning.bias)
        D, I = backend.search_lists(q, lists, coarse, int(k))
    if return_probes:
        return D, I, np.full(len(q), min(p, part.nlist), dtype=np.int64)
    return D, I


def recall_at_k(found: ArrayLike, truth: ArrayLike) -> F64:
    """Per-query recall: the share of each row of `truth` (n, k) present in the same row of `found`.

    Average it for recall@k. Ids of -1 (Faiss's "no result") never count as a hit."""
    f = np.asarray(found, dtype=np.int64)
    t = np.asarray(truth, dtype=np.int64)
    if f.ndim != 2 or t.ndim != 2 or len(f) != len(t):
        raise ValueError(
            f"found and truth must be 2-D with the same number of rows; got {f.shape}, {t.shape}"
        )
    return per_query_recall(f, t)


def _nprobe(tuning: Tuning, nprobe: int | None) -> int:
    p = tuning.nprobe if nprobe is None else int(nprobe)
    if p < 1:
        raise ValueError(f"nprobe must be at least 1; got {p}")
    return p


class _SearchEvaluator:
    """Recall from real search through the backend; results cached per (bias, nprobe)."""

    def __init__(self, backend: Searchable, part: Partition, x: F32, truth: I64) -> None:
        self._backend, self._part, self._x, self._truth = backend, part, x, truth
        self._seen: dict[tuple[bytes, int], tuple[F64, F64]] = {}

    def _run(self, bias: F32, nprobe: int) -> tuple[F64, F64]:
        key = (bias.tobytes(), nprobe)
        if key not in self._seen:
            lists, coarse = self._part.route(self._x, nprobe, bias)
            _, found = self._backend.search_lists(self._x, lists, coarse, self._truth.shape[1])
            work = self._part.nlist + self._part.sizes[lists].sum(axis=1).astype(np.float64)
            self._seen[key] = (per_query_recall(found, self._truth), work)
        return self._seen[key]

    def recall(self, bias: F32, nprobe: int) -> F64:
        return self._run(bias, nprobe)[0]

    def work(self, bias: F32, nprobe: int) -> F64:
        return self._run(bias, nprobe)[1]


def _split(n: int, holdout: int, max_fit: int, seed: int) -> tuple[I64, I64, I64]:
    """Disjoint random (select, check, fit) rows: select picks the arm, check reports."""
    n_hold = min(holdout, n // 3)
    if n_hold < 500:
        raise ValueError(f"need at least 1,500 queries; got {n:,}")
    order = np.random.default_rng(seed).permutation(n)
    return order[: n_hold // 2], order[n_hold // 2 : n_hold], order[n_hold:][:max_fit]


def _truth(backend: Backend, x: F32, truth: ArrayLike | None, k: int, name: str) -> I64:
    if truth is None:
        if not isinstance(backend, ExactSearch):
            raise ValueError(f"{type(backend).__name__} cannot compute exact neighbors: pass {name}=")
        return backend.exact_neighbors(x, k)
    t = np.asarray(truth, dtype=np.int64)
    if t.ndim != 2 or t.shape[0] != len(x) or t.shape[1] < k:
        raise ValueError(f"{name} must have shape ({len(x)}, >= {k}); got {t.shape}")
    return np.ascontiguousarray(t[:, :k])


def fit(
    index: Any,
    queries: ArrayLike,
    truth: ArrayLike | None = None,
    *,
    k: int = 10,
    target: float = 0.95,
    base: ArrayLike | None = None,
    base_ids: ArrayLike | None = None,
    shift_queries: ArrayLike | None = None,
    shift_truth: ArrayLike | None = None,
    arms: Sequence[Arm] = DEFAULT_ARMS,
    max_fit: int = 50_000,
    holdout: int = 6000,
    min_gain: float = 0.01,
    steps: int = 400,
    seed: int = 0,
    workers: int | None = None,
    verbose: bool = False,
    log: Log | None = _UNSET,
) -> Tuning:
    """Learn per-list biases and a probe count for `target` recall@k.

    index: a Faiss IndexIVF or any ivf_tune Backend. queries: a sample of real queries (20,000 or
    more; with fewer the fit tends to keep the centroids). truth: their exact top-k stored ids;
    computed if omitted (IVF-Flat, base= vectors, or a backend with exact search).

    Queries are split into fit / select / check rows. The tuning keeps the plain centroids (zero bias),
    and still sets nprobe, unless the best bias passes three checks: it cuts interpolated work by at least
    min_gain on the select rows; it does not raise interpolated work on shift_queries; and at whole
    probe counts it cuts real work on the select rows. ValueError on bad inputs or an unreachable target.
    Arms are fitted in parallel on `workers` threads (default 4, at most one per arm).

    Progress goes to the "ivf_tune" logger at INFO level; verbose=True also prints it. log: deprecated
    since 0.3 (0.2 printed by default); a callable receiving each progress line, or None for silence.
    """
    if log is not _UNSET:
        warnings.warn(
            "fit(log=...) is deprecated; fit is silent by default. Use verbose=True to print progress, "
            'or configure logging.getLogger("ivf_tune")',
            DeprecationWarning,
            stacklevel=2,
        )
    sink: Log | None = (print if verbose else None) if log is _UNSET else log

    def say(message: str) -> None:
        logger.info(message)
        if sink is not None:
            sink(message)

    if not 0 < target <= 1:
        raise ValueError(f"target is a recall between 0 and 1; got {target}")
    if not arms:
        raise ValueError("arms must list at least one Arm")
    backend = _backend(index, base, base_ids, deep=True)
    part = backend.partition
    if not 1 <= k <= part.ntotal:
        raise ValueError(f"k must be between 1 and the number of stored vectors; got {k}")
    x = as_queries(queries, part.dim)
    if truth is None:
        say(f"computing exact top-{k} for {len(x):,} queries")
    t = _truth(backend, x, truth, k, "truth")
    labels: I32 = backend.owners(t)

    sel, chk, fit_rows = _split(len(x), holdout, max_fit, seed)
    measure: Literal["search", "coverage"] = "search" if isinstance(backend, Searchable) else "coverage"
    say(
        f"{len(x):,} queries: {len(fit_rows):,} fit, {len(sel):,} select, {len(chk):,} check; "
        f"nlist {part.nlist}, metric {part.metric}, recall by {measure}"
    )

    x_sel, l_sel = x[sel], labels[sel]

    def select_work(b: F32) -> float:
        return interp_work(coverage_curve(part, x_sel, l_sel, b), target, part.nlist)

    zero = part.zero_bias()
    base_cost = select_work(zero)
    cands = candidates(part, x[fit_rows], labels[fit_rows])

    def run(arm: Arm) -> tuple[ArmResult, F32]:
        b = fit_bias(cands, part.sizes, arm, steps)
        return ArmResult(arm, select_work(b)), b

    # Arms are independent and numpy releases the GIL inside its loops, so threads scale with cores.
    with ThreadPoolExecutor(max_workers=max(1, min(len(arms), workers or DEFAULT_WORKERS))) as pool:
        results = list(pool.map(run, arms))
    for r, _ in results:
        arm, cost = r.arm, r.select_work_interp
        say(
            f"  tau {arm.tau_frac:<4} gamma {arm.gamma:<3} lam {arm.lam:g}: select work {cost:,.0f} "
            f"({100 * (cost / base_cost - 1):+.2f}% vs centroids {base_cost:,.0f})"
        )
    best, best_bias = min(results, key=lambda r: r[0].select_work_interp)

    # Check 1: enough interpolated gain on the select queries.
    if best.select_work_interp <= base_cost * (1 - min_gain):
        routing, reason = Routing.BIASES, "lower work on held-out queries"
    else:
        routing, reason = (
            Routing.CENTROIDS,
            f"best bias saved less than {100 * min_gain:g}% on held-out queries",
        )

    # Check 2: no regression on queries from a different distribution.
    shift = None
    if shift_queries is not None and routing is Routing.BIASES:
        xs = as_queries(shift_queries, part.dim, "shift_queries")
        ls = backend.owners(_truth(backend, xs, shift_truth, k, "shift_truth"))
        sb = interp_work(coverage_curve(part, xs, ls), target, part.nlist)
        st = interp_work(coverage_curve(part, xs, ls, best_bias), target, part.nlist)
        shift = ShiftResult(len(xs), sb, st)
        say(f"  shift queries: {st:,.0f} vs centroids {sb:,.0f}")
        if st > sb:
            routing, reason = Routing.CENTROIDS, "biases raised work on the shift queries"

    def evaluator(rows: I64) -> Evaluator:
        if isinstance(backend, Searchable):
            return _SearchEvaluator(backend, part, x[rows], t[rows])
        return CoverageEvaluator(part, x[rows], labels[rows])

    ev_sel, ev_chk = evaluator(sel), evaluator(chk)

    def summary(b: F32) -> ProbeSummary:
        curve = coverage_curve(part, x_sel, l_sel, b)
        start = int(np.searchsorted(curve.recall, target)) + 1
        p = choose_nprobe(ev_sel, b, target, part.nlist, start)
        return ProbeSummary(
            p,
            float(ev_sel.work(b, p).mean()),
            float(ev_chk.recall(b, p).mean()),
            float(ev_chk.work(b, p).mean()),
        )

    # Check 3: interpolated coverage can promise a saving that a whole probe count does not deliver.
    centroids = tuned = summary(zero)
    if routing is Routing.BIASES:
        tuned = summary(best_bias)
        if tuned.select_work >= centroids.select_work:
            routing, reason = (
                Routing.CENTROIDS,
                "at whole probe counts the biases did not cut work on held-out queries",
            )
            tuned = centroids

    uses_bias = routing is Routing.BIASES
    report = Report(
        metric=part.metric,
        nlist=part.nlist,
        k=k,
        target=target,
        fit_queries=len(fit_rows),
        select_queries=len(sel),
        check_queries=len(chk),
        measure=measure,
        centroids_select_work_interp=base_cost,
        arms=tuple(r for r, _ in results),
        chosen_arm=best.arm if uses_bias else None,
        routing=routing,
        reason=reason,
        shift=shift,
        centroids=centroids,
        tuned=tuned,
    )
    say(f"decision: {routing.value} ({reason})")
    say(
        f"centroids: nprobe {centroids.nprobe}, check recall@{k} {centroids.check_recall:.4f}, "
        f"work {centroids.check_work:,.0f}"
    )
    say(
        f"tuned:     nprobe {tuned.nprobe}, check recall@{k} {tuned.check_recall:.4f}, "
        f"work {tuned.check_work:,.0f} ({100 * report.work_change:+.2f}%)"
    )
    bias = best_bias if uses_bias else zero
    return Tuning(bias, tuned.nprobe, part.metric, part.fingerprint, report, ntotal=part.ntotal)


def exact_neighbors(
    index: Any, x: ArrayLike, k: int, base: ArrayLike | None = None, base_ids: ArrayLike | None = None
) -> I64:
    """Exact top-k stored ids of each query, through the backend's exact search."""
    backend = _backend(index, base, base_ids, deep=True)
    return _truth(backend, as_queries(x, backend.partition.dim), None, int(k), "truth")
