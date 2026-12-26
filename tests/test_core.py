"""Library-independent properties, run with and without faiss (the CI "no-faiss" job runs only this)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import ivf_tune
from ivf_tune import Partition, Patience, Tuning, _kernels
from ivf_tune._eval import choose_nprobe, coverage_curve, interp_work, lower_bound, per_query_recall
from ivf_tune._types import F32, F64, I64

FAST = settings(max_examples=30, deadline=None)
seeds = st.integers(0, 2**32 - 1)


def blobs(seed: int, nlist: int = 24, d: int = 8, n: int = 3000) -> tuple[F32, F32, I64]:
    """Centroids, base vectors near them (skewed sizes) and the list of each vector."""
    rng = np.random.default_rng(seed)
    cents = (3 * rng.normal(size=(nlist, d))).astype(np.float32)
    w = rng.pareto(1.0, nlist) + 0.1
    which = rng.choice(nlist, size=n, p=w / w.sum())
    base = (cents[which] + rng.normal(size=(n, d))).astype(np.float32)
    assign = ((base[:, None, :] - cents[None]) ** 2).sum(-1).argmin(axis=1)
    return cents, base, assign.astype(np.int64)


@FAST
@given(seed=seeds, metric=st.sampled_from(["l2", "ip"]), offset=st.sampled_from([0.0, 100.0]))
def test_zero_bias_routes_to_the_nearest_centroid(seed: int, metric: str, offset: float) -> None:
    rng = np.random.default_rng(seed)
    cents = (rng.normal(size=(40, 6)) + offset).astype(np.float32)
    x = (rng.normal(size=(50, 6)) + offset).astype(np.float32)
    part = Partition(cents, np.ones(40), metric)  # type: ignore[arg-type]
    lists, _ = part.route(x, 3)
    c64, x64 = cents.astype(np.float64), x.astype(np.float64)
    score = -((x64[:, None, :] - c64[None]) ** 2).sum(-1) if metric == "l2" else x64 @ c64.T
    best = score.max(axis=1)
    chosen = np.take_along_axis(score, lists[:, :1], axis=1)[:, 0]
    scale = 1e-4 * (1 + np.abs(best))
    assert (chosen >= best - scale).all()  # best list up to float32 ties


@FAST
@given(seed=seeds, shift=st.sampled_from([-4.0, 0.5, 8.0]))
def test_adding_a_constant_to_the_bias_keeps_the_routing(seed: int, shift: float) -> None:
    rng = np.random.default_rng(seed)
    cents, _, _ = blobs(seed)
    part = Partition(cents, np.ones(len(cents)), "l2")
    x = (3 * rng.normal(size=(60, cents.shape[1]))).astype(np.float32)
    bias = rng.normal(size=len(cents)).astype(np.float32)
    s0 = part.scores(x, bias).astype(np.float64)
    lists, coarse = part.route(x, 4, bias + np.float32(shift))
    l0, c0 = part.route(x, 4, bias)
    picked = np.take_along_axis(s0, lists, axis=1)
    want = np.take_along_axis(s0, l0, axis=1)
    np.testing.assert_allclose(picked, want, atol=1e-3 * (1 + np.abs(want)).max())
    same = lists == l0
    np.testing.assert_allclose(coarse[same], c0[same], rtol=1e-5, atol=1e-3)  # bias never changes coarse


@FAST
@given(seed=seeds, t1=st.floats(0.05, 1.0), t2=st.floats(0.05, 1.0))
def test_interpolated_work_grows_with_the_target(seed: int, t1: float, t2: float) -> None:
    cents, base, assign = blobs(seed)
    rng = np.random.default_rng(seed + 1)
    x = base[rng.choice(len(base), 200)] + rng.normal(size=(200, base.shape[1])).astype(np.float32)
    backend = ivf_tune.ArrayBackend(cents, assign, "l2", base=base)
    labels = backend.owners(backend.exact_neighbors(x, 5))
    curve = coverage_curve(backend.partition, x, labels)
    lo, hi = sorted((t1, t2))
    assert interp_work(curve, lo, len(cents)) <= interp_work(curve, hi, len(cents)) + 1e-9
    assert np.all(np.diff(curve.recall) >= 0)
    assert np.all(np.diff(curve.work) >= 0)


class Thresholds:
    """Evaluator whose query i is fully recalled from probe count thr[i] on: monotone in nprobe."""

    def __init__(self, thr: I64) -> None:
        self.thr = thr

    def recall(self, bias: F32, nprobe: int) -> F64:
        r: F64 = (self.thr <= nprobe).astype(np.float64)
        return r

    def work(self, bias: F32, nprobe: int) -> F64:
        return np.full(len(self.thr), float(nprobe))


@FAST
@given(seed=seeds, nlist=st.integers(1, 300), target=st.floats(0.5, 0.97), start=st.integers(1, 40))
def test_choose_nprobe_is_the_smallest_count_that_clears(
    seed: int, nlist: int, target: float, start: int
) -> None:
    thr = np.random.default_rng(seed).integers(1, nlist + 1, size=400)
    ev = Thresholds(thr)
    b = np.zeros(nlist, np.float32)
    s = max(1, min(start, nlist))
    clears = [p for p in range(s, nlist + 1) if lower_bound(ev.recall(b, p)) >= target]
    if not clears:
        with pytest.raises(ValueError, match="out of reach"):
            choose_nprobe(ev, b, target, nlist, start)
        return
    assert choose_nprobe(ev, b, target, nlist, start) == clears[0]


@FAST
@given(seed=seeds, k=st.integers(1, 30), width=st.integers(1, 40))
def test_recall_at_k_counts_shared_ids(seed: int, k: int, width: int) -> None:
    rng = np.random.default_rng(seed)
    truth = np.stack([rng.choice(100, k, replace=False) for _ in range(20)]).astype(np.int64)
    found = rng.integers(-1, 100, size=(20, width)).astype(np.int64)
    want = np.array([len(set(f.tolist()) & set(t.tolist())) / k for f, t in zip(found, truth, strict=True)])
    np.testing.assert_allclose(ivf_tune.recall_at_k(found, truth), want)
    np.testing.assert_allclose(per_query_recall(found, truth), want)


@FAST
@given(
    seed=seeds,
    nprobe=st.integers(1, 1000),
    ntotal=st.none() | st.integers(1, 10**9),
    stop=st.none() | st.builds(Patience, st.integers(1, 9), st.integers(1, 16), st.integers(1, 999)),
)
def test_save_then_load_is_the_identity(
    tmp_path_factory: pytest.TempPathFactory,
    seed: int,
    nprobe: int,
    ntotal: int | None,
    stop: Patience | None,
) -> None:
    bias = np.random.default_rng(seed).normal(size=17).astype(np.float32)
    t = Tuning(bias, nprobe, "ip", f"17:4:{seed:032x}", ntotal=ntotal, stopping=stop)
    u = Tuning.load(t.save(tmp_path_factory.mktemp("t") / "t"))
    np.testing.assert_array_equal(u.bias, t.bias)
    assert (u.nprobe, u.metric, u.fingerprint, u.ntotal, u.stopping, u.report) == (
        nprobe,
        "ip",
        t.fingerprint,
        ntotal,
        stop,
        None,
    )


@pytest.mark.parametrize("metric", ["ip", "l2"])
def test_merge_fallback_matches(metric: str, monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(0)
    a = np.sort(rng.normal(size=(50, 7)).astype(np.float32), axis=1)
    b = np.sort(rng.normal(size=(50, 7)).astype(np.float32), axis=1)
    if metric == "ip":
        a, b = a[:, ::-1].copy(), b[:, ::-1].copy()
    ia, ib = rng.integers(0, 1000, (50, 7)), rng.integers(1000, 2000, (50, 7))
    D, I = _kernels.merge(a, ia, b, ib, metric)  # type: ignore[arg-type]
    monkeypatch.setattr(_kernels, "faiss", None)
    D1, I1 = _kernels.merge(a, ia, b, ib, metric)  # type: ignore[arg-type]
    np.testing.assert_array_equal(D, D1)
    np.testing.assert_array_equal(I, I1)
    both = np.concatenate([a, b], axis=1)
    want = -np.sort(-both, axis=1)[:, :7] if metric == "ip" else np.sort(both, axis=1)[:, :7]
    np.testing.assert_array_equal(D, want)


def test_array_backend_fit_and_route_without_a_search_library(tmp_path: Path) -> None:
    cents, base, assign = blobs(3, nlist=32, d=8, n=6000)
    rng = np.random.default_rng(4)
    q = (cents[rng.integers(0, 32, 4000)] + rng.normal(size=(4000, 8))).astype(np.float32)
    backend = ivf_tune.ArrayBackend(cents, assign, "l2", base=base)
    t = ivf_tune.fit(backend, q, target=0.9, arms=[ivf_tune.Arm(0.2, 1.0)], steps=50, holdout=3000)
    assert t.report is not None
    assert t.report.measure == "coverage"
    assert t.ntotal == len(base)
    lists, coarse = ivf_tune.route(backend, t, q[:20])
    assert lists.shape == coarse.shape == (20, t.nprobe)
    u = Tuning.load(t.save(tmp_path / "t"))
    np.testing.assert_array_equal(ivf_tune.route(backend, u, q[:20])[0], lists)
