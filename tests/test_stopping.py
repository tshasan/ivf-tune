"""Real (batched) patience search against plain search over the same lists, and against a numpy replay."""

from __future__ import annotations

import faiss
import numpy as np
import pytest

import ivf_tune
from ivf_tune import Patience, Tuning
from ivf_tune._types import F32, I64
from ivf_tune.backends.faiss_ivf import FaissIVF
from ivf_tune.stopping import search_patience


def _index(kind: str, metric: int) -> tuple[faiss.IndexIVF, F32]:
    rng = np.random.default_rng(0)
    d, nlist = 32, 64
    xb = (rng.standard_normal((20_000, d)) + 3 * rng.standard_normal((1, d))).astype(np.float32)
    xq = rng.standard_normal((500, d)).astype(np.float32)
    quant = faiss.IndexFlatIP(d) if metric == faiss.METRIC_INNER_PRODUCT else faiss.IndexFlatL2(d)
    ivf: faiss.IndexIVF
    if kind == "flat":
        ivf = faiss.IndexIVFFlat(quant, d, nlist, metric)
    else:
        ivf = faiss.IndexIVFPQFastScan(quant, d, nlist, 16, 4, metric)
    ivf.train(xb)
    ivf.add(xb)
    return ivf, xq


def _plain(ivf: faiss.IndexIVF, bias: F32 | None = None) -> Tuning:
    part = FaissIVF(ivf).partition
    t = Tuning.centroids(part, 1)
    return t if bias is None else Tuning(bias, 1, part.metric, part.fingerprint)


def _stop(
    ivf: faiss.IndexIVF, xq: F32, k: int, stop: Patience, t: Tuning | None = None
) -> tuple[F32, I64, I64]:
    return ivf_tune.search(ivf, t or _plain(ivf), xq, k, stop=stop, return_probes=True)


CASES = [(k, m) for k in ("flat", "pqfs") for m in (faiss.METRIC_INNER_PRODUCT, faiss.METRIC_L2)]


@pytest.mark.parametrize(("kind", "metric"), CASES)
def test_unlimited_patience_equals_search_over_same_lists(kind: str, metric: int) -> None:
    ivf, xq = _index(kind, metric)
    pmax = 24
    D, I, probes = _stop(ivf, xq, 10, Patience(10_000, chunk=8, max_probes=pmax))
    assert (probes == pmax).all()
    backend = FaissIVF(ivf)
    lists, coarse = backend.partition.route(xq, pmax)
    D0, I0 = backend.search_lists(xq, lists, coarse, 10)
    # Compare sorted distances: equal distances may come back in either order.
    assert np.allclose(np.sort(D, axis=1), np.sort(D0, axis=1), rtol=1e-5, atol=1e-5)
    same = np.mean([len(set(a) & set(b)) / 10 for a, b in zip(I, I0, strict=True)])
    # 4-bit PQ codes tie often: equal distances, different ids at the tie. Exact for flat lists.
    assert same > (0.999 if kind == "flat" else 0.99)


@pytest.mark.parametrize(("kind", "metric"), CASES)
def test_patience_is_monotone_and_stops_early(kind: str, metric: int) -> None:
    ivf, xq = _index(kind, metric)
    _, I_full, _ = _stop(ivf, xq, 10, Patience(10_000, chunk=4, max_probes=64))
    last_probes = np.zeros(len(xq), dtype=np.int64)
    last_agree = -1.0
    for pat in (1, 2, 4, 8):
        _, I, probes = _stop(ivf, xq, 10, Patience(pat, chunk=4, max_probes=64))
        assert int(np.min(probes)) >= min(64, 4 * pat)  # at least one changing step, then pat calm steps
        # Each query's stop point can only move later as patience grows, so it scans a superset of
        # lists and its agreement with the full search can only grow.
        assert (probes >= last_probes).all()
        agree = float(np.mean([len(set(a) & set(b)) / 10 for a, b in zip(I, I_full, strict=True)]))
        assert agree >= last_agree - 1e-3  # ties on 4-bit codes may swap an id
        last_probes, last_agree = probes, agree
    assert last_probes.mean() < 64  # patience 8 x chunk 4 still stops some queries before every list


@pytest.mark.parametrize("metric", [faiss.METRIC_INNER_PRODUCT, faiss.METRIC_L2])
def test_real_stop_points_match_a_numpy_replay(metric: int) -> None:
    """For flat lists, the batched search stops each query exactly where a replay of the rule on exact
    per-list scores stops it (the benchmarks' 1M simulation is such a replay)."""
    ivf, xq = _index("flat", metric)
    xq = xq[:120]
    backend = FaissIVF(ivf)
    part = backend.partition
    ids, owners = backend._sorted_ids
    ivf.make_direct_map()  # this test's own index
    xb = ivf.reconstruct_batch(ids)
    k, chunk, patience, pmax = 10, 4, 2, 48
    _, _, probes = _stop(ivf, xq, k, Patience(patience, chunk=chunk, max_probes=pmax))
    lists, _ = part.route(xq, pmax)
    ip = metric == faiss.METRIC_INNER_PRODUCT
    for qi in range(len(xq)):
        score = xb @ xq[qi] if ip else -((xb - xq[qi]) ** 2).sum(axis=1)
        top: list[float] = []
        calm, opened = 0, 0
        for s in range(0, pmax, chunk):
            step = np.concatenate([score[owners == c] for c in lists[qi, s : s + chunk]])
            kth = top[k - 1] if len(top) >= k else -np.inf
            changed = len(step) > 0 and float(np.max(step)) > kth
            top = sorted([*top, *step.tolist()], reverse=True)[:k]
            opened += min(chunk, pmax - s)
            calm = 0 if changed else calm + 1
            if calm >= patience:
                break
        assert probes[qi] == opened, qi


def test_bias_reorders_lists() -> None:
    ivf, xq = _index("flat", faiss.METRIC_L2)
    bias = np.zeros(ivf.nlist, dtype=np.float32)
    bias[:8] = 1e6  # force lists 0..7 first
    _, I, probes = _stop(ivf, xq, 10, Patience(1, chunk=8, max_probes=8), _plain(ivf, bias))
    assert (probes == 8).all()
    assert (FaissIVF(ivf).owners(I) < 8).all()
    with pytest.raises(ValueError, match="at least 1"):
        Patience(0)


def test_stop_k_watches_the_answer_not_the_pool() -> None:
    ivf, xq = _index("pqfs", faiss.METRIC_INNER_PRODUCT)
    _, _, p_pool = _stop(ivf, xq, 200, Patience(2, chunk=4, max_probes=64))
    _, _, p_ans = _stop(ivf, xq, 200, Patience(2, chunk=4, max_probes=64, stop_k=10))
    assert p_ans.mean() < p_pool.mean()  # a 200-deep pool keeps changing long after the top 10 settles
    with pytest.raises(ValueError, match="stop_k"):
        _stop(ivf, xq, 10, Patience(2, chunk=4, max_probes=8, stop_k=11))


@pytest.mark.parametrize(("kind", "metric"), CASES)
def test_biased_patience_equals_biased_search(kind: str, metric: int) -> None:
    ivf, xq = _index(kind, metric)
    bias = np.random.default_rng(1).normal(0, 5.0, ivf.nlist).astype(np.float32)
    D, _, _ = _stop(ivf, xq, 10, Patience(10_000, chunk=8, max_probes=24), _plain(ivf, bias))
    backend = FaissIVF(ivf)
    lists, coarse = backend.partition.route(xq, 24, bias)
    D0, _ = backend.search_lists(xq, lists, coarse, 10)
    assert np.allclose(np.sort(D, axis=1), np.sort(D0, axis=1), rtol=1e-5, atol=1e-4)


def test_tuning_stopping_is_the_default_and_nprobe_caps_it() -> None:
    ivf, xq = _index("flat", faiss.METRIC_L2)
    stop = Patience(2, chunk=4, max_probes=40)
    t = _plain(ivf).with_stopping(stop)
    _, I, probes = ivf_tune.search(ivf, t, xq, 10, return_probes=True)
    _, I1, probes1 = _stop(ivf, xq, 10, stop)
    np.testing.assert_array_equal(I, I1)
    np.testing.assert_array_equal(probes, probes1)
    _, _, capped = ivf_tune.search(ivf, t, xq, 10, nprobe=8, return_probes=True)
    assert int(np.max(capped)) <= 8
    _, I2 = ivf_tune.search(ivf, t, xq, 10)  # two outputs unless probes are asked for
    np.testing.assert_array_equal(I2, I)


def test_fixed_nprobe_returns_probes_too() -> None:
    ivf, xq = _index("flat", faiss.METRIC_L2)
    t = Tuning.centroids(FaissIVF(ivf).partition, 7)
    _, _, probes = ivf_tune.search(ivf, t, xq, 10, return_probes=True)
    assert (probes == 7).all()


def test_deprecated_search_patience_still_works_and_checks_the_tuning() -> None:
    ivf, xq = _index("flat", faiss.METRIC_L2)
    bias = np.random.default_rng(1).normal(0, 5.0, ivf.nlist).astype(np.float32)
    t = _plain(ivf, bias)
    with pytest.warns(DeprecationWarning, match="search_patience"):
        _, I, probes = search_patience(ivf, xq, 10, patience=2, max_probes=24, chunk=4, bias=bias)
    _, I1, probes1 = _stop(ivf, xq, 10, Patience(2, chunk=4, max_probes=24), t)
    np.testing.assert_array_equal(I, I1)
    np.testing.assert_array_equal(probes, probes1)
    with pytest.warns(DeprecationWarning, match="search_patience"):
        _, I2, _ = search_patience(ivf, xq, 10, patience=2, max_probes=24, chunk=4, tuning=t)
    np.testing.assert_array_equal(I2, I)
    other, _ = _index("flat", faiss.METRIC_INNER_PRODUCT)
    with pytest.warns(DeprecationWarning, match="search_patience"):  # noqa: SIM117 (the warning comes first)
        with pytest.raises(ValueError, match="different index"):
            search_patience(other, xq, 10, patience=2, max_probes=24, tuning=t)
    with pytest.raises(ValueError, match="different index"):
        ivf_tune.search(other, t, xq, 10, stop=Patience(2))  # the new path checks too
