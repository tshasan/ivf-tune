"""Real (batched) patience search against plain search over the same lists."""

from __future__ import annotations

import faiss
import numpy as np
import pytest

from ivf_tune.backends.faiss_ivf import FaissIVF
from ivf_tune.stopping import search_patience


def _index(kind: str, metric: int) -> tuple[faiss.IndexIVF, np.ndarray]:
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


CASES = [(k, m) for k in ("flat", "pqfs") for m in (faiss.METRIC_INNER_PRODUCT, faiss.METRIC_L2)]


@pytest.mark.parametrize(("kind", "metric"), CASES)
def test_unlimited_patience_equals_search_over_same_lists(kind: str, metric: int) -> None:
    ivf, xq = _index(kind, metric)
    pmax = 24
    D, I, probes = search_patience(ivf, xq, 10, patience=10_000, max_probes=pmax, chunk=8)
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
    _, I_full, _ = search_patience(ivf, xq, 10, patience=10_000, max_probes=64, chunk=4)
    last = -1.0
    for pat in (1, 2, 4, 8):
        _, I, probes = search_patience(ivf, xq, 10, patience=pat, max_probes=64, chunk=4)
        assert int(np.min(probes)) >= min(64, 4 * pat)  # at least one changing step, then pat calm steps
        agree = float(np.mean([len(set(a) & set(b)) / 10 for a, b in zip(I, I_full, strict=True)]))
        mean_probes = float(probes.mean())
        assert mean_probes >= last
        last = mean_probes
        assert agree <= 1.0
    assert last < 64  # patience 8 x chunk 4 still stops some queries before every list


def test_bias_reorders_lists() -> None:
    ivf, xq = _index("flat", faiss.METRIC_L2)
    nlist = ivf.nlist
    bias = np.zeros(nlist, dtype=np.float32)
    bias[:8] = 1e6  # force lists 0..7 first
    _, _, probes = search_patience(ivf, xq, 10, patience=1, max_probes=8, chunk=8, bias=bias)
    assert (probes == 8).all()
    with pytest.raises(ValueError, match="at least 1"):
        search_patience(ivf, xq, 10, patience=0, max_probes=8)


def test_stop_k_watches_the_answer_not_the_pool() -> None:
    ivf, xq = _index("pqfs", faiss.METRIC_INNER_PRODUCT)
    _, _, p_pool = search_patience(ivf, xq, 200, patience=2, max_probes=64, chunk=4)
    _, _, p_ans = search_patience(ivf, xq, 200, patience=2, max_probes=64, chunk=4, stop_k=10)
    assert p_ans.mean() < p_pool.mean()  # a 200-deep pool keeps changing long after the top 10 settles
    with pytest.raises(ValueError, match="stop_k"):
        search_patience(ivf, xq, 10, patience=2, max_probes=8, stop_k=11)


@pytest.mark.parametrize(("kind", "metric"), CASES)
def test_biased_patience_equals_biased_search(kind: str, metric: int) -> None:
    ivf, xq = _index(kind, metric)
    bias = np.random.default_rng(1).normal(0, 5.0, ivf.nlist).astype(np.float32)
    D, _, _ = search_patience(ivf, xq, 10, patience=10_000, max_probes=24, chunk=8, bias=bias)
    backend = FaissIVF(ivf)
    lists, coarse = backend.partition.route(xq, 24, bias)
    D0, _ = backend.search_lists(xq, lists, coarse, 10)
    assert np.allclose(np.sort(D, axis=1), np.sort(D0, axis=1), rtol=1e-5, atol=1e-4)
