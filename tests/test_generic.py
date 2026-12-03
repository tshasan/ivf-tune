"""Library-independent pieces: ArrayBackend, Partition, kernels and the numpy fallback."""

from __future__ import annotations

import numpy as np
import pytest
from conftest import Case, quiet

import ivf_tune
from ivf_tune import _kernels
from ivf_tune.backends.faiss_ivf import FaissIVF


def arrays_of(case: Case) -> ivf_tune.ArrayBackend:
    """The same partition as a Faiss index, given only as arrays."""
    backend = FaissIVF(case.index)
    ids, owners = backend._sorted_ids
    order = np.argsort(ids)
    return ivf_tune.ArrayBackend(backend.partition.centroids, owners[order], case.metric, base=case.base)


def test_array_backend_matches_faiss_partition(case: Case) -> None:
    a, f = arrays_of(case), FaissIVF(case.index)
    assert a.partition.fingerprint == f.partition.fingerprint
    np.testing.assert_array_equal(a.partition.sizes, f.partition.sizes)
    truth = f.exact_neighbors(case.queries[:200], 10)
    np.testing.assert_array_equal(a.owners(truth), f.owners(truth))
    assert (a.exact_neighbors(case.queries[:200], 10) == truth).mean() > 0.999


def test_fit_by_coverage_agrees_with_fit_by_search(case: Case) -> None:
    """For flat lists coverage is recall, so the array backend picks the same probe counts."""
    arms = [ivf_tune.Arm(0.2, 1.0)]
    by_search = ivf_tune.fit(case.index, case.queries, target=0.9, arms=arms, steps=100, log=quiet)
    by_cover = ivf_tune.fit(arrays_of(case), case.queries, target=0.9, arms=arms, steps=100, log=quiet)
    assert by_cover.report is not None
    assert by_search.report is not None
    assert by_cover.report.measure == "coverage"
    np.testing.assert_allclose(by_cover.bias, by_search.bias, atol=1e-4)
    assert by_cover.report.centroids.nprobe == by_search.report.centroids.nprobe
    assert by_cover.nprobe == by_search.nprobe
    assert by_cover.report.tuned.check_recall == pytest.approx(by_search.report.tuned.check_recall, abs=2e-3)


def test_array_tuning_routes_and_applies_to_faiss(l2: Case) -> None:
    t = ivf_tune.fit(arrays_of(l2), l2.queries, target=0.9, steps=100, log=quiet)
    lists, _ = ivf_tune.route(arrays_of(l2), t, l2.queries[:100])
    lists2, _ = ivf_tune.route(l2.index, t, l2.queries[:100])  # same fingerprint: usable on Faiss
    np.testing.assert_array_equal(lists, lists2)
    with pytest.raises(TypeError, match="cannot search"):
        ivf_tune.search(arrays_of(l2), t, l2.queries[:10], 10)


def test_array_backend_without_base_needs_truth(l2: Case) -> None:
    f = FaissIVF(l2.index)
    ids, owners = f._sorted_ids
    a = ivf_tune.ArrayBackend(f.partition.centroids, owners[np.argsort(ids)], "l2")
    with pytest.raises(ValueError, match="truth="):
        ivf_tune.fit(a, l2.queries[:3000], log=quiet)
    truth = f.exact_neighbors(l2.queries[:3000], 10)
    arms = [ivf_tune.Arm(0.2, 1.0)]
    t = ivf_tune.fit(a, l2.queries[:3000], truth, target=0.9, arms=arms, steps=20, log=quiet)
    assert t.nprobe >= 1


def test_array_backend_validates() -> None:
    c = np.zeros((4, 3), np.float32)
    with pytest.raises(ValueError, match="assignments"):
        ivf_tune.ArrayBackend(c, [0, 1, 4], "l2")
    with pytest.raises(ValueError, match="duplicates"):
        ivf_tune.ArrayBackend(c, [0, 1, 2], "l2", ids=[5, 5, 6])
    with pytest.raises(ValueError, match="metric"):
        ivf_tune.ArrayBackend(c, [0, 1, 2], "cosine")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="missing"):
        ivf_tune.ArrayBackend(c, [0, 1, 2], "l2").owners(np.array([[7]], np.int64))


@pytest.mark.parametrize("metric", ["ip", "l2"])
def test_numpy_fallback_matches_faiss_kernels(metric: str, monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 17)).astype(np.float32)
    y = rng.normal(size=(500, 17)).astype(np.float32)
    D, I = _kernels.topk(x, y, 12, metric)  # type: ignore[arg-type]
    monkeypatch.setattr(_kernels, "faiss", None)
    monkeypatch.setattr(_kernels, "DENSE_CELLS", 500 * 37)  # force several chunks
    Dn, In = _kernels.topk(x, y, 12, metric)  # type: ignore[arg-type]
    assert (In == I).mean() > 0.999
    np.testing.assert_allclose(D, Dn, rtol=1e-4, atol=1e-3)


def test_partition_route_bias_reorders_without_changing_coarse(l2: Case) -> None:
    part = FaissIVF(l2.index).partition
    q = l2.queries[:50]
    bias = np.zeros(part.nlist, np.float32)
    bias[7] = 1e6  # list 7 always first
    lists, coarse = part.route(q, 3, bias)
    assert (lists[:, 0] == 7).all()
    want = ((q.astype(np.float64) - part.centroids[7]) ** 2).sum(axis=1)
    np.testing.assert_allclose(coarse[:, 0], want, rtol=1e-3, atol=1e-2)


def test_partition_validates() -> None:
    with pytest.raises(ValueError, match="centroids"):
        ivf_tune.Partition(np.zeros((0, 3)), [], "l2")
    with pytest.raises(ValueError, match="sizes"):
        ivf_tune.Partition(np.zeros((2, 3)), [1], "l2")
    part = ivf_tune.Partition(np.zeros((2, 3)), [1, 1], "ip")
    with pytest.raises(ValueError, match="bias"):
        part.check_bias([np.nan, 0])
