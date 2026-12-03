"""The Faiss backend against Faiss's own search, and fit end to end."""

from __future__ import annotations

import contextlib
import io
from pathlib import Path

import faiss
import numpy as np
import pytest
from conftest import Case, build, ivf_flat, ivf_params, quiet, skewed

import ivf_tune
from ivf_tune import Arm, Routing, Tuning
from ivf_tune._eval import coverage_curve, per_query_recall
from ivf_tune.backends.faiss_ivf import FaissIVF
from ivf_tune.cli import main


def test_zero_bias_matches_faiss_search(case: Case) -> None:
    part = FaissIVF(case.index).partition
    D, I = ivf_tune.search(case.index, Tuning.centroids(part, 7), case.queries[:500], 10)
    D0, I0 = case.index.search(case.queries[:500], 10, params=ivf_params(7))
    assert (I == I0).mean() == 1.0
    np.testing.assert_allclose(D, D0, rtol=1e-4, atol=1e-4)


def test_zero_bias_search_uses_native_path(l2: Case) -> None:
    t = Tuning.centroids(FaissIVF(l2.index).partition, 5)
    D, I = ivf_tune.search(l2.index, t, l2.queries[:300], 10)
    D0, I0 = l2.index.search(l2.queries[:300], 10, params=ivf_params(5))
    np.testing.assert_array_equal(I, I0)
    np.testing.assert_array_equal(D, D0)


def test_search_leaves_index_untouched(l2: Case) -> None:
    l2.index.nprobe, l2.index.parallel_mode = 3, 0
    ivf_tune.search(l2.index, Tuning.centroids(FaissIVF(l2.index).partition, 9), l2.queries[:50], 10)
    assert (l2.index.nprobe, l2.index.parallel_mode) == (3, 0)


def test_exact_neighbors_match_brute_force(case: Case) -> None:
    a = ivf_tune.exact_neighbors(case.index, case.queries[:300], 10)
    b = ivf_tune.exact_neighbors(case.index, case.queries[:300], 10, base=case.base)
    assert (a == b).mean() > 0.999


def test_coverage_equals_real_recall_for_flat(l2: Case) -> None:
    q = l2.queries[:800]
    backend = FaissIVF(l2.index)
    truth = backend.exact_neighbors(q, 10)
    curve = coverage_curve(backend.partition, q, backend.owners(truth))
    _, I = l2.index.search(q, 10, params=ivf_params(5))
    assert curve.recall[4] == pytest.approx(per_query_recall(I, truth).mean(), abs=1e-3)
    assert np.all(np.diff(curve.work) >= 0)


def test_nonzero_bias_search_is_exact_over_routed_lists(l2: Case) -> None:
    backend = FaissIVF(l2.index)
    part = backend.partition
    bias = np.random.default_rng(3).normal(scale=5.0, size=part.nlist).astype(np.float32)
    t = Tuning(bias, 6, "l2", part.fingerprint)
    q = l2.queries[:200]
    _, I = ivf_tune.search(l2.index, t, q, 10)
    lists = np.argsort(-part.scores(q, bias), axis=1, kind="stable")[:, :6]
    _, I0 = l2.index.search(q, 10)
    assert (I == I0).mean() < 1.0  # the bias really changed routing
    ids, owners = backend._sorted_ids
    for qi in range(len(q)):
        cand = ids[np.isin(owners, lists[qi])]
        want = cand[np.argsort(((l2.base[cand] - q[qi]) ** 2).sum(axis=1), kind="stable")[:10]]
        assert set(I[qi].tolist()) == set(want.tolist())


def test_route_matches_quantizer(case: Case) -> None:
    part = FaissIVF(case.index).partition
    lists, coarse = ivf_tune.route(case.index, Tuning.centroids(part, 5), case.queries[:300])
    D0, I0 = case.index.quantizer.search(case.queries[:300], 5)
    assert (lists == I0).mean() > 0.99
    np.testing.assert_allclose(coarse, D0, rtol=1e-3, atol=1e-3)


def test_fit_reaches_target_and_does_not_lose(case: Case) -> None:
    t = ivf_tune.fit(case.index, case.queries, target=0.9, steps=150, log=quiet)
    r = t.report
    assert r is not None
    assert r.measure == "search"
    assert r.tuned.check_recall >= 0.88
    if r.routing is Routing.BIASES:
        assert t.uses_bias
        assert min(a.select_work_interp for a in r.arms) < 0.99 * r.centroids_select_work_interp
    else:
        assert not t.uses_bias


def test_fit_with_bias_cuts_real_work() -> None:
    c = skewed()
    t = ivf_tune.fit(c.index, c.queries, target=0.9, steps=200, log=quiet)
    r = t.report
    assert r is not None
    if r.routing is Routing.BIASES:
        assert t.uses_bias
        assert r.tuned.select_work < r.centroids.select_work
    else:
        assert r.tuned == r.centroids


def test_fallback_when_bias_cannot_help(cases: dict[str, Case]) -> None:
    c = cases["ip"]
    t = ivf_tune.fit(c.index, c.queries, target=0.9, arms=[Arm(0.2, 0.0, 1e9)], steps=20, log=quiet)
    assert t.report is not None
    assert t.report.routing is Routing.CENTROIDS
    assert not t.uses_bias
    assert t.nprobe == t.report.centroids.nprobe


def test_save_load_and_index_mismatch(l2: Case, tmp_path: Path) -> None:
    t = ivf_tune.fit(l2.index, l2.queries[:3000], target=0.9, arms=[Arm(0.2, 1.0)], steps=50, log=quiet)
    u = Tuning.load(t.save(tmp_path / "t"))
    np.testing.assert_array_equal(t.bias, u.bias)
    assert (u.nprobe, u.metric, u.fingerprint, u.report) == (t.nprobe, t.metric, t.fingerprint, t.report)
    other = build("l2", seed=1)
    with pytest.raises(ValueError, match="different index"):
        ivf_tune.search(other.index, u, l2.queries[:10], 10)


def test_nprobe_above_nlist_is_clamped(l2: Case) -> None:
    t = Tuning.centroids(FaissIVF(l2.index).partition, 1)
    _, I = ivf_tune.search(l2.index, t, l2.queries[:200], 10, nprobe=l2.index.nlist + 9)
    truth = ivf_tune.exact_neighbors(l2.index, l2.queries[:200], 10)
    assert (np.sort(I, 1) == np.sort(truth, 1)).mean() == 1.0


@pytest.mark.parametrize("target", [0.0, 1.5, -0.1])
def test_invalid_target_raises(l2: Case, target: float) -> None:
    with pytest.raises(ValueError, match="target"):
        ivf_tune.fit(l2.index, l2.queries[:3000], target=target, log=quiet)


def test_unreachable_target_raises(l2: Case) -> None:
    d = l2.base.shape[1]
    pq = faiss.IndexIVFPQ(faiss.IndexFlatL2(d), d, 32, 2, 4)
    pq.train(l2.base)
    pq.add(l2.base)
    q = l2.queries[:3000]
    truth = ivf_tune.exact_neighbors(l2.index, q, 10)
    with pytest.raises(ValueError, match="out of reach"):
        ivf_tune.fit(pq, q, truth, target=0.99, arms=[Arm(0.2, 1.0)], steps=20, log=quiet)


def test_compressed_index_needs_truth(l2: Case) -> None:
    d = l2.base.shape[1]
    pq = faiss.IndexIVFPQ(faiss.IndexFlatL2(d), d, 32, 4, 8)
    pq.train(l2.base)
    pq.add(l2.base)
    with pytest.raises(ValueError, match="compressed"):
        ivf_tune.exact_neighbors(pq, l2.queries[:10], 10)


def test_custom_ids_need_base_ids(l2: Case) -> None:
    d, q = l2.base.shape[1], l2.queries[:50]
    perm = np.random.default_rng(5).permutation(len(l2.base)).astype(np.int64) * 3 + 7
    custom = faiss.IndexIVFFlat(faiss.IndexFlatL2(d), d, 32)
    custom.train(l2.base)
    custom.add_with_ids(l2.base, perm)
    with pytest.raises(ValueError, match="custom ids"):
        ivf_tune.exact_neighbors(custom, q, 10, base=l2.base)
    shuffled = faiss.IndexIVFFlat(faiss.IndexFlatL2(d), d, 32)
    shuffled.train(l2.base)
    shuffled.add_with_ids(l2.base, np.random.default_rng(6).permutation(len(l2.base)).astype(np.int64))
    with pytest.raises(ValueError, match="share only"):  # same id set as 0..n-1, wrong order
        ivf_tune.exact_neighbors(shuffled, q, 10, base=l2.base)
    got = ivf_tune.exact_neighbors(custom, q, 10, base=l2.base, base_ids=perm)
    _, want = custom.search(q, 10, params=ivf_params(32))
    assert (np.sort(got, 1) == np.sort(want, 1)).mean() > 0.999


def test_backend_cache_follows_retrain_and_add() -> None:
    c = build("l2", n=8000, nlist=32, seed=4)
    index, q = c.index, c.queries
    old = Tuning.centroids(FaissIVF(index).partition, 4)
    ivf_tune.search(index, old, q[:10], 10)  # warm the cache
    index.reset()
    index.is_trained = False
    index.quantizer.reset()
    index.cp.seed = 99
    index.train(c.base[::-1].copy())
    index.add(c.base)
    with pytest.raises(ValueError, match="different index"):  # stale tuning is refused
        ivf_tune.search(index, old, q[:10], 10)
    new = Tuning.centroids(FaissIVF(index).partition, 4)
    _, I = ivf_tune.search(index, new, q[:300], 10)
    _, I0 = index.search(q[:300], 10, params=ivf_params(4))
    assert (I == I0).mean() == 1.0
    index.add(c.base[:1000])  # grown in place: sizes must refresh
    assert ivf_tune.as_backend(index).partition.ntotal == index.ntotal


def test_l2_far_from_origin_matches_exact_routing() -> None:
    c = build("l2", n=8000, nlist=32, seed=6)
    far = ivf_flat(c.base + 1000.0, 32, "l2")
    q = c.queries[:500] + 1000.0
    lists, _ = ivf_tune.route(far, Tuning.centroids(FaissIVF(far).partition, 4), q)
    cents = far.quantizer.reconstruct_n(0, 32).astype(np.float64)
    ref = ((q.astype(np.float64)[:, None, :] - cents[None]) ** 2).sum(-1).argsort(axis=1)[:, :4]
    assert (np.sort(lists, 1) == np.sort(ref, 1)).mean() > 0.99


def test_bad_inputs_raise(l2: Case) -> None:
    q = l2.queries
    t = Tuning.centroids(FaissIVF(l2.index).partition, 4)
    for bad in (q[:10, :-1], q[0], np.full((10, q.shape[1]), np.nan, np.float32)):
        with pytest.raises(ValueError, match="queries"):
            ivf_tune.search(l2.index, t, bad, 10)
    with pytest.raises(ValueError, match="nprobe"):
        ivf_tune.search(l2.index, t, q[:10], 10, nprobe=0)
    with pytest.raises(ValueError, match="queries"):
        ivf_tune.fit(l2.index, q[:3000, :-1], target=0.9, log=quiet)
    with pytest.raises(ValueError, match="arms"):
        ivf_tune.fit(l2.index, q[:3000], target=0.9, arms=[], log=quiet)
    with pytest.raises(ValueError, match="IndexIVF"):
        ivf_tune.fit(faiss.IndexFlatL2(8), np.zeros((2000, 8), np.float32), log=quiet)


def test_cli_fit_and_show(l2: Case, tmp_path: Path) -> None:
    faiss.write_index(l2.index, str(tmp_path / "i.faiss"))
    np.save(tmp_path / "q.npy", l2.queries[:3000])
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = main(
            [
                "fit",
                str(tmp_path / "i.faiss"),
                str(tmp_path / "q.npy"),
                "-o",
                str(tmp_path / "t"),
                "--target",
                "0.9",
                "--max-fit",
                "1500",
            ]
        )
    assert code == 0
    assert out.getvalue().splitlines()[-1] == f"wrote {tmp_path / 't.npz'}"
    with contextlib.redirect_stdout(io.StringIO()) as shown:
        assert main(["show", str(tmp_path / "t.npz")]) == 0
    assert '"nprobe"' in shown.getvalue()
    with contextlib.redirect_stderr(io.StringIO()) as err:
        assert main(["fit", str(tmp_path / "missing.faiss"), str(tmp_path / "q.npy"), "-o", "x"]) == 1
    assert "ivf-tune:" in err.getvalue()
