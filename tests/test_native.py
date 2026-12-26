"""ivf_tune.apply: the tuned routing baked into a plain Faiss IndexIVFFlat."""

from __future__ import annotations

from pathlib import Path

import faiss
import numpy as np
import pytest
from conftest import Case, build, ivf_flat, ivf_params

import ivf_tune
from ivf_tune import Tuning
from ivf_tune.backends.faiss_ivf import FaissIVF


def _biased(index: object, scale: float = 3.0, nprobe: int = 6, seed: int = 1) -> Tuning:
    part = FaissIVF(index).partition
    bias = np.random.default_rng(seed).normal(scale=scale, size=part.nlist).astype(np.float32)
    return Tuning(bias, nprobe, part.metric, part.fingerprint, ntotal=part.ntotal)


def test_apply_matches_ivf_tune_search(case: Case) -> None:
    t = _biased(case.index)
    q = case.queries[:500]
    D, I = ivf_tune.search(case.index, t, q, 10)
    native = ivf_tune.apply(case.index, t)
    assert type(native) is faiss.IndexIVFFlat
    assert (native.nprobe, native.ntotal) == (t.nprobe, case.index.ntotal)
    D1, I1 = native.search(q, 10)
    np.testing.assert_array_equal(I1, I)
    np.testing.assert_array_equal(D1, D)
    _, I0 = case.index.search(q, 10, params=ivf_params(6))
    assert (I0 != I).any()  # the bias really changed routing; the original index is untouched


def test_apply_survives_write_and_read(case: Case, tmp_path: Path) -> None:
    t = _biased(case.index)
    q = case.queries[:300]
    D, I = ivf_tune.search(case.index, t, q, 10)
    path = str(tmp_path / "tuned.faiss")
    faiss.write_index(ivf_tune.apply(case.index, t), path)
    loaded = faiss.read_index(path)
    assert type(loaded) is faiss.IndexIVFFlat
    D1, I1 = loaded.search(q, 10)
    np.testing.assert_array_equal(I1, I)
    np.testing.assert_allclose(D1, D, rtol=1e-6, atol=1e-6)


def test_apply_zero_bias_equals_plain_search(case: Case) -> None:
    part = FaissIVF(case.index).partition
    native = ivf_tune.apply(case.index, Tuning.centroids(part, 5))
    q = case.queries[:300]
    _, I = native.search(q, 10)
    _, I0 = case.index.search(q, 10, params=ivf_params(5))
    assert (I == I0).mean() > 0.999  # only exact centroid-distance ties may order differently


def test_apply_far_from_origin() -> None:
    c = build("l2", n=8000, nlist=32, seed=6)
    far = ivf_flat(c.base + 1000.0, 32, "l2")
    t = _biased(far, scale=50.0)
    q = c.queries[:300] + 1000.0
    _, I = ivf_tune.search(far, t, q, 10)
    _, I1 = ivf_tune.apply(far, t).search(q, 10)
    assert (I1 == I).mean() > 0.999


def test_apply_keeps_the_original_alive(l2: Case) -> None:
    t = _biased(l2.index)
    copy = faiss.clone_index(l2.index)
    native = ivf_tune.apply(copy, t)
    del copy
    _, I = native.search(l2.queries[:100], 10)
    _, I0 = ivf_tune.search(l2.index, t, l2.queries[:100], 10)
    np.testing.assert_array_equal(I, I0)


@pytest.mark.parametrize("factory", ["IVF32,SQ8", "IVF32,PQ4x8"])
def test_apply_refuses_compressed_codes(l2: Case, factory: str) -> None:
    index = faiss.index_factory(l2.base.shape[1], factory)
    index.train(l2.base)
    index.add(l2.base[:2000])
    with pytest.raises(ValueError, match="IndexIVFFlat"):
        ivf_tune.apply(index, Tuning.centroids(FaissIVF(index).partition, 4))


def test_apply_checks_the_tuning(l2: Case) -> None:
    other = build("l2", seed=1)
    with pytest.raises(ValueError, match="different index"):
        ivf_tune.apply(other.index, _biased(l2.index))
