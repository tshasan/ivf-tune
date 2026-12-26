"""0.3 must reproduce 0.2.0's fits and searches bit for bit (up to float32 rounding).

tests/data/regression-0.2.0.npz was written by running this file as a script at the 0.2.0 release
(`python tests/test_regression.py`). The indexes are built from fixed centroids (no k-means), so they
are the same on every platform.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import pytest

import ivf_tune
from ivf_tune import Arm, Tuning

DATA = Path(__file__).parent / "data" / "regression-0.2.0.npz"
ARMS = (Arm(0.2, 1.0), Arm(0.5, 0.5))


def make(metric: str, seed: int = 0) -> tuple[Any, np.ndarray, np.ndarray]:
    """Skewed list sizes, queries spread evenly over clusters; centroids are fixed base rows."""
    rng = np.random.default_rng(seed)
    d, nlist, n = 16, 48, 12_000
    centers = 4 * rng.normal(size=(nlist, d))
    weights = rng.pareto(0.8, nlist) + 0.05
    which = rng.choice(nlist, size=n, p=weights / weights.sum())
    base = (centers[which] + rng.normal(size=(n, d))).astype(np.float32)
    queries = (centers[rng.integers(0, nlist, 6000)] + rng.normal(size=(6000, d))).astype(np.float32)
    if metric == "ip":
        base /= np.linalg.norm(base, axis=1, keepdims=True)
        queries /= np.linalg.norm(queries, axis=1, keepdims=True)
    cents = (centers + 0.1 * rng.normal(size=centers.shape)).astype(np.float32)
    quant: Any
    index: Any
    if metric == "ip":
        cents /= np.linalg.norm(cents, axis=1, keepdims=True)
        quant = faiss.IndexFlatIP(d)
        index = faiss.IndexIVFFlat(quant, d, nlist, faiss.METRIC_INNER_PRODUCT)
    else:
        quant = faiss.IndexFlatL2(d)
        index = faiss.IndexIVFFlat(quant, d, nlist)
    quant.add(cents)
    index.is_trained = True
    index.add(base)
    index.referenced_objects = [quant]
    return index, base, np.ascontiguousarray(queries)


def patience(index: Any, q: np.ndarray, rt: Tuning) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if hasattr(ivf_tune, "Patience"):  # 0.3
        return ivf_tune.search(
            index, rt, q, 10, stop=ivf_tune.Patience(2, chunk=4, max_probes=24), return_probes=True
        )
    from ivf_tune.stopping import search_patience  # 0.2.0, when writing the fixture

    return search_patience(index, q, 10, patience=2, max_probes=24, chunk=4, bias=rt.bias)


def run(metric: str) -> dict[str, Any]:
    index, _, q = make(metric)
    t = ivf_tune.fit(index, q, target=0.9, arms=ARMS, steps=100, holdout=3000)
    rng = np.random.default_rng(7)
    part = ivf_tune.as_backend(index).partition
    bias = rng.normal(scale=2.0, size=part.nlist).astype(np.float32)
    rt = Tuning(bias, 6, part.metric, part.fingerprint)
    D, I = ivf_tune.search(index, rt, q[:300], 10)
    lists, coarse = ivf_tune.route(index, rt, q[:300])
    pD, pI, probes = patience(index, q[:300], rt)
    assert t.report is not None
    return {
        "bias": t.bias,
        "nprobe": np.int64(t.nprobe),
        "report": json.dumps(t.report.to_dict(), sort_keys=True),
        "D": D,
        "I": I,
        "lists": lists,
        "coarse": coarse,
        "pD": pD,
        "pI": pI,
        "probes": probes,
    }


def assert_close(a: Any, b: Any, where: str) -> None:
    """`b` equals the 0.2.0 value `a`: floats to 1e-6 relative, everything else exactly. Keys 0.3 added
    to the report are allowed."""
    if isinstance(a, dict):
        assert set(a) <= set(b), where
        for key in a:
            assert_close(a[key], b[key], f"{where}.{key}")
    elif isinstance(a, list):
        assert len(a) == len(b), where
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            assert_close(x, y, f"{where}[{i}]")
    elif isinstance(a, float):
        assert b == pytest.approx(a, rel=1e-6), where
    else:
        assert b == a, where


@pytest.mark.parametrize("metric", ["l2", "ip"])
def test_matches_0_2_0(metric: str) -> None:
    want = np.load(DATA)
    got = run(metric)
    for key, value in got.items():
        ref = want[f"{metric}/{key}"]
        if key == "report":
            assert_close(json.loads(str(ref)), json.loads(str(value)), "report")
        elif np.asarray(value).dtype.kind == "f":
            np.testing.assert_allclose(value, ref, rtol=1e-5, atol=1e-5, err_msg=key)
        else:
            np.testing.assert_array_equal(value, ref, err_msg=key)


def test_reads_0_2_0_tuning_file() -> None:
    """tests/data/tuning-v2.npz: the "ip" fit above, saved by ivf-tune 0.2.0 (file format 2)."""
    t = Tuning.load(DATA.with_name("tuning-v2.npz"))
    index, _, q = make("ip")
    assert t.report is not None
    assert (t.ntotal, t.stopping) == (None, None)
    want = np.load(DATA)
    np.testing.assert_array_equal(t.bias, want["ip/bias"])
    assert t.nprobe == int(want["ip/nprobe"])
    _, I = ivf_tune.search(index, t, q[:50], 10)  # fingerprint still matches
    assert I.shape == (50, 10)


if __name__ == "__main__":
    out = {f"{m}/{k}": v for m in ("l2", "ip") for k, v in run(m).items()}
    np.savez(DATA, **out)
    index, _, q = make("ip")
    ivf_tune.fit(index, q, target=0.9, arms=ARMS, steps=100, holdout=3000).save(
        DATA.with_name("tuning-v2.npz")
    )
    print(f"wrote {DATA}", file=sys.stderr)
