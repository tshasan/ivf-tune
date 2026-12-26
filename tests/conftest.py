"""Small synthetic IVF indexes shared by the tests.

Without faiss installed only the numpy-only tests run (test_core.py): the CI "no-faiss" job.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest

from ivf_tune._types import F32, Metric

faiss: Any
try:
    import faiss
except ImportError:
    faiss = None
    collect_ignore = [
        "test_faiss.py",
        "test_generic.py",
        "test_native.py",
        "test_regression.py",
        "test_stopping.py",
    ]


@dataclass(frozen=True)
class Case:
    index: Any
    base: F32
    queries: F32
    metric: Metric


def clustered(n: int, d: int, clusters: int, rng: np.random.Generator, spread: float = 0.35) -> F32:
    """Clusters of very different sizes, so list sizes vary and the size-aware loss has work to do."""
    weights = rng.pareto(1.2, clusters) + 0.2
    centers = rng.normal(size=(clusters, d))
    which = rng.choice(clusters, size=n, p=weights / weights.sum())
    return (centers[which] + spread * rng.normal(size=(n, d))).astype(np.float32)


def ivf_flat(base: F32, nlist: int, metric: Metric, seed: int = 0) -> Any:
    d = base.shape[1]
    if metric == "ip":
        index = faiss.IndexIVFFlat(faiss.IndexFlatIP(d), d, nlist, faiss.METRIC_INNER_PRODUCT)
    else:
        index = faiss.IndexIVFFlat(faiss.IndexFlatL2(d), d, nlist)
    index.cp.seed = seed
    index.train(base)
    index.add(base)
    return index


def build(metric: Metric, n: int = 20_000, d: int = 24, nlist: int = 64, seed: int = 0) -> Case:
    rng = np.random.default_rng(seed)
    base = clustered(n, d, 40, rng)
    queries = clustered(6000, d, 40, np.random.default_rng(seed))  # same cluster centers
    queries += 0.15 * rng.normal(size=queries.shape).astype(np.float32)
    if metric == "ip":
        base /= np.linalg.norm(base, axis=1, keepdims=True)
        queries /= np.linalg.norm(queries, axis=1, keepdims=True)
    return Case(ivf_flat(base, nlist, metric, seed), base, np.ascontiguousarray(queries), metric)


def skewed(seed: int = 0, n: int = 20_000, d: int = 16, nlist: int = 48) -> Case:
    """List sizes vary a lot and queries land evenly over clusters, so biases do help."""
    rng = np.random.default_rng(seed)
    centers = 4 * rng.normal(size=(nlist, d))
    weights = rng.pareto(0.8, nlist) + 0.05
    which = rng.choice(nlist, size=n, p=weights / weights.sum())
    base = (centers[which] + rng.normal(size=(n, d))).astype(np.float32)
    queries = (centers[rng.integers(0, nlist, 8000)] + rng.normal(size=(8000, d))).astype(np.float32)
    return Case(ivf_flat(base, nlist, "l2", seed), base, queries, "l2")


@pytest.fixture(scope="session", autouse=True)
def _threads() -> None:
    if faiss is not None:
        faiss.omp_set_num_threads(2)


@pytest.fixture(scope="session")
def cases() -> dict[Metric, Case]:
    return {"l2": build("l2"), "ip": build("ip")}


@pytest.fixture(scope="session", params=["l2", "ip"])
def case(request: pytest.FixtureRequest, cases: dict[Metric, Case]) -> Case:
    return cases[request.param]


@pytest.fixture(scope="session")
def l2(cases: dict[Metric, Case]) -> Case:
    return cases["l2"]


def ivf_params(nprobe: int) -> Any:
    params = faiss.SearchParametersIVF()
    params.nprobe = nprobe
    return params
