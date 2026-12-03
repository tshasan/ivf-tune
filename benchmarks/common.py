"""Datasets, constants and helpers shared by the benchmark scripts."""

from __future__ import annotations

import itertools
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
DATA, RESULTS = HERE / "data", HERE / "results"
CACHE = DATA / "cache"  # indexes, truth, tunings and per-query sweeps; gitignored with data/

DATASETS = (
    "t2i-1M",
    "deep-1M",
    "turing-1M",
    "spacev-1M",
    "sift-128-euclidean",
    "glove-100-angular",
    "nytimes-256-angular",
)
NLIST, HOLDOUT, K = 1024, 50_000, 10
INDEX_SEEDS = (0, 1, 2)  # k-means seed; the fit's split seed follows it
SPLIT_SEED = 0  # fit/test split for datasets without separate fit queries
NPROBES = tuple(range(1, NLIST + 1))  # sweeps hold every probe count; column p - 1 is p probes
TARGETS = (0.90, 0.95, 0.99)
FIT_TARGET = 0.95

FBIN = {"deep-1M": ("deep", "l2"), "t2i-1M": ("t2i", "ip"), "turing-1M": ("turing", "l2")}
TEST_QUERIES = 10_000


def fbin(path: Path, rows: int) -> np.ndarray:
    """First `rows` vectors of a big-ann .fbin file: int32 n, int32 d, then float32 rows."""
    with path.open("rb") as f:
        d = int(np.fromfile(f, dtype=np.int32, count=2)[1])
        return np.fromfile(f, dtype=np.float32, count=rows * d).reshape(-1, d)


def i8bin(path: Path, rows: int) -> np.ndarray:
    """First `rows` vectors of a big-ann .i8bin file (int8 components), as float32."""
    with path.open("rb") as f:
        d = int(np.fromfile(f, dtype=np.int32, count=2)[1])
        return np.fromfile(f, dtype=np.int8, count=rows * d).reshape(-1, d).astype(np.float32)


def _disjoint(fit_q: np.ndarray, test: np.ndarray) -> np.ndarray:
    """fit_q without any row that also appears in test (some big-ann query files overlap)."""
    seen = {row.tobytes() for row in test}
    keep = np.array([row.tobytes() not in seen for row in fit_q])
    return np.ascontiguousarray(fit_q[keep])


def load(name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """(base, fit queries, test queries, metric), with fit and test queries disjoint.

    big-ann sets: the first 1M base vectors. DEEP, T2I and Turing fit on their own training queries;
    SpaceV splits its one query file. ann-benchmarks sets ship no training queries, so HOLDOUT base
    vectors leave the index and become fit queries."""
    if name in FBIN:
        stem, metric = FBIN[name]
        base = fbin(DATA / f"{stem}-base.fbin", 1_000_000)
        test = fbin(DATA / f"{stem}-query.fbin", TEST_QUERIES)
        fit_q = _disjoint(fbin(DATA / f"{stem}-learn.fbin", HOLDOUT), test)
        return base, fit_q, test, metric
    if name == "spacev-1M":  # one public query file (29,316 Bing queries): disjoint random fit / test split
        base = i8bin(DATA / "spacev-base.i8bin", 1_000_000)
        queries = i8bin(DATA / "spacev-query.i8bin", 29_316)
        order = np.random.default_rng(SPLIT_SEED).permutation(len(queries))
        test = np.ascontiguousarray(queries[order[:TEST_QUERIES]])
        return base, _disjoint(queries[order[TEST_QUERIES:]], test), test, "l2"
    with h5py.File(DATA / f"{name}.hdf5", "r") as f:
        train = np.ascontiguousarray(f["train"][:], dtype=np.float32)
        test = np.ascontiguousarray(f["test"][:], dtype=np.float32)
        distance = f.attrs["distance"]
    metric = "l2"
    if distance == "angular":  # cosine = inner product on unit vectors
        for a in (train, test):
            a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
        metric = "ip"
    held = np.zeros(len(train), dtype=bool)
    held[np.random.default_rng(SPLIT_SEED).choice(len(train), HOLDOUT, replace=False)] = True
    return np.ascontiguousarray(train[~held]), np.ascontiguousarray(train[held]), test, metric


def tag(name: str, seed: int, nlist: int = NLIST) -> str:
    return f"{name}.seed{seed}" if nlist == NLIST else f"{name}.nlist{nlist}.seed{seed}"


def shift_queries() -> np.ndarray:
    """10,000 T2I image vectors from just past the first 1M base rows: image queries for the shift test."""
    return np.fromfile(DATA / "t2i-image-shift.raw", dtype=np.float32).reshape(-1, 200)


def interp_at(recall: np.ndarray, value: np.ndarray, target: float) -> float | None:
    """`value` linearly interpolated to exactly `target` mean recall along a probe sweep.

    recall and value are 1-D over NPROBES. None if the sweep never reaches the target."""
    for i, j in itertools.pairwise(range(len(recall))):
        if recall[i] < target <= recall[j]:
            f = (target - recall[i]) / (recall[j] - recall[i])
            return float(value[i] + f * (value[j] - value[i]))
    if len(recall) and recall[0] >= target:
        return float(value[0])
    return None


def bracket(recall: np.ndarray, target: float) -> tuple[int, int] | None:
    """Indices (into NPROBES) of the two probe counts whose recall straddles `target`."""
    for i in range(1, len(recall)):
        if recall[i - 1] < target <= recall[i]:
            return i - 1, i
    return (0, 0) if len(recall) and recall[0] >= target else None


def interp_rows(recall: np.ndarray, value: np.ndarray, target: float) -> np.ndarray:
    """Row-wise interp_at for (B, P) arrays of nondecreasing recall; NaN where a row never reaches target."""
    reach = recall >= target
    j = reach.argmax(axis=1)
    rows = np.arange(len(recall))
    i = np.maximum(j - 1, 0)
    r0, r1 = recall[rows, i], recall[rows, j]
    v0, v1 = value[rows, i], value[rows, j]
    f = np.where(j == 0, 0.0, (target - r0) / np.where(r1 > r0, r1 - r0, 1.0))
    out = np.where(j == 0, v1, v0 + f * (v1 - v0)).astype(np.float64)
    out[~reach.any(axis=1)] = np.nan
    return out
