"""Datasets, constants and helpers shared by the benchmark scripts."""

from __future__ import annotations

import itertools
from typing import Any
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


# ------------------------------------------------------------------------------------- provenance
def _read(path: str) -> str:
    try:
        return Path(path).read_text().strip()
    except OSError:
        return ""


def _git(repo: Path, *args: str) -> str:
    import subprocess

    try:
        return subprocess.run(
            ["git", "-C", str(repo), *args], capture_output=True, text=True, timeout=10, check=False
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def code_hash(files: list[str] | tuple[str, ...]) -> str:
    """sha256 over the given source files (paths relative to the ivf-tune repo), first 12 hex digits."""
    import hashlib

    h = hashlib.sha256()
    for f in sorted(files):
        h.update(f.encode())
        h.update((HERE.parent / f).read_bytes())
    return h.hexdigest()[:12]


def busy_jiffies() -> int:
    """All CPUs' busy time from /proc/stat (user+nice+system+irq+softirq+steal), in clock ticks."""
    f = _read("/proc/stat").splitlines()[0].split()[1:]
    v = [int(x) for x in f]
    return v[0] + v[1] + v[2] + v[5] + v[6] + v[7]


def own_jiffies() -> int:
    """This process's utime + stime (all threads) plus waited-for children, in clock ticks."""
    f = _read("/proc/self/stat").rsplit(")", 1)[1].split()
    return int(f[11]) + int(f[12]) + int(f[13]) + int(f[14])


class ForeignCPU:
    """CPU seconds spent by every other process between start() and stop()."""

    def __init__(self) -> None:
        import os

        self.TICK = float(os.sysconf("SC_CLK_TCK"))
        self.ncpu = os.cpu_count() or 1

    def start(self) -> None:
        import time

        self.b0, self.o0, self.w0 = busy_jiffies(), own_jiffies(), time.perf_counter()

    def stop(self) -> dict[str, float]:
        import time

        b, o, w = busy_jiffies(), own_jiffies(), time.perf_counter()
        foreign = max(0.0, ((b - self.b0) - (o - self.o0)) / self.TICK)
        wall = w - self.w0
        return {
            "foreign_cpu_s": foreign,
            "wall_s": wall,
            "foreign_share": foreign / max(wall * self.ncpu, 1e-9),
        }


def idle_guard(
    max_wait_s: float = 1200.0,
    load_limit: float = 0.5,
    foreign_limit: float = 0.03,
    fallback_after_s: float = 300.0,
    fallback_foreign: float = 0.02,
    fallback_load: float = 1.0,
) -> dict[str, Any]:
    """Wait for an idle machine before timing; SystemExit(3) after max_wait_s.

    Primary test: 1-minute load < load_limit and other processes under foreign_limit of all CPUs over
    15 s. The 1-minute load also counts this process's own just-finished work and short desktop bursts,
    so after fallback_after_s the guard accepts load < fallback_load when other processes used under
    fallback_foreign of all CPUs over 30 s (foreign CPU is what competes with the timed run)."""
    import os
    import time

    t0 = time.perf_counter()
    while True:
        load = os.getloadavg()
        waited = time.perf_counter() - t0
        fallback = waited > fallback_after_s
        if load[0] < load_limit or (fallback and load[0] < fallback_load):
            fc = ForeignCPU()
            fc.start()
            time.sleep(30 if fallback and load[0] >= load_limit else 15)
            f = fc.stop()
            now = os.getloadavg()[0]
            if f["foreign_share"] < foreign_limit and now < load_limit:
                return {"mode": "load+foreign", "waited_s": time.perf_counter() - t0, "loadavg": list(os.getloadavg()), **f}
            if fallback and f["foreign_share"] < fallback_foreign and now < fallback_load:
                return {"mode": "foreign-cpu fallback", "waited_s": time.perf_counter() - t0, "loadavg": list(os.getloadavg()), **f}
        if waited > max_wait_s:
            print(f"machine busy after {max_wait_s:.0f}s (load {load}); timing refused", flush=True)
            raise SystemExit(3)
        time.sleep(10)


def peak_vram_mb() -> float | None:
    """None: no benchmark stage here has a GPU path (faiss-cpu only)."""
    return None


def provenance(t0: float, extra: dict[str, Any] | None = None, load_before: Any = None) -> dict[str, Any]:
    """The block every new result file carries: code, versions, machine state, cost."""
    import os
    import platform
    import resource
    import sys as _sys
    import time

    import numpy as _np

    vers: dict[str, str | None] = {"python": platform.python_version(), "numpy": _np.__version__}
    for mod in ("faiss", "ivf_tune", "sklearn"):
        m = _sys.modules.get(mod)
        vers[mod] = getattr(m, "__version__", None) if m else None
    gov = sorted(
        {_read(str(p / "scaling_governor")) for p in Path("/sys/devices/system/cpu/cpufreq").glob("policy*")}
    )
    cpuinfo = _read("/proc/cpuinfo").splitlines()
    repo = HERE.parent
    try:
        aff = sorted(os.sched_getaffinity(0))
    except AttributeError:
        aff = []
    self_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    child_rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2**20
    out = {
        "git_commit": _git(repo, "rev-parse", "HEAD"),
        "git_dirty": bool(_git(repo, "status", "--porcelain", "--", "src", "benchmarks/*.py")),
        "argv": _sys.argv,
        "versions": vers,
        "cpu": next((x.split(":", 1)[1].strip() for x in cpuinfo if "model name" in x), ""),
        "logical_cpus": os.cpu_count(),
        "kernel": platform.release(),
        "governor_all_policies": gov,
        "boost": _read("/sys/devices/system/cpu/cpufreq/boost"),
        "smt": _read("/sys/devices/system/cpu/smt/active"),
        "affinity": aff if len(aff) != os.cpu_count() else "all",
        "omp_threads": os.environ.get("OMP_NUM_THREADS"),
        "loadavg_before": list(load_before) if load_before is not None else None,
        "loadavg_after": list(os.getloadavg()),
        "wall_seconds": time.perf_counter() - t0,
        "peak_rss_gb_self": self_rss,
        "peak_rss_gb_children": child_rss,
        "peak_vram_mb": peak_vram_mb(),
        "date": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    out.update(extra or {})
    return out
