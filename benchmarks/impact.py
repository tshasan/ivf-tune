"""Realistic IVF-PQ cost benchmark: T2I-10M, IVF16384 + 4-bit fast-scan PQ + exact float rerank.

Stages (each cached under data/cache/t2i-10M/, skipped if present; run heavy ones under
`flock /tmp/heavy-compute.lock`):

  truth   exact top-10 for the test and fit queries over all 10M vectors (+ float64 spot check)
  build   IVF16384,PQ100x4fs (inner product), coarse k-means and PQ trained on a 1M random sample
  fit     ivf_tune biases on the fit queries (list coverage; the PQ index cannot reach 0.95 unreranked)
  sweep   real searches for every arm on the test queries: recall@10 after rerank, probes, work
  time    12-thread throughput at the settings that bracket each recall target (idle machine only);
          one file per session (--session), repeats with foreign-CPU accounting
  latency batch-1 per-query latency of every timed call, 1,000 fixed test queries (idle machine only)
  report  QPS and cost at exactly equal recall over all sessions -> results/impact-t2i-10M-{config}.{json,md}

Every arm uses the same pipeline after its list scan: k' = k_factor * 10 PQ candidates, reranked
exactly with Faiss's IndexFlat.compute_distance_subset (the call IndexRefineFlat makes). k_factor is
chosen once, for the plain Faiss arm, on held-out fit queries, and then shared by every arm.

Arms
  faiss      index.search(nprobe)                              plain Faiss
  zero_bias  ivf_tune code path with zero biases               code-path overhead check (= faiss lists)
  bias       ivf_tune routing with the fitted biases
  patience   real batched patience search (ivf_tune.stopping), centroid order
  both       patience search in the bias order
"""

from __future__ import annotations

import argparse
import os
import sys

THREADS = int(os.environ.get("IMPACT_THREADS", "12"))
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = str(THREADS)

import gc  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import resource  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import faiss  # noqa: E402
import numpy as np  # noqa: E402

import ivf_tune  # noqa: E402
from ivf_tune.api import _split  # noqa: E402
from ivf_tune.backends.arrays import ArrayBackend  # noqa: E402
from ivf_tune.partition import Partition  # noqa: E402
from ivf_tune.stopping import search_patience  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    CACHE,
    DATA,
    RESULTS,
    TARGETS,
    TEST_QUERIES,
    ForeignCPU,
    _disjoint,
    fbin,
    idle_guard,
    interp_at,
    provenance,
)

faiss.omp_set_num_threads(THREADS)

NAME, N, D_, K = "t2i-10M", 10_000_000, 200, 10
NLIST, PQ_M, TRAIN_N, SEED = 16384, 100, 1_000_000, 0
FIT_QUERIES = 50_000
# Two standard operating points on the same 16384 centroids (so one ivf_tune fit serves both):
#   sq8  IVF16384,SQ8: 8-bit scalar codes, 2.1 GB, accuracy-first (Milvus IVF_SQ8 style); short rerank
#   pq4  IVF16384,PQ100x4fs: 4-bit fast-scan PQ, 0.6 GB, memory-first; needs a deep float rerank on T2I
CONFIGS = {"sq8": ("ivf16384_sq8.index", (1, 2, 4)), "pq4": ("ivf16384_pq100x4fs.index", (10, 25, 50, 100))}
CONFIG = os.environ.get("IMPACT_CONFIG", "sq8")
K_FACTORS = CONFIGS[CONFIG][1]
CHUNK = 8  # lists per patience step
HOLDOUT, MAX_FIT = 6000, 50_000  # ivf_tune.fit defaults: its check slice is the held-out set here
OUT = CACHE / NAME
INDEX_FILE = OUT / f"ivf{NLIST}_pq{PQ_M}x4fs.index"  # built by stage_build; the fit reads its lists
RUN_INDEX = OUT / CONFIGS[CONFIG][0]  # the index the sweep and timing search
NPROBE_GRID = (4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024)
PAT_GRID = (1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 32, 48, 64, 96)
STAGES = ("truth", "build", "fit", "sweep", "time", "latency", "report")
FOREIGN_LIMIT, MAX_TRIES, RETRY_WAIT = 0.04, 5, 30.0  # share of all CPUs other processes may use during one timed repeat
LATENCY_QUERIES = 1000
T0 = time.perf_counter()


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def peak_rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


def base() -> np.ndarray:
    """10M x 200 float32 base vectors, memory-mapped (the file is the first 10M rows of base.1B)."""
    path = DATA / "t2i-base-10M.fbin"
    assert path.stat().st_size == 8 + N * D_ * 4, f"{path} incomplete: {path.stat().st_size:,} bytes"
    return np.memmap(path, dtype=np.float32, mode="r", offset=8, shape=(N, D_))


def queries() -> tuple[np.ndarray, np.ndarray]:
    test = fbin(DATA / "t2i-query.fbin", TEST_QUERIES)
    fit_q = _disjoint(fbin(DATA / "t2i-learn.fbin", FIT_QUERIES), test)
    # hard check: no fit query equals a test query
    assert not ({r.tobytes() for r in fit_q} & {r.tobytes() for r in test}), "fit/test overlap"
    return fit_q, test


def recall_at_k(found: np.ndarray, truth: np.ndarray) -> np.ndarray:
    return (found[:, :, None] == truth[:, None, :K]).any(axis=2).sum(axis=1) / K


def stage_truth() -> dict[str, Any]:
    out = OUT / "truth.npz"
    if out.exists():
        return {"cached": True}
    t0 = time.perf_counter()
    xb = base()
    fit_q, test = queries()
    res = {}
    for split, q in (("test", test), ("fit", fit_q)):
        Dt, It = faiss.knn(q, xb, K, faiss.METRIC_INNER_PRODUCT)
        res[split], res[f"{split}_scores"] = It.astype(np.int64), Dt
        log(f"truth {split}: {len(q):,} queries in {time.perf_counter() - t0:.0f}s")
    # spot check 100 test queries in float64 over 1M-row chunks
    rng = np.random.default_rng(0)
    rows = np.sort(rng.choice(len(test), 100, replace=False))
    q64 = test[rows].astype(np.float64)
    best = np.full((100, K), -np.inf)
    for s in range(0, N, 1_000_000):
        sc = q64 @ np.asarray(xb[s : s + 1_000_000], dtype=np.float64).T
        best = -np.sort(-np.concatenate([best, -np.sort(-sc, axis=1)[:, :K]], axis=1), axis=1)[:, :K]
    err = float(np.abs(best[:, K - 1] - res["test_scores"][rows, K - 1]).max())
    assert err < 1e-3, f"truth spot check failed: 10th score error {err}"
    np.savez(out, **res)
    info = {"seconds": time.perf_counter() - t0, "spot_check_max_kth_err": err, "peak_rss_gb": peak_rss_gb()}
    (OUT / "truth.json").write_text(json.dumps(info, indent=1))
    return info


def stage_build() -> dict[str, Any]:
    if INDEX_FILE.exists():
        return {"cached": True}
    t0 = time.perf_counter()
    xb = base()
    rng = np.random.default_rng(SEED)
    sample = np.ascontiguousarray(xb[np.sort(rng.choice(N, TRAIN_N, replace=False))])
    quant = faiss.IndexFlatIP(D_)
    ivf = faiss.IndexIVFPQFastScan(quant, D_, NLIST, PQ_M, 4, faiss.METRIC_INNER_PRODUCT)
    ivf.cp.seed = SEED
    ivf.cp.niter = 20
    ivf.verbose = False
    ivf.train(sample)
    log(f"trained in {time.perf_counter() - t0:.0f}s")
    del sample
    for s in range(0, N, 1_000_000):
        ivf.add(np.ascontiguousarray(xb[s : s + 1_000_000]))
    log(f"added {ivf.ntotal:,} in {time.perf_counter() - t0:.0f}s")
    faiss.write_index(ivf, str(INDEX_FILE))
    sizes = np.array([ivf.invlists.list_size(c) for c in range(NLIST)])
    info = {
        "seconds": time.perf_counter() - t0,
        "peak_rss_gb": peak_rss_gb(),
        "index_bytes": INDEX_FILE.stat().st_size,
        "list_size_min_median_max": [int(sizes.min()), int(np.median(sizes)), int(sizes.max())],
    }
    (OUT / "build.json").write_text(json.dumps(info, indent=1))
    return info


def stage_build_sq8() -> dict[str, Any]:
    """IVF16384,SQ8 on the PQ index's trained centroids: identical lists, so the same fit applies."""
    out = OUT / CONFIGS["sq8"][0]
    if out.exists():
        return {"cached": True}
    t0 = time.perf_counter()
    cent = faiss.read_index(str(INDEX_FILE)).quantizer.reconstruct_n(0, NLIST)
    quant = faiss.IndexFlatIP(D_)
    quant.add(cent)
    ivf = faiss.IndexIVFScalarQuantizer(
        quant, D_, NLIST, faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_INNER_PRODUCT
    )
    xb = base()
    rng = np.random.default_rng(SEED)
    ivf.train(np.ascontiguousarray(xb[np.sort(rng.choice(N, TRAIN_N, replace=False))]))  # SQ ranges only
    assert np.array_equal(ivf.quantizer.reconstruct_n(0, NLIST), cent), "SQ8 retrained the centroids"
    for s in range(0, N, 1_000_000):
        ivf.add(np.ascontiguousarray(xb[s : s + 1_000_000]))
    faiss.write_index(ivf, str(out))
    return {"seconds": time.perf_counter() - t0, "index_bytes": out.stat().st_size}


def stage_fit() -> dict[str, Any]:
    out = OUT / "tuning.npz"
    if out.exists():
        return {"cached": True}
    t0 = time.perf_counter()
    ivf = faiss.read_index(str(INDEX_FILE))
    fb = ivf_tune.as_backend(ivf)
    part = fb.partition
    assign = fb.owners(np.arange(N, dtype=np.int64))
    backend = ArrayBackend(part.centroids, assign, metric="ip")
    fit_q, _ = queries()
    truth = np.load(OUT / "truth.npz")["fit"]
    tuning = ivf_tune.fit(backend, fit_q, truth, k=K, target=0.95, seed=SEED, workers=THREADS, log=log)
    tuning.save(out)
    info = {
        "seconds": time.perf_counter() - t0,
        "routing": tuning.report.routing.value,
        "reason": tuning.report.reason,
        "work_change_check": tuning.report.work_change,
        "peak_rss_gb": peak_rss_gb(),
    }
    (OUT / "fit.json").write_text(json.dumps(info, indent=1))
    return info


_ROUTER_MEMO: dict[tuple[int, bytes], Any] = {}


class _MemoRouterPartition(Partition):
    __slots__ = ()

    def router(self, bias: Any = None) -> Any:
        if bias is None or not np.any(bias):
            return super().router(None)
        key = (id(self), np.ascontiguousarray(bias, dtype=np.float32).tobytes())
        if key not in _ROUTER_MEMO:
            _ROUTER_MEMO[key] = super().router(bias)
        return _ROUTER_MEMO[key]


class Pipeline:
    """Loads the index, the rerank store and the tuning once; runs every arm the same way."""

    def __init__(self) -> None:
        t0 = time.perf_counter()
        self.ivf = faiss.read_index(str(RUN_INDEX))
        self.backend = ivf_tune.as_backend(self.ivf)
        self.part = self.backend.partition
        self._memo_router()
        self.sizes = self.part.sizes.astype(np.float64)
        self.tuning = ivf_tune.Tuning.load(OUT / "tuning.npz")
        self.zero = self.part.zero_bias()
        self.flat = faiss.IndexFlatIP(D_)
        xb = base()
        for s in range(0, N, 1_000_000):
            self.flat.add(np.ascontiguousarray(xb[s : s + 1_000_000]))
        log(f"pipeline loaded in {time.perf_counter() - t0:.0f}s")

    def _memo_router(self) -> None:
        """Benchmark-side fix: ivf_tune 0.2.0's Partition.router copies the whole (nlist, d+1) router on
        every call with a nonzero bias (13 MB here, about 0.5 ms), which dominates batch-1 latency. The
        partition's class is switched to a slot-compatible subclass that caches the biased router per
        bias; the routing it returns is identical."""
        self.part.__class__ = _MemoRouterPartition

    def rerank(self, x: np.ndarray, cand: np.ndarray) -> np.ndarray:
        n, kp = cand.shape
        lab = np.where(cand < 0, 0, cand).astype(np.int64)
        dis = np.empty((n, kp), dtype=np.float32)
        self.flat.compute_distance_subset(n, faiss.swig_ptr(x), kp, faiss.swig_ptr(dis), faiss.swig_ptr(lab))
        dis[cand < 0] = -np.inf
        top = np.argpartition(-dis, K - 1, axis=1)[:, :K]
        return np.take_along_axis(cand, top, axis=1)

    def run(self, arm: str, setting: int, x: np.ndarray, kf: int, pmax: int) -> tuple[np.ndarray, np.ndarray]:
        """(found top-10 ids, lists opened per query)."""
        kp = kf * K
        n = len(x)
        if arm == "faiss":
            params = faiss.SearchParametersIVF()
            params.nprobe = setting
            _, cand = self.ivf.search(x, kp, params=params)
            probes = np.full(n, setting)
        elif arm in ("zero_bias", "bias"):
            b = self.zero if arm == "zero_bias" else self.tuning.bias
            lists, coarse = self.part.route(x, setting, b)
            _, cand = self.backend.search_lists(x, lists, coarse, kp)
            probes = np.full(n, setting)
        else:
            b = None if arm == "patience" else self.tuning.bias
            _, cand, probes = search_patience(
                self.ivf, x, kp, setting, max_probes=pmax, chunk=CHUNK, bias=b, stop_k=K
            )
        return self.rerank(x, cand), probes

    def work(self, arm: str, setting: int, x: np.ndarray, probes: np.ndarray) -> np.ndarray:
        """nlist + vectors scanned; for patience, the lists actually opened in its routing order."""
        b = self.tuning.bias if arm in ("bias", "both") else None
        lists, _ = self.part.route(x, int(probes.max()), b)
        mask = np.arange(lists.shape[1])[None, :] < probes[:, None]
        return NLIST + (self.sizes[lists] * mask).sum(axis=1)


def curve(points: list[dict[str, Any]], key: str, target: float) -> float | None:
    pts = sorted(points, key=lambda p: p["recall"])
    return interp_at(np.array([p["recall"] for p in pts]), np.array([p[key] for p in pts]), target)


def stage_sweep(pipe: Pipeline) -> dict[str, Any]:
    out = OUT / f"sweep-{CONFIG}.json"
    if out.exists():
        return json.loads(out.read_text())
    t0 = time.perf_counter()
    fit_q, test = queries()
    truth = np.load(OUT / "truth.npz")
    test_truth, fit_truth = truth["test"], truth["fit"]
    _, chk, _ = _split(len(fit_q), HOLDOUT, MAX_FIT, SEED)  # rows ivf_tune.fit never fitted or selected on
    val, val_truth = np.ascontiguousarray(fit_q[np.sort(chk)]), fit_truth[np.sort(chk)]

    # 1) k_factor for the plain Faiss arm, chosen on held-out fit queries by measured time at 0.95
    kf_choice: dict[str, Any] = {}
    for kf in K_FACTORS:
        pts = []
        for p in NPROBE_GRID:
            w0 = time.perf_counter()
            found, _ = pipe.run("faiss", p, val, kf, 0)
            sec = time.perf_counter() - w0
            pts.append({"setting": p, "recall": float(recall_at_k(found, val_truth).mean()), "sec": sec})
            if pts[-1]["recall"] >= 0.995:
                break
        kf_choice[str(kf)] = {"points": pts, "sec_at_0.95": curve(pts, "sec", 0.95)}
        log(f"k_factor {kf}: {kf_choice[str(kf)]['sec_at_0.95']}")
    ok = {kf: v["sec_at_0.95"] for kf, v in kf_choice.items() if v["sec_at_0.95"] is not None}
    kf = int(min(ok, key=ok.get))

    # 2) every arm on the test queries
    arms: dict[str, list[dict[str, Any]]] = {
        a: [] for a in ("faiss", "zero_bias", "bias", "patience", "both")
    }

    def point(arm: str, s: int, pmax: int) -> dict[str, Any]:
        w0 = time.perf_counter()
        found, probes = pipe.run(arm, s, test, kf, pmax)
        sec = time.perf_counter() - w0
        r = recall_at_k(found, test_truth)
        return {
            "setting": s,
            "recall": float(r.mean()),
            "probes": float(probes.mean()),
            "work": float(pipe.work(arm, s, test, probes).mean()),
            "sec_untimed": sec,
        }

    for arm in ("faiss", "bias"):
        for p in NPROBE_GRID:
            arms[arm].append(point(arm, p, 0))
            if arms[arm][-1]["recall"] >= 0.995:
                break
    # zero_bias: overhead/equality check at three settings
    for p in (16, 64, 256):
        arms["zero_bias"].append(point("zero_bias", p, 0))
    # patience may open up to twice the lists Faiss needs for its highest reachable target
    top_t = max([t for t in TARGETS if any(p["recall"] >= t for p in arms["faiss"])])
    pmax = min(NLIST, 2 * int(min(p["setting"] for p in arms["faiss"] if p["recall"] >= top_t)))
    for arm in ("patience", "both"):
        for pat in PAT_GRID:
            arms[arm].append(point(arm, pat, pmax))
            if arms[arm][-1]["recall"] >= 0.995:
                break
    # refine fixed-nprobe arms between grid points that bracket a target
    for arm in ("faiss", "bias"):
        for t in TARGETS:
            pts = sorted(arms[arm], key=lambda p: p["setting"])
            for a, b in itertools.pairwise(pts):
                if a["recall"] < t <= b["recall"] and b["setting"] - a["setting"] > 1:
                    for s in np.unique(np.linspace(a["setting"], b["setting"], 6).astype(int))[1:-1]:
                        if all(p["setting"] != s for p in arms[arm]):
                            arms[arm].append(point(arm, int(s), 0))
    # hard check: zero-bias code path gives the same recall as Faiss at the same nprobe
    fz = {p["setting"]: p["recall"] for p in arms["faiss"]}
    zb_check = {p["setting"]: [p["recall"], fz.get(p["setting"])] for p in arms["zero_bias"]}
    for s, (rz, rf) in zb_check.items():
        if rf is not None:
            assert abs(rz - rf) < 2e-3, f"zero-bias recall {rz} != faiss {rf} at nprobe {s}"
    res = {
        "k_factor": kf,
        "k_factor_choice": kf_choice,
        "pmax": pmax,
        "chunk": CHUNK,
        "arms": arms,
        "zero_bias_check": zb_check,
        "seconds": time.perf_counter() - t0,
        "peak_rss_gb": peak_rss_gb(),
    }
    out.write_text(json.dumps(res, indent=1))
    return res


def timing_calls(sweep: dict[str, Any]) -> list[tuple[str, int]]:
    """Settings that bracket each target for every arm; zero_bias at its sweep points and at Faiss's
    bracketing nprobes (same lists as Faiss, so Faiss's recall applies)."""
    calls: list[tuple[str, int]] = []
    brackets: dict[str, set[int]] = {}
    for arm in ("faiss", "zero_bias", "bias", "patience", "both"):
        pts = sorted(sweep["arms"][arm], key=lambda p: p["recall"])
        need: set[int] = set()
        for t in TARGETS:
            for a, b in itertools.pairwise(pts):
                if a["recall"] < t <= b["recall"]:
                    need |= {a["setting"], b["setting"]}
        brackets[arm] = need
    brackets["zero_bias"] = {p["setting"] for p in sweep["arms"]["zero_bias"]} | brackets["faiss"]
    for arm in ("faiss", "zero_bias", "bias", "patience", "both"):
        calls += [(arm, s) for s in sorted(brackets[arm])]
    return calls


def stage_time(pipe: Pipeline, sweep: dict[str, Any], repeats: int, session: str) -> dict[str, Any]:
    out = OUT / f"timing-{CONFIG}.s{session}.json"
    if out.exists():
        return json.loads(out.read_text())
    _, test = queries()
    kf, pmax = sweep["k_factor"], sweep["pmax"]
    calls = timing_calls(sweep)
    for arm, s in calls:  # warmup, before the idle check so its own load can decay
        pipe.run(arm, s, test[:500], kf, pmax)
    guard = idle_guard(load_limit=0.5, foreign_limit=FOREIGN_LIMIT)
    load_before = os.getloadavg()
    t0 = time.perf_counter()
    rng = np.random.default_rng(int(session) if session.isdigit() else 1)
    wall: dict[str, list[float]] = {f"{a}@{s}": [] for a, s in calls}
    reps: list[dict[str, Any]] = []
    gc.disable()
    try:
        for r in range(repeats):
            for attempt in range(1, MAX_TRIES + 1):
                fc = ForeignCPU()
                fc.start()
                w_rep: dict[str, float] = {}
                for i in rng.permutation(len(calls)):
                    arm, s = calls[i]
                    w0 = time.perf_counter()
                    pipe.run(arm, s, test, kf, pmax)
                    w_rep[f"{arm}@{s}"] = time.perf_counter() - w0
                f = fc.stop()
                ok = f["foreign_share"] <= FOREIGN_LIMIT
                info = {**f, "repeat": r, "attempt": attempt, "loadavg": list(os.getloadavg())}
                if ok or attempt == MAX_TRIES:
                    reps.append({**info, "kept": True, "flagged": not ok})
                    break
                reps.append({**info, "kept": False})
                log(f"repeat {r} attempt {attempt}: foreign CPU {f['foreign_share']:.1%}, redone")
                time.sleep(RETRY_WAIT)
            for k, v in w_rep.items():
                wall[k].append(v)
            log(f"session {session} repeat {r + 1}/{repeats}: foreign CPU {f['foreign_share']:.2%}")
    finally:
        gc.enable()
    res = {
        "session": session,
        "calls": calls,
        "wall_seconds": wall,
        "repeats": repeats,
        "queries_per_call": len(test),
        "load_before": load_before,
        "load_after": os.getloadavg(),
        "idle_guard": guard,
        "repeat_foreign_cpu": reps,
        "flagged_repeats": sum(1 for r in reps if r.get("flagged")),
        "env": environment(),
        "provenance": provenance(t0, {"threads": THREADS, "config": CONFIG}, load_before),
    }
    out.write_text(json.dumps(res, indent=1))
    return res


def stage_latency(pipe: Pipeline, sweep: dict[str, Any]) -> dict[str, Any]:
    """Batch-1 latency: each of LATENCY_QUERIES fixed test queries searched alone, per timed call.

    Patience really exits early per query here. Run with IMPACT_THREADS=1 IMPACT_CPUS=5: Faiss does not
    split one query's scan over threads (it parallelises over queries), so one pinned core is the
    well-defined per-query latency."""
    out = OUT / f"latency-{CONFIG}-{THREADS}t.json"
    if out.exists():
        return json.loads(out.read_text())
    _, test = queries()
    kf, pmax = sweep["k_factor"], sweep["pmax"]
    rows = np.sort(np.random.default_rng(7).choice(len(test), LATENCY_QUERIES, replace=False))
    x = np.ascontiguousarray(test[rows])
    calls = timing_calls(sweep)
    for arm, s in calls:  # warmup
        for i in range(5):
            pipe.run(arm, s, x[i : i + 1], kf, pmax)
    guard = idle_guard(load_limit=0.5, foreign_limit=FOREIGN_LIMIT)
    load_before = os.getloadavg()
    t0 = time.perf_counter()
    res_calls: dict[str, Any] = {}
    order = np.random.default_rng(3).permutation(len(calls))
    gc.disable()
    try:
        for j in order:
            arm, s = calls[j]
            fc = ForeignCPU()
            fc.start()
            ms = np.empty(LATENCY_QUERIES)
            for i in range(LATENCY_QUERIES):
                w0 = time.perf_counter()
                pipe.run(arm, s, x[i : i + 1], kf, pmax)
                ms[i] = (time.perf_counter() - w0) * 1e3
            f = fc.stop()
            res_calls[f"{arm}@{s}"] = {
                "mean_ms": float(ms.mean()),
                "p50_ms": float(np.percentile(ms, 50)),
                "p90_ms": float(np.percentile(ms, 90)),
                "p99_ms": float(np.percentile(ms, 99)),
                "max_ms": float(ms.max()),
                "foreign_share": f["foreign_share"],
                "ms": np.round(ms, 4).tolist(),
            }
            log(f"latency {arm}@{s}: p50 {res_calls[f'{arm}@{s}']['p50_ms']:.2f} ms, p99 {res_calls[f'{arm}@{s}']['p99_ms']:.2f} ms")
    finally:
        gc.enable()
    res = {
        "threads": THREADS,
        "cpus": os.environ.get("IMPACT_CPUS", ""),
        "queries": LATENCY_QUERIES,
        "query_rows_seed": 7,
        "calls": res_calls,
        "load_before": load_before,
        "load_after": os.getloadavg(),
        "idle_guard": guard,
        "env": environment(),
        "provenance": provenance(t0, {"threads": THREADS, "config": CONFIG}, load_before),
    }
    out.write_text(json.dumps(res, indent=1))
    return res


def read(path: str) -> str:
    try:
        return Path(path).read_text().strip()
    except OSError:
        return ""


def environment() -> dict[str, Any]:
    cpuinfo = read("/proc/cpuinfo").splitlines()
    return {
        "cpu": next((x.split(":", 1)[1].strip() for x in cpuinfo if "model name" in x), ""),
        "threads": THREADS,
        "governor": read("/sys/devices/system/cpu/cpufreq/policy0/scaling_governor"),
        "boost": read("/sys/devices/system/cpu/cpufreq/boost"),
        "kernel": platform.release(),
        "numpy": np.__version__,
        "faiss": faiss.__version__,
        "ivf_tune": ivf_tune.__version__,
    }


def stage_report(sweep: dict[str, Any], sessions: list[dict[str, Any]], usd_per_vcpu_hour: float) -> None:
    n = sessions[0]["queries_per_call"]
    vcpus = int(sessions[0]["env"]["threads"])
    lat_file = OUT / f"latency-{CONFIG}-1t.json"
    latency = json.loads(lat_file.read_text()) if lat_file.exists() else None
    pooled: dict[str, list[float]] = {}
    for t in sessions:
        for k, v in t["wall_seconds"].items():
            pooled.setdefault(k, []).extend(v)
    med = {k: float(np.median(v)) for k, v in pooled.items()}
    per_session = [{k: float(np.median(v)) for k, v in t["wall_seconds"].items()} for t in sessions]
    faiss_pts = sweep["arms"]["faiss"]

    def arm_points(arm: str, table: dict[str, float], field: str = "sec") -> list[dict[str, Any]]:
        if arm == "zero_bias":  # zero_bias opens Faiss's lists: Faiss's recall, at Faiss's timed nprobes only
            timed = {int(k.split("@")[1]) for k in table if k.startswith("faiss@")}
            src = [p for p in faiss_pts if p["setting"] in timed]
        else:
            src = sweep["arms"][arm]
        return [{**p, field: table[f"{arm}@{p['setting']}"]} for p in src if f"{arm}@{p['setting']}" in table]

    def at(arm: str, table: dict[str, float], t: float, field: str = "sec") -> float | None:
        pts = arm_points(arm, table, field)
        return curve(pts, field, t) if len(pts) >= 2 else None

    rows = []
    for arm in ("faiss", "zero_bias", "bias", "patience", "both"):
        for t in TARGETS:
            sec = at(arm, med, t)
            work_src = faiss_pts if arm == "zero_bias" else sweep["arms"][arm]
            row: dict[str, Any] = {"arm": arm, "target": t, "sec_per_batch": sec, "work": curve(work_src, "work", t)}
            row["session_sec"] = [at(arm, ps, t) for ps in per_session]
            if latency:
                for q in ("p50_ms", "p99_ms", "mean_ms"):
                    row[q] = at(arm, {k: v[q] for k, v in latency["calls"].items()}, t, q)
            rows.append(row)
    base_by_t = {r["target"]: r for r in rows if r["arm"] == "faiss"}
    for r in rows:
        b = base_by_t[r["target"]]
        ok = r["sec_per_batch"] is not None and b["sec_per_batch"] is not None
        r["qps"] = n / r["sec_per_batch"] if r["sec_per_batch"] else None
        r["time_change"] = r["sec_per_batch"] / b["sec_per_batch"] - 1 if ok else None
        sc = [
            x / y - 1
            for x, y in zip(r["session_sec"], b["session_sec"], strict=True)
            if x is not None and y is not None
        ]
        r["time_change_sessions"] = sc
        r["time_change_session_min_max"] = [min(sc), max(sc)] if sc else None
        r["work_change"] = r["work"] / b["work"] - 1 if r["work"] and b["work"] else None
        for q in ("p50_ms", "p99_ms"):
            if r.get(q) is not None and b.get(q):
                r[f"{q[:3]}_change"] = r[q] / b[q] - 1
        r["usd_per_billion_queries"] = (
            r["sec_per_batch"] / n * 1e9 * vcpus / 3600 * usd_per_vcpu_hour if r["sec_per_batch"] else None
        )
    f_pts = sorted((int(k.split("@")[1]), v) for k, v in med.items() if k.startswith("faiss@"))
    f_np, f_sec = np.array([p for p, _ in f_pts], float), np.array([v for _, v in f_pts])
    overhead = {
        k: v / float(np.interp(int(k.split("@")[1]), f_np, f_sec)) - 1
        for k, v in med.items()
        if k.startswith("zero_bias@") and f_np[0] <= int(k.split("@")[1]) <= f_np[-1]
    }
    sess_info = [
        {
            "session": t["session"],
            "repeats": t["repeats"],
            "load_before": t["load_before"],
            "load_after": t["load_after"],
            "flagged_repeats": t.get("flagged_repeats"),
            "max_foreign_share": max((x["foreign_share"] for x in t.get("repeat_foreign_cpu", []) if x.get("kept")), default=None),
            "date": t.get("provenance", {}).get("date"),
            "guard_mode": t.get("idle_guard", {}).get("mode"),
        }
        for t in sessions
    ]
    report = {
        "dataset": NAME,
        "index": {"sq8": f"IVF{NLIST},SQ8", "pq4": f"IVF{NLIST},PQ{PQ_M}x4fs"}[CONFIG]
        + " (inner product) + exact float rerank",
        "k_factor": sweep["k_factor"],
        "patience_chunk": CHUNK,
        "pmax": sweep["pmax"],
        "rows": rows,
        "sessions": sess_info,
        "zero_bias_time_overhead": overhead,
        "usd_per_vcpu_hour": usd_per_vcpu_hour,
        "timing_env": sessions[0]["env"],
        "latency": None if latency is None else {"threads": latency["threads"], "cpus": latency["cpus"], "queries": latency["queries"], "load_before": latency["load_before"], "load_after": latency["load_after"]},
        "provenance": provenance(T0, {"config": CONFIG}),
    }
    (RESULTS / f"impact-t2i-10M-{CONFIG}.json").write_text(json.dumps(report, indent=1) + "\n")
    pct = lambda x: "n/a" if x is None else f"{100 * x:+.1f}%"  # noqa: E731
    ms = lambda x: "n/a" if x is None else f"{x:.2f}"  # noqa: E731
    reps = sum(t["repeats"] for t in sessions)
    lines = [
        f"# T2I-10M, {report['index']}",
        "",
        f"10,000 held-out text queries, recall@10 after reranking {sweep['k_factor'] * K} candidates "
        f"(k_factor {sweep['k_factor']}, chosen for plain Faiss on held-out fit queries). Patience opens "
        f"{CHUNK} lists per step and counts patience in steps (patience_chunk = {CHUNK}), up to {sweep['pmax']} lists. "
        f"Throughput: {vcpus} threads, batches of 10,000 queries, median over {len(sessions)} session(s) x "
        f"{sessions[0]['repeats']} repeats ({reps} batches per setting), idle-machine guard per session. "
        "Every arm is read at exactly the target recall by interpolating between the two settings that bracket it. "
        "zero_bias is ivf-tune's code path with zero biases at Faiss's own nprobe (same lists, same recall).",
        "",
    ]
    if latency:
        lines += [
            f"Latency: batch 1, {latency['queries']:,} fixed test queries searched one at a time, {latency['threads']} "
            f"thread pinned to CPU {latency['cpus'] or 'any'}; p50/p99 interpolated between the bracketing settings "
            "like the other columns (a quantile of a mixture is not exactly this, so read them as indicative).",
            "",
        ]
    lines += [
        "| Target | Arm | QPS | Time vs Faiss | Session range | Work vs Faiss | p50 ms | p99 ms | p99 vs Faiss | $ per 1B queries |",
        "|---:|---|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        if r["sec_per_batch"] is None and r["work"] is None:
            continue
        q = "n/a" if r["qps"] is None else f"{r['qps']:,.0f}"
        usd = "n/a" if r["usd_per_billion_queries"] is None else f"{r['usd_per_billion_queries']:,.2f}"
        mm = r["time_change_session_min_max"]
        rng_cell = "n/a" if not mm else f"{pct(mm[0])} to {pct(mm[1])}"
        lines.append(
            f"| {r['target']:.2f} | {r['arm']} | {q} | {pct(r['time_change'])} | {rng_cell} "
            f"| {pct(r['work_change'])} | {ms(r.get('p50_ms'))} | {ms(r.get('p99_ms'))} | {pct(r.get('p99_change'))} | {usd} |"
        )
    lines += [
        "",
        "| Session | Finished | Guard mode | Repeats | Load before | Load after | Max foreign CPU per repeat | Flagged repeats |",
        "|---|---|---|---:|---|---|---:|---:|",
    ]
    for si in sess_info:
        mf = "n/a" if si["max_foreign_share"] is None else f"{si['max_foreign_share']:.1%}"
        lines.append(
            f"| {si['session']} | {si['date'] or 'n/a'} | {si['guard_mode'] or 'none'} | {si['repeats']} | {[round(x, 2) for x in si['load_before']]} "
            f"| {[round(x, 2) for x in si['load_after']]} | {mf} | {si['flagged_repeats']} |"
        )
    lines += [
        "",
        f"Cost assumes ${usd_per_vcpu_hour}/vCPU-hour (AWS c7i on-demand, us-east-1, Dec 2026: $0.714/h",
        "for 16 vCPUs; 1-year reserved $0.031, spot about $0.025) and the measured 12-thread throughput",
        "(Ryzen 5 7600X, 6 cores x 2 threads). The percentage change carries over between machines; the",
        "dollar figure is indicative and scales linearly in the price. It counts search CPU only: memory,",
        "storage and the rest of a serving stack are not included, and the saving does not reduce RAM.",
        "",
        "Zero-bias code-path overhead vs index.search at the same nprobe: "
        + ", ".join(f"{k.split('@')[1]}: {pct(v)}" for k, v in sorted(overhead.items(), key=lambda kv: int(kv[0].split('@')[1]))),
    ]
    (RESULTS / f"impact-t2i-10M-{CONFIG}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="truth,build,fit,sweep", help=f"comma list of {STAGES}")
    ap.add_argument("--repeats", type=int, default=7)
    ap.add_argument("--session", default="1", help="timing session id: timing-{config}.s{session}.json")
    ap.add_argument("--usd-per-vcpu-hour", type=float, default=0.0446)
    args = ap.parse_args()
    stages = args.stages.split(",")
    OUT.mkdir(parents=True, exist_ok=True)
    if os.environ.get("IMPACT_CPUS"):
        os.sched_setaffinity(0, {int(c) for c in os.environ["IMPACT_CPUS"].split(",")})
    t0 = time.perf_counter()
    log(f"config {CONFIG}, stages {stages}, {THREADS} threads, load {os.getloadavg()}")
    if "truth" in stages:
        log(f"truth: {stage_truth()}")
    if "build" in stages:
        log(f"build: {stage_build()}")
        log(f"build sq8: {stage_build_sq8()}")
    if "fit" in stages:
        log(f"fit: {stage_fit()}")
    pipe = None
    sweep = None
    if {"sweep", "time", "latency"} & set(stages):
        pipe = Pipeline()
    if "sweep" in stages:
        assert pipe is not None
        sweep = stage_sweep(pipe)
        log(f"sweep done: k_factor {sweep['k_factor']}, {sweep['seconds']:.0f}s")
    if "time" in stages:
        assert pipe is not None
        sweep = sweep or json.loads((OUT / f"sweep-{CONFIG}.json").read_text())
        stage_time(pipe, sweep, args.repeats, args.session)
        log(f"timing session {args.session} done")
    if "latency" in stages:
        assert pipe is not None
        sweep = sweep or json.loads((OUT / f"sweep-{CONFIG}.json").read_text())
        stage_latency(pipe, sweep)
        log("latency done")
    if "report" in stages:
        sweep = sweep or json.loads((OUT / f"sweep-{CONFIG}.json").read_text())
        files = sorted(OUT.glob(f"timing-{CONFIG}.s*.json"))
        if not files:  # legacy single session (timing-sq8.json, measured before the guard existed)
            legacy = json.loads((OUT / f"timing-{CONFIG}.json").read_text())
            files_data = [{**legacy, "session": "legacy"}]
        else:
            files_data = [json.loads(f.read_text()) for f in files]
        stage_report(sweep, files_data, args.usd_per_vcpu_hour)
    log(f"all done in {time.perf_counter() - t0:.0f}s, peak RSS {peak_rss_gb():.1f} GB")


if __name__ == "__main__":
    main()
