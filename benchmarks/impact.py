"""Realistic IVF-PQ cost benchmark: T2I-10M, IVF16384 + 4-bit fast-scan PQ + exact float rerank.

Stages (each cached under data/cache/t2i-10M/, skipped if present; run heavy ones under
`flock /tmp/heavy-compute.lock`):

  truth   exact top-10 for the test and fit queries over all 10M vectors (+ float64 spot check)
  build   IVF16384,PQ100x4fs (inner product), coarse k-means and PQ trained on a 1M random sample
  fit     ivf_tune biases on the fit queries (list coverage; the PQ index cannot reach 0.95 unreranked)
  sweep   real searches for every arm on the test queries: recall@10 after rerank, probes, work
  time    12-thread throughput at the settings that bracket each recall target (idle machine only)
  report  QPS and cost at exactly equal recall -> results/impact-t2i-10M.{json,md}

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
from ivf_tune.stopping import search_patience  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CACHE, DATA, RESULTS, TARGETS, TEST_QUERIES, _disjoint, fbin, interp_at  # noqa: E402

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
STAGES = ("truth", "build", "fit", "sweep", "time", "report")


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


class Pipeline:
    """Loads the index, the rerank store and the tuning once; runs every arm the same way."""

    def __init__(self) -> None:
        t0 = time.perf_counter()
        self.ivf = faiss.read_index(str(RUN_INDEX))
        self.backend = ivf_tune.as_backend(self.ivf)
        self.part = self.backend.partition
        self.sizes = self.part.sizes.astype(np.float64)
        self.tuning = ivf_tune.Tuning.load(OUT / "tuning.npz")
        self.zero = self.part.zero_bias()
        self.flat = faiss.IndexFlatIP(D_)
        xb = base()
        for s in range(0, N, 1_000_000):
            self.flat.add(np.ascontiguousarray(xb[s : s + 1_000_000]))
        log(f"pipeline loaded in {time.perf_counter() - t0:.0f}s")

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


def stage_time(pipe: Pipeline, sweep: dict[str, Any], repeats: int) -> dict[str, Any]:
    out = OUT / f"timing-{CONFIG}.json"
    if out.exists():
        return json.loads(out.read_text())
    _, test = queries()
    kf, pmax = sweep["k_factor"], sweep["pmax"]
    calls = []
    for arm in ("faiss", "zero_bias", "bias", "patience", "both"):
        pts = sorted(sweep["arms"][arm], key=lambda p: p["recall"])
        need = set()
        for t in TARGETS:
            for a, b in itertools.pairwise(pts):
                if a["recall"] < t <= b["recall"]:
                    need |= {a["setting"], b["setting"]}
        if arm == "zero_bias":
            need = {p["setting"] for p in pts}
        calls += [(arm, s) for s in sorted(need)]
    # idle machine: wait (max 10 min) for the 1-minute load to fall below 0.5
    for _ in range(60):
        if os.getloadavg()[0] < 0.5:
            break
        time.sleep(10)
    load_before = os.getloadavg()
    assert load_before[0] < 0.5, f"machine busy (load {load_before}); timing refused"
    for arm, s in calls:  # warmup
        pipe.run(arm, s, test[:500], kf, pmax)
    rng = np.random.default_rng(1)
    wall: dict[str, list[float]] = {f"{a}@{s}": [] for a, s in calls}
    gc.disable()
    try:
        for _ in range(repeats):
            for i in rng.permutation(len(calls)):
                arm, s = calls[i]
                w0 = time.perf_counter()
                pipe.run(arm, s, test, kf, pmax)
                wall[f"{arm}@{s}"].append(time.perf_counter() - w0)
    finally:
        gc.enable()
    res = {
        "calls": calls,
        "wall_seconds": wall,
        "repeats": repeats,
        "queries_per_call": len(test),
        "load_before": load_before,
        "load_after": os.getloadavg(),
        "env": environment(),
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


def stage_report(sweep: dict[str, Any], timing: dict[str, Any], usd_per_vcpu_hour: float) -> None:
    n = timing["queries_per_call"]
    med = {k: float(np.median(v)) for k, v in timing["wall_seconds"].items()}
    rows = []
    for arm in ("faiss", "bias", "patience", "both"):
        pts = []
        for p in sweep["arms"][arm]:
            key = f"{arm}@{p['setting']}"
            if key in med:
                pts.append({**p, "sec": med[key]})
        for t in TARGETS:
            sec = curve(pts, "sec", t)
            work = curve(sweep["arms"][arm], "work", t)
            rows.append({"arm": arm, "target": t, "sec_per_batch": sec, "work": work})
    base_by_t = {r["target"]: r for r in rows if r["arm"] == "faiss"}
    for r in rows:
        b = base_by_t[r["target"]]
        ok = r["sec_per_batch"] is not None and b["sec_per_batch"] is not None
        r["qps"] = n / r["sec_per_batch"] if r["sec_per_batch"] else None
        r["time_change"] = r["sec_per_batch"] / b["sec_per_batch"] - 1 if ok else None
        r["work_change"] = r["work"] / b["work"] - 1 if r["work"] and b["work"] else None
        # cost: THREADS vCPUs busy for sec_per_batch per n queries
        r["usd_per_billion_queries"] = (
            r["sec_per_batch"] / n * 1e9 * THREADS / 3600 * usd_per_vcpu_hour if r["sec_per_batch"] else None
        )
    # zero-bias path vs Faiss at the same nprobe: Faiss time interpolated linearly in nprobe
    f_pts = sorted((int(k.split("@")[1]), v) for k, v in med.items() if k.startswith("faiss@"))
    f_np, f_sec = np.array([p for p, _ in f_pts], float), np.array([v for _, v in f_pts])
    overhead = {
        k: v / float(np.interp(int(k.split("@")[1]), f_np, f_sec)) - 1
        for k, v in med.items()
        if k.startswith("zero_bias@") and f_np[0] <= int(k.split("@")[1]) <= f_np[-1]
    }
    report = {
        "dataset": NAME,
        "index": {"sq8": f"IVF{NLIST},SQ8", "pq4": f"IVF{NLIST},PQ{PQ_M}x4fs"}[CONFIG]
        + " (inner product) + exact float rerank",
        "k_factor": sweep["k_factor"],
        "patience_chunk": CHUNK,
        "rows": rows,
        "zero_bias_time_overhead": overhead,
        "usd_per_vcpu_hour": usd_per_vcpu_hour,
        "timing_env": timing["env"],
        "load_before_after": [timing["load_before"], timing["load_after"]],
    }
    (RESULTS / f"impact-t2i-10M-{CONFIG}.json").write_text(json.dumps(report, indent=1) + "\n")
    pct = lambda x: "n/a" if x is None else f"{100 * x:+.1f}%"  # noqa: E731
    lines = [
        f"# T2I-10M, {report['index']}",
        "",
        f"10,000 held-out text queries, recall@10 after reranking {sweep['k_factor'] * K} candidates "
        f"(k_factor {sweep['k_factor']}, chosen for plain Faiss on held-out fit queries). {THREADS} threads, "
        f"median of {timing['repeats']} timed batches of 10,000 queries, idle machine. Every arm is read at "
        "exactly the target recall by interpolating between the two settings that bracket it.",
        "",
        "| Target | Arm | QPS | Time vs Faiss | Work vs Faiss | $ per 1B queries |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for r in rows:
        q = "n/a" if r["qps"] is None else f"{r['qps']:,.0f}"
        usd = "n/a" if r["usd_per_billion_queries"] is None else f"{r['usd_per_billion_queries']:,.2f}"
        lines.append(
            f"| {r['target']:.2f} | {r['arm']} | {q} | {pct(r['time_change'])} "
            f"| {pct(r['work_change'])} | {usd} |"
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
        + ", ".join(f"{k.split('@')[1]}: {pct(v)}" for k, v in overhead.items()),
    ]
    (RESULTS / f"impact-t2i-10M-{CONFIG}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="truth,build,fit,sweep", help=f"comma list of {STAGES}")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--usd-per-vcpu-hour", type=float, default=0.0446)
    args = ap.parse_args()
    stages = args.stages.split(",")
    OUT.mkdir(parents=True, exist_ok=True)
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
    sweep = timing = None
    if {"sweep", "time"} & set(stages):
        pipe = Pipeline()
    if "sweep" in stages:
        assert pipe is not None
        sweep = stage_sweep(pipe)
        log(f"sweep done: k_factor {sweep['k_factor']}, {sweep['seconds']:.0f}s")
    if "time" in stages:
        assert pipe is not None
        sweep = sweep or json.loads((OUT / f"sweep-{CONFIG}.json").read_text())
        timing = stage_time(pipe, sweep, args.repeats)
        log("timing done")
    if "report" in stages:
        sweep = sweep or json.loads((OUT / f"sweep-{CONFIG}.json").read_text())
        timing = timing or json.loads((OUT / f"timing-{CONFIG}.json").read_text())
        stage_report(sweep, timing, args.usd_per_vcpu_hour)
    log(f"all done in {time.perf_counter() - t0:.0f}s, peak RSS {peak_rss_gb():.1f} GB")


if __name__ == "__main__":
    main()
