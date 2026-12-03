"""Build each index, fit ivf_tune, and record per-query recall and work at every probe count.

Recall at p probes is list coverage: the share of a query's true top-K in its first p lists. For IVF-Flat
that equals search recall, so one sort per query replaces 1,024 scans. Real searches check it on every
index. All outputs are deterministic, so jobs run in parallel.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from typing import Any

THREADS = os.cpu_count() or 1
VALIDATE = (1, 2, 4, 8, 16, 32, 64)
MAX_GAP = 5e-3  # mean recall gap allowed: NYTimes has many tied distances (same distance, other id)


def _limit_threads(n: int) -> None:
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = str(n)


def _init_worker(threads: int) -> None:
    import faiss

    faiss.omp_set_num_threads(threads)


def truth_job(name: str) -> str:
    import faiss
    import numpy as np
    from common import CACHE, K, load

    out = CACHE / f"{name}.truth.npz"
    if out.exists():
        return f"{name}: truth cached"
    base, fit_q, test, metric = load(name)
    fm = faiss.METRIC_INNER_PRODUCT if metric == "ip" else faiss.METRIC_L2
    t0 = time.perf_counter()
    test_truth = faiss.knn(test, base, K, fm)[1].astype(np.int64)
    fit_truth = faiss.knn(fit_q, base, K, fm)[1].astype(np.int64)
    tmp = out.with_suffix(".tmp.npz")
    np.savez(tmp, test=test_truth, fit=fit_truth)
    tmp.rename(out)
    return f"{name}: truth for {len(test):,} + {len(fit_q):,} queries in {time.perf_counter() - t0:.0f}s"


def coverage_sweep(part: Any, x: Any, labels: Any, bias: Any) -> tuple[Any, Any]:
    """Per-query (hits, work) at every probe count: hits[i, p-1] = true neighbors of query i whose
    lists are among its first p lists; work[i, p-1] = nlist + total size of those p lists."""
    import numpy as np

    n, nlist = len(x), part.nlist
    hits = np.empty((n, nlist), dtype=np.uint8)
    work = np.empty((n, nlist), dtype=np.float32)
    sizes = part.sizes.astype(np.float64)
    step = 2048
    for s in range(0, n, step):
        e = min(n, s + step)
        ranked = np.argsort(-part.scores(x[s:e], bias), axis=1, kind="stable")
        pos = np.empty_like(ranked)
        np.put_along_axis(pos, ranked, np.arange(nlist)[None, :], axis=1)
        r = np.take_along_axis(pos, labels[s:e].astype(np.int64), axis=1)  # rank of each neighbor's list
        h = np.zeros((e - s, nlist), dtype=np.int32)
        np.add.at(h, (np.repeat(np.arange(e - s), r.shape[1]), r.ravel()), 1)
        hits[s:e] = h.cumsum(axis=1)
        work[s:e] = nlist + sizes[ranked].cumsum(axis=1)
    return hits, work


def index_job(name: str, seed: int, threads: int, nlist: int) -> str:
    import faiss
    import numpy as np
    from common import CACHE, FIT_TARGET, K, load, tag

    import ivf_tune
    from ivf_tune._eval import per_query_recall

    NLIST = nlist
    t = tag(name, seed, nlist)
    done = CACHE / f"{t}.meta.json"
    if done.exists():
        return f"{t}: cached"
    base, fit_q, test, metric = load(name)
    truth = np.load(CACHE / f"{name}.truth.npz")
    test_truth, fit_truth = truth["test"], truth["fit"]
    if fit_truth.shape[0] != len(fit_q) or test_truth.shape[0] != len(test):
        raise RuntimeError(f"{name}: cached truth does not match the queries; delete {name}.truth.npz")
    fm = faiss.METRIC_INNER_PRODUCT if metric == "ip" else faiss.METRIC_L2
    d = base.shape[1]
    index_path, tuning_path = CACHE / f"{t}.index", CACHE / f"{t}.tuning.npz"

    build_s = fit_s = None
    if index_path.exists() and tuning_path.exists():  # from an interrupted run: same build, reuse it
        index = faiss.read_index(str(index_path))
        tuning = ivf_tune.Tuning.load(tuning_path)
    else:
        t0 = time.perf_counter()
        index = faiss.IndexIVFFlat(faiss.IndexFlat(d, fm), d, NLIST, fm)
        index.cp.seed = seed
        index.train(base)
        index.add(base)
        build_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        tuning = ivf_tune.fit(
            index, fit_q, fit_truth, k=K, target=FIT_TARGET, seed=seed, workers=threads, log=None
        )
        fit_s = time.perf_counter() - t0
        faiss.write_index(index, str(index_path))
        tuning.save(tuning_path)
    del base
    assert tuning.report is not None

    backend = ivf_tune.as_backend(index)
    part = backend.partition
    labels = backend.owners(test_truth)
    sweeps = {
        "centroids": coverage_sweep(part, test, labels, part.zero_bias()),
        "ivf_tune": coverage_sweep(part, test, labels, tuning.bias),
    }

    rep = tuning.report.to_dict()
    deployed_p = {"centroids": int(rep["centroids"]["nprobe"]), "ivf_tune": int(tuning.nprobe)}
    checks: list[dict[str, Any]] = []
    deployed: dict[str, Any] = {}
    for router, (hits, work) in sweeps.items():
        for p in sorted({*VALIDATE, deployed_p[router]}):
            if router == "centroids":
                params = faiss.SearchParametersIVF()
                params.nprobe = p
                found = index.search(test, K, params=params)[1]
                lists = index.quantizer.search(test, p)[1]
            else:
                found = ivf_tune.search(index, tuning, test, K, nprobe=p)[1]
                lists = ivf_tune.route(index, tuning, test, nprobe=p)[0]
            real = per_query_recall(found, test_truth)
            real_work = NLIST + part.sizes[lists].sum(axis=1).astype(np.float64)
            cov = hits[:, p - 1] / K
            row = {
                "router": router,
                "nprobe": p,
                "real_recall": float(real.mean()),
                "coverage_recall": float(cov.mean()),
                "queries_differing": int((np.abs(real - cov) > 1e-9).sum()),
                "real_work": float(real_work.mean()),
                "coverage_work": float(work[:, p - 1].mean()),
            }
            checks.append(row)
            if abs(row["real_recall"] - row["coverage_recall"]) > MAX_GAP:
                raise RuntimeError(f"{t}: coverage disagrees with real search: {row}")
            if abs(row["real_work"] / row["coverage_work"] - 1) > 1e-3:
                raise RuntimeError(f"{t}: routed lists disagree with the sweep: {row}")
            if p == deployed_p[router]:
                deployed[router] = {"nprobe": p, "test_recall": row["real_recall"], "work": row["real_work"]}

    np.savez(
        CACHE / f"{t}.sweep.npz",
        **{f"hits_{r}": h for r, (h, _) in sweeps.items()},
        **{f"work_{r}": w for r, (_, w) in sweeps.items()},
    )
    sizes = part.sizes
    meta: dict[str, Any] = {
        "dataset": name,
        "index_seed": seed,
        "metric": metric,
        "dim": d,
        "n_base": int(index.ntotal),
        "nlist": NLIST,
        "fit_queries": len(fit_q),
        "test_queries": len(test),
        "k": K,
        "list_sizes": {"min": int(sizes.min()), "median": float(np.median(sizes)), "max": int(sizes.max())},
        "build_seconds_shared_load": build_s,
        "fit_seconds_shared_load": fit_s,
        "fit_threads": threads,
        "routing": tuning.report.routing.value,
        "tuned_nprobe": tuning.nprobe,
        "report": rep,
        "deployed": deployed,
        "validation": checks,
        "faiss": faiss.__version__,
        "ivf_tune": ivf_tune.__version__,
    }
    tmp = done.with_suffix(".tmp")
    tmp.write_text(json.dumps(meta, indent=1))
    tmp.rename(done)
    c, u = deployed["centroids"], deployed["ivf_tune"]
    worst = max(abs(r["real_recall"] - r["coverage_recall"]) for r in checks)
    return (
        f"{t}: {tuning.report.routing.value} ({tuning.report.reason}); deployed nprobe "
        f"{c['nprobe']}->{u['nprobe']}, test recall {c['test_recall']:.4f}->{u['test_recall']:.4f}, "
        f"work {u['work'] / c['work'] - 1:+.1%}; coverage vs search max gap {worst:.1e}"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="*")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--nlist", default="", help="comma-separated list counts; default: common.NLIST")
    ap.add_argument("--threads", type=int, default=0, help="per worker; default: cores / workers")
    args = ap.parse_args()
    from common import CACHE, DATASETS, INDEX_SEEDS, NLIST

    names = args.datasets or list(DATASETS)
    nlists = [int(x) for x in args.nlist.split(",")] if args.nlist else [NLIST]
    workers = max(1, min(args.workers, THREADS))
    threads = args.threads or max(1, THREADS // workers)
    _limit_threads(threads)  # inherited by the spawned workers before they import numpy / faiss
    CACHE.mkdir(parents=True, exist_ok=True)
    print(f"phase 1: {workers} workers x {threads} threads", flush=True)
    t0 = time.perf_counter()
    ctx = get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=ctx, initializer=_init_worker, initargs=(threads,)) as pool:
        for f in as_completed([pool.submit(truth_job, n) for n in names]):
            print(" ", f.result(), flush=True)
        jobs = [
            pool.submit(index_job, n, s, threads, nl) for nl in nlists for n in names for s in INDEX_SEEDS
        ]
        failed = 0
        for f in as_completed(jobs):
            try:
                print(" ", f.result(), flush=True)
            except Exception as error:  # report every failure, keep the other jobs running
                failed += 1
                print("  FAILED:", error, flush=True)
    if failed:
        raise SystemExit(f"{failed} job(s) failed")
    print(f"phase 1 done in {time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    main()
