"""Ablations on the prepared indexes, scored on the same test queries by the same coverage sweep.

heuristic  bias = -lam * log(list size), lam tuned on the fit queries: the cheap alternative
fitsize    refit on 2,000 / 5,000 / 20,000 sample queries, 3 random subsets each (index seed 0)
shift      T2I biases fitted on text queries, tested on 10,000 image vectors outside the index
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

FIT_SIZES = (2_000, 5_000, 20_000)
FIT_SAMPLES = (0, 1, 2)
FITSIZE_DATASETS = ("t2i-1M", "deep-1M")
HEURISTIC_QUERIES = 5_000
THREADS = os.cpu_count() or 1


def _init_worker(threads: int) -> None:
    import faiss

    faiss.omp_set_num_threads(threads)


def _save(path: Any, meta: dict[str, Any], **arrays: Any) -> None:
    import numpy as np

    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, meta=np.array(json.dumps(meta)), **arrays)
    tmp.rename(path)


def heuristic_job(name: str, seed: int, nlist: int) -> str:
    import faiss
    import numpy as np
    from common import CACHE, FIT_TARGET, load, tag
    from prepare import coverage_sweep

    import ivf_tune
    from ivf_tune._eval import coverage_curve, interp_work

    t = tag(name, seed, nlist)
    out = CACHE / f"{t}.heuristic.npz"
    if out.exists():
        return f"{t}: heuristic cached"
    _, fit_q, test, _ = load(name)
    truth = np.load(CACHE / f"{name}.truth.npz")
    assert truth["fit"].shape[0] == len(fit_q), f"{name}: stale truth"
    index = faiss.read_index(str(CACHE / f"{t}.index"))
    backend = ivf_tune.as_backend(index)
    part = backend.partition
    rows = np.random.default_rng(seed).permutation(len(fit_q))[:HEURISTIC_QUERIES]
    x, labels = fit_q[rows], backend.owners(truth["fit"][rows])
    g = np.log(np.maximum(part.sizes, 1)).astype(np.float32)
    unit = float(part.scores(x[:2000]).std())

    def cost(lam: float) -> float:
        return interp_work(
            coverage_curve(part, x, labels, (-lam * g).astype(np.float32)), FIT_TARGET, part.nlist
        )

    tried = {0.0: cost(0.0)}
    for lam in unit * np.geomspace(1e-4, 1.0, 13):
        tried[float(lam)] = cost(float(lam))
    best = min(tried, key=tried.__getitem__)
    if best > 0:  # fine grid between the coarse neighbours of the best
        for lam in best * np.geomspace(10 ** -(1 / 6), 10 ** (1 / 6), 5):
            tried[float(lam)] = cost(float(lam))
        best = min(tried, key=tried.__getitem__)
    bias = (-best * g).astype(np.float32)
    hits, work = coverage_sweep(part, test, backend.owners(truth["test"]), bias)
    meta = {"lam": best, "unit": unit, "fit_work_by_lam": {str(k): v for k, v in sorted(tried.items())}}
    _save(out, meta, hits=hits, work=work)
    return f"{t}: heuristic lam {best:.3g} (fit work {tried[best] / tried[0.0] - 1:+.2%})"


def fitsize_job(name: str, n_fit: int, sample: int, threads: int) -> str:
    import faiss
    import numpy as np
    from common import CACHE, FIT_TARGET, INDEX_SEEDS, K, load, tag
    from prepare import coverage_sweep

    import ivf_tune

    t = tag(name, INDEX_SEEDS[0])
    out = CACHE / f"{t}.fit{n_fit}.s{sample}.npz"
    if out.exists():
        return f"{out.name}: cached"
    _, fit_q, test, _ = load(name)
    truth = np.load(CACHE / f"{name}.truth.npz")
    assert truth["fit"].shape[0] == len(fit_q), f"{name}: stale truth"
    index = faiss.read_index(str(CACHE / f"{t}.index"))
    rows = np.random.default_rng(100 + sample).choice(len(fit_q), n_fit, replace=False)
    t0 = time.perf_counter()
    tuning = ivf_tune.fit(
        index, fit_q[rows], truth["fit"][rows], k=K, target=FIT_TARGET, seed=sample, workers=threads, log=None
    )
    seconds = time.perf_counter() - t0
    assert tuning.report is not None
    backend = ivf_tune.as_backend(index)
    hits, work = coverage_sweep(backend.partition, test, backend.owners(truth["test"]), tuning.bias)
    rep = tuning.report.to_dict()
    meta = {
        "n_fit": n_fit,
        "sample": sample,
        "routing": tuning.report.routing.value,
        "reason": tuning.report.reason,
        "nprobe": int(tuning.nprobe),
        "centroids_nprobe": int(rep["centroids"]["nprobe"]),
        "fit_seconds_shared_load": seconds,
    }
    _save(out, meta, hits=hits, work=work)
    return f"{out.name}: {meta['routing']}, nprobe {meta['centroids_nprobe']}->{meta['nprobe']}"


def shift_job(seed: int) -> str:
    import faiss
    import numpy as np
    from common import CACHE, K, load, shift_queries, tag
    from prepare import coverage_sweep

    import ivf_tune

    t = tag("t2i-1M", seed)
    out = CACHE / f"{t}.shift.npz"
    if out.exists():
        return f"{t}: shift cached"
    x = shift_queries()
    truth_path = CACHE / "t2i-1M.shift-truth.npy"
    if truth_path.exists():
        truth = np.load(truth_path)
    else:
        base = load("t2i-1M")[0]
        truth = faiss.knn(x, base, K, faiss.METRIC_INNER_PRODUCT)[1].astype(np.int64)
        np.save(CACHE / f"t2i-1M.shift-truth.{seed}.npy", truth)
        os.replace(CACHE / f"t2i-1M.shift-truth.{seed}.npy", truth_path)
    index = faiss.read_index(str(CACHE / f"{t}.index"))
    tuning = ivf_tune.Tuning.load(CACHE / f"{t}.tuning.npz")
    backend = ivf_tune.as_backend(index)
    part, labels = backend.partition, backend.owners(truth)
    hc, wc = coverage_sweep(part, x, labels, part.zero_bias())
    ht, wt = coverage_sweep(part, x, labels, tuning.bias)
    _save(out, {"queries": len(x)}, hits_centroids=hc, work_centroids=wc, hits_ivf_tune=ht, work_ivf_tune=wt)
    return f"{t}: shift sweep done"


def run(workers: int, threads: int) -> None:
    from common import CACHE, DATASETS, INDEX_SEEDS, NLIST, tag

    threads = threads or max(1, THREADS // workers)
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = str(threads)
    indexes = [
        (n, s, nl)
        for n in DATASETS
        for nl in (NLIST, 4096)
        for s in INDEX_SEEDS
        if (CACHE / f"{tag(n, s, nl)}.meta.json").exists()
    ]
    ctx = get_context("spawn")
    t0 = time.perf_counter()
    with ProcessPoolExecutor(workers, mp_context=ctx, initializer=_init_worker, initargs=(threads,)) as pool:
        jobs = [pool.submit(shift_job, s) for s in INDEX_SEEDS[:1]]  # computes the shared image truth
        for f in as_completed(jobs):
            print(" ", f.result(), flush=True)
        jobs = [pool.submit(shift_job, s) for s in INDEX_SEEDS[1:]]
        jobs += [
            pool.submit(fitsize_job, n, m, j, threads)
            for n in FITSIZE_DATASETS
            for m in FIT_SIZES
            for j in FIT_SAMPLES
        ]
        jobs += [pool.submit(heuristic_job, n, s, nl) for n, s, nl in indexes]
        failed = 0
        for f in as_completed(jobs):
            try:
                print(" ", f.result(), flush=True)
            except Exception as error:  # report every failure, keep the other jobs running
                failed += 1
                print("  FAILED:", error, flush=True)
    if failed:
        raise SystemExit(f"{failed} job(s) failed")
    print(f"ablations done in {time.perf_counter() - t0:.0f}s", flush=True)


def summarize() -> None:
    import numpy as np
    from common import CACHE, DATASETS, INDEX_SEEDS, NLIST, RESULTS, TARGETS, K, interp_rows, tag
    from summarize import boot_counts, ci, fmt_pct

    def curve(hits: np.ndarray, work: np.ndarray, counts: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
        h = hits.astype(np.float32)
        if counts is None:
            return h.mean(0)[None] / K, work.mean(0)[None]
        n = len(h)
        return counts @ h / (n * K), counts @ work / n

    def change(a: tuple[Any, Any], b: tuple[Any, Any], t: float) -> np.ndarray:
        return interp_rows(*b, t) / interp_rows(*a, t) - 1

    counts = boot_counts(10_000)
    out: dict[str, Any] = {"heuristic": {}, "nlist4096": {}, "fitsize": {}, "shift": {}}
    md: list[str] = []

    # Heuristic and ivf_tune, both against centroids, on every index; paired bootstrap per index.
    md += ["### Size-penalty heuristic vs ivf-tune (work at 0.95 recall vs centroids)", ""]
    md += ["| Dataset | nlist | Heuristic | ivf-tune | ivf-tune vs heuristic |", "|---|---|---|---|---|"]
    for name in DATASETS:
        for nlist in (NLIST, 4096):
            tags = [tag(name, s, nlist) for s in INDEX_SEEDS]
            if not all((CACHE / f"{x}.heuristic.npz").exists() for x in tags):
                continue
            rows: dict[str, list[np.ndarray]] = {"heuristic": [], "ivf_tune": [], "tuned_vs_heuristic": []}
            points: dict[str, list[float]] = {k: [] for k in rows}
            for x in tags:
                s, h = np.load(CACHE / f"{x}.sweep.npz"), np.load(CACHE / f"{x}.heuristic.npz")
                c = s["hits_centroids"], s["work_centroids"]
                u = s["hits_ivf_tune"], s["work_ivf_tune"]
                e = h["hits"], h["work"]
                for key, (a, b) in {
                    "heuristic": (c, e),
                    "ivf_tune": (c, u),
                    "tuned_vs_heuristic": (e, u),
                }.items():
                    rows[key].append(change(curve(*a, counts), curve(*b, counts), 0.95))
                    points[key].append(float(change(curve(*a, None), curve(*b, None), 0.95)[0]))
            res = {
                k: {
                    "change": float(np.mean(points[k])),
                    "ci95": ci(np.mean(rows[k], axis=0)),
                    "seeds": points[k],
                }
                for k in rows
            }
            out["heuristic" if nlist == NLIST else "nlist4096"].setdefault(name, {})[str(nlist)] = res
            cells = [
                f"{fmt_pct(res[k]['change'])} [{fmt_pct(res[k]['ci95'][0])}, {fmt_pct(res[k]['ci95'][1])}]"
                for k in rows
            ]
            md.append(f"| {name} | {nlist} | {' | '.join(cells)} |")

    # Fit-sample size: change at each target, per subset, against the same index's centroids.
    md += ["", "### Sample queries needed (index seed 0; 3 random subsets each)", ""]
    md += [
        "| Dataset | Fit queries | Biases kept | Work @0.95 (each subset) | Deployed recall |",
        "|---|---|---|---|---|",
    ]
    for name in FITSIZE_DATASETS:
        s = np.load(CACHE / f"{tag(name, INDEX_SEEDS[0])}.sweep.npz")
        c = curve(s["hits_centroids"], s["work_centroids"], None)
        full = json.loads((CACHE / f"{tag(name, INDEX_SEEDS[0])}.meta.json").read_text())
        sizes = (*FIT_SIZES, full["fit_queries"])
        for m in sizes:
            entries = []
            if m == full["fit_queries"]:
                u = curve(s["hits_ivf_tune"], s["work_ivf_tune"], None)
                dep = full["deployed"]["ivf_tune"]["test_recall"]
                entries.append(
                    {
                        "routing": full["routing"],
                        "change": float(change(c, u, 0.95)[0]),
                        "deployed_recall": dep,
                    }
                )
            else:
                for j in FIT_SAMPLES:
                    f = np.load(CACHE / f"{tag(name, INDEX_SEEDS[0])}.fit{m}.s{j}.npz")
                    meta = json.loads(str(f["meta"]))
                    u = curve(f["hits"], f["work"], None)
                    dep = float(f["hits"][:, meta["nprobe"] - 1].mean() / K)
                    entries.append(
                        {
                            "routing": meta["routing"],
                            "change": float(change(c, u, 0.95)[0]),
                            "deployed_recall": dep,
                        }
                    )
            out["fitsize"].setdefault(name, {})[str(m)] = entries
            kept = sum(e["routing"] == "biases" for e in entries)
            changes = ", ".join(fmt_pct(e["change"]) for e in entries)
            md.append(
                f"| {name} | {m:,} | {kept}/{len(entries)} | {changes} "
                f"| {', '.join(format(e['deployed_recall'], '.3f') for e in entries)} |"
            )

    # Shift: text-fitted biases on image queries.
    md += ["", "### Query shift: T2I biases fitted on text queries, tested on image queries", ""]
    md += ["| Target | Work change (mean of 3 seeds) | 95% CI |", "|---|---|---|"]
    shift = [np.load(CACHE / f"{tag('t2i-1M', s)}.shift.npz") for s in INDEX_SEEDS]
    for t in TARGETS:
        pts = [
            float(
                change(
                    curve(z["hits_centroids"], z["work_centroids"], None),
                    curve(z["hits_ivf_tune"], z["work_ivf_tune"], None),
                    t,
                )[0]
            )
            for z in shift
        ]
        boots = np.mean(
            [
                change(
                    curve(z["hits_centroids"], z["work_centroids"], counts),
                    curve(z["hits_ivf_tune"], z["work_ivf_tune"], counts),
                    t,
                )
                for z in shift
            ],
            axis=0,
        )
        out["shift"][f"{t:.2f}"] = {"change": float(np.mean(pts)), "ci95": ci(boots), "seeds": pts}
        lo, hi = ci(boots)
        md.append(f"| {t:.2f} | {fmt_pct(float(np.mean(pts)))} | [{fmt_pct(lo)}, {fmt_pct(hi)}] |")

    (RESULTS / "ablations.json").write_text(json.dumps(out, indent=1))
    (RESULTS / "ablations.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("run", "summarize"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()
    if args.action == "run":
        run(args.workers, args.threads)
    else:
        summarize()


if __name__ == "__main__":
    main()
