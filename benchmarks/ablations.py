"""Ablations on the prepared indexes, scored on the same test queries by the same coverage sweep.

heuristic  bias = -lam * log(list size), lam tuned on the fit queries: the cheap alternative
fitsize    refit on 2,000 / 5,000 / 20,000 sample queries, 3 random subsets each (index seed 0)
shift      T2I biases fitted on text queries, tested on 10,000 image vectors outside the index
grid       28 pre-registered arms (tau_frac x gamma) fitted exactly as ivf_tune.fit fits its 8, scored on the
           select slice (what fit would choose from) and on the test queries -> results/arm-grid.{json,md}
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
    from summarize import boot_counts, fmt_pct, two_level_ci

    def ci(per_seed: Any) -> list[float]:  # seed x query two-level interval
        return two_level_ci(list(per_seed))["ci95_two_level"]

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
                    "ci95": ci(rows[k]),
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
        boots = [
            change(
                curve(z["hits_centroids"], z["work_centroids"], counts),
                curve(z["hits_ivf_tune"], z["work_ivf_tune"], counts),
                t,
            )
            for z in shift
        ]
        out["shift"][f"{t:.2f}"] = {"change": float(np.mean(pts)), "ci95": ci(boots), "seeds": pts}
        lo, hi = ci(boots)
        md.append(f"| {t:.2f} | {fmt_pct(float(np.mean(pts)))} | [{fmt_pct(lo)}, {fmt_pct(hi)}] |")

    (RESULTS / "ablations.json").write_text(json.dumps(out, indent=1))
    (RESULTS / "ablations.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))

GRID_TAUS = (0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0)
GRID_GAMMAS = (0.0, 0.5, 1.0, 2.0)
GRID_VERSION = 1
GRID_DATASETS = ("t2i-1M", "deep-1M", "turing-1M")  # the three where ivf-tune keeps biases


def grid_job(name: str, seed: int, nlist: int, threads: int) -> str:
    """Fit every grid arm on ivf_tune.fit's own fit rows; score each on select, check and test."""
    import hashlib
    from concurrent.futures import ThreadPoolExecutor

    import faiss
    import numpy as np
    from common import CACHE, TARGETS, K, interp_rows, tag
    from prepare import coverage_sweep
    from stopping import load_queries
    from summarize import boot_counts

    import ivf_tune
    from ivf_tune._eval import coverage_curve, interp_work
    from ivf_tune._fit import Arm, candidates, fit_bias
    from ivf_tune.api import _split

    t = tag(name, seed, nlist)
    arms = [Arm(a, g) for a in GRID_TAUS for g in GRID_GAMMAS]
    key = hashlib.sha256(repr([(a.tau_frac, a.gamma, a.lam) for a in arms]).encode()).hexdigest()[:8]
    out = CACHE / f"{t}.grid.v{GRID_VERSION}.{key}.npz"
    if out.exists():
        return f"{out.name}: cached"
    t0 = time.perf_counter()
    fit_q, test, _ = load_queries(name)
    truth = np.load(CACHE / f"{name}.truth.npz")
    index = faiss.read_index(str(CACHE / f"{t}.index"))
    backend = ivf_tune.as_backend(index)
    part = backend.partition
    meta = json.loads((CACHE / f"{t}.meta.json").read_text())
    labels = backend.owners(truth["fit"])
    sel, chk, fit_rows = _split(len(fit_q), 6000, 50_000, seed)  # ivf_tune.fit defaults, seed = index seed
    assert len(fit_rows) == meta["report"]["fit_queries"] and len(sel) == meta["report"]["select_queries"]
    cands = candidates(part, fit_q[fit_rows], labels[fit_rows])
    x_sel, l_sel, x_chk, l_chk = fit_q[sel], labels[sel], fit_q[chk], labels[chk]
    l_test = backend.owners(truth["test"])
    sweep = np.load(CACHE / f"{t}.sweep.npz")
    counts = boot_counts(len(test))
    n = len(test)
    hc, wc = sweep["hits_centroids"], sweep["work_centroids"]
    bc = (counts @ hc.astype(np.float32) / (n * K), counts @ wc / n)
    fixed_boot = {tt: interp_rows(*bc, tt) for tt in TARGETS}
    fixed_mean = {tt: float(interp_rows(hc.mean(0)[None] / K, wc.mean(0)[None], tt)[0]) for tt in TARGETS}
    base_sel = interp_work(coverage_curve(part, x_sel, l_sel, part.zero_bias()), 0.95, part.nlist)
    base_chk = interp_work(coverage_curve(part, x_chk, l_chk, part.zero_bias()), 0.95, part.nlist)

    def one(arm: Any) -> tuple[Any, ...]:
        b = fit_bias(cands, part.sizes, arm, 400)
        sw = interp_work(coverage_curve(part, x_sel, l_sel, b), 0.95, part.nlist)
        cw = interp_work(coverage_curve(part, x_chk, l_chk, b), 0.95, part.nlist)
        h, w = coverage_sweep(part, test, l_test, b)
        mean = {tt: float(interp_rows(h.mean(0)[None] / K, w.mean(0)[None], tt)[0]) for tt in TARGETS}
        boot = np.stack(
            [interp_rows(counts @ h.astype(np.float32) / (n * K), counts @ w / n, tt) / fixed_boot[tt] - 1 for tt in TARGETS]
        ).astype(np.float32)
        return b, sw, cw, mean, boot

    with ThreadPoolExecutor(max_workers=threads) as pool:
        res = list(pool.map(one, arms))
    old = {(r["arm"]["tau_frac"], r["arm"]["gamma"]): r["select_work_interp"] for r in meta["report"]["arms"]}
    rows = []
    for arm, (_, sw, cw, mean, _) in zip(arms, res, strict=True):
        rows.append(
            {
                "tau": arm.tau_frac,
                "gamma": arm.gamma,
                "select_change": sw / base_sel - 1,
                "check_change": cw / base_chk - 1,
                "test_change": {f"{tt:.2f}": mean[tt] / fixed_mean[tt] - 1 for tt in TARGETS},
                "default_grid_select_work_cached": old.get((arm.tau_frac, arm.gamma)),
                "select_work": sw,
            }
        )
    repro = [abs(r["select_work"] / r["default_grid_select_work_cached"] - 1) for r in rows if r["default_grid_select_work_cached"]]
    info = {
        "index": t,
        "arms_key": key,
        "rows": rows,
        "centroids_select_work": base_sel,
        "cached_centroids_select_work": meta["report"]["centroids_select_work_interp"],
        "default_arm_select_reproduction_max_rel_diff": max(repro),
        "chosen_arm_cached": meta["report"]["chosen_arm"],
        "routing_cached": meta["routing"],
        "seconds": time.perf_counter() - t0,
        "threads": threads,
    }
    tmp = out.with_suffix(".tmp.npz")
    np.savez(tmp, meta=np.array(json.dumps(info)), biases=np.stack([r[0] for r in res]), boot=np.stack([r[4] for r in res]))
    tmp.rename(out)
    return f"{t}: grid of {len(arms)} arms in {info['seconds']:.0f}s, default-arm reproduction {max(repro):.1e}"


def grid(names: list[str], seeds: list[int], workers: int, threads: int) -> None:
    from common import NLIST

    ctx = get_context("spawn")
    t0 = time.perf_counter()
    jobs_args = [(n, s) for n in names for s in seeds]
    with ProcessPoolExecutor(workers, mp_context=ctx, initializer=_init_worker, initargs=(threads,)) as pool:
        jobs = [pool.submit(grid_job, n, s, NLIST, threads) for n, s in jobs_args]
        failed = 0
        for f in as_completed(jobs):
            try:
                print(" ", f.result(), flush=True)
            except Exception as error:
                failed += 1
                print("  FAILED:", error, flush=True)
    if failed:
        raise SystemExit(f"{failed} grid job(s) failed")
    print(f"grid done in {time.perf_counter() - t0:.0f}s", flush=True)


def grid_summarize() -> None:
    import numpy as np
    from common import CACHE, DATASETS, INDEX_SEEDS, RESULTS, TARGETS, provenance
    from summarize import fmt_pct, rounded, two_level_ci

    t0 = time.perf_counter()
    out: dict[str, Any] = {"grid": {"tau_frac": GRID_TAUS, "gamma": GRID_GAMMAS, "lam": 1e-4}, "indexes": {}}
    md = [
        "# Temperature-grid sensitivity: 28 pre-registered arms",
        "",
        f"Grid fixed before any result: tau_frac {list(GRID_TAUS)} x gamma {list(GRID_GAMMAS)}, lam 1e-4, 400 Adam "
        "steps, fitted on the same fit rows as ivf_tune.fit (api._split, seed = index seed). `Select` is the "
        "fit-data number ivf_tune.fit picks its arm by (interpolated work at 0.95 on 3,000 held-out fit queries). "
        "Test columns: work change vs centroids at equal test recall (0.95). Chosen = arm with the lowest select "
        "work over the 28; its rank is among the 28 by test work at 0.95 (1 = best). Accepted = arms whose select "
        "gain passes fit's 1% check.",
        "",
        "| Index | Default-8 choice: test | 28-grid choice (tau, gamma) | Its test change | Best test arm | Worst test arm | Rank of choice | Accepted arms |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    chosen_boot: dict[str, dict[float, dict[int, Any]]] = {}
    for f in sorted(CACHE.glob(f"*.grid.v{GRID_VERSION}.*.npz")):
        z = np.load(f)
        info = json.loads(str(z["meta"]))
        rows = info["rows"]
        default8 = [i for i, r in enumerate(rows) if r["default_grid_select_work_cached"] is not None]
        c8 = min(default8, key=lambda i: rows[i]["select_change"])
        c28 = min(range(len(rows)), key=lambda i: rows[i]["select_change"])
        test95 = np.array([r["test_change"]["0.95"] for r in rows])
        rank = int((test95 < test95[c28]).sum()) + 1
        accepted = sum(r["select_change"] <= -0.01 for r in rows)
        name, seed = info["index"].rsplit(".seed", 1)
        chosen_boot.setdefault(name, {})
        for j, tt in enumerate(TARGETS):
            chosen_boot[name].setdefault(tt, {})[int(seed)] = z["boot"][c28, j]
        out["indexes"][info["index"]] = {
            **info,
            "chosen8": {"tau": rows[c8]["tau"], "gamma": rows[c8]["gamma"], "test_change": rows[c8]["test_change"]},
            "chosen28": {"tau": rows[c28]["tau"], "gamma": rows[c28]["gamma"], "test_change": rows[c28]["test_change"]},
            "best_test_0.95": float(test95.min()),
            "worst_test_0.95": float(test95.max()),
            "rank_of_chosen28_by_test": rank,
            "accepted_arms": accepted,
        }
        md.append(
            f"| {info['index']} | {fmt_pct(rows[c8]['test_change']['0.95'])} | {rows[c28]['tau']}, {rows[c28]['gamma']} "
            f"| {fmt_pct(test95[c28])} | {fmt_pct(float(test95.min()))} | {fmt_pct(float(test95.max()))} | {rank}/28 | {accepted}/28 |"
        )
    md += ["", "## 28-grid choice, mean over index seeds, two-level CI", "", "| Dataset | Target | Change | 95% CI |", "|---|---:|---:|---|"]
    out["chosen28_pooled"] = {}
    for name in DATASETS:
        if name not in chosen_boot or len(chosen_boot[name][TARGETS[0]]) < len(INDEX_SEEDS):
            continue
        for tt in TARGETS:
            pts = [out["indexes"][f"{name}.seed{s}"]["chosen28"]["test_change"][f"{tt:.2f}"] for s in INDEX_SEEDS]
            c = two_level_ci(chosen_boot[name][tt])["ci95_two_level"]
            out["chosen28_pooled"].setdefault(name, {})[f"{tt:.2f}"] = {"change": float(np.mean(pts)), "seeds": pts, "ci95_two_level": c}
            md.append(f"| {name} | {tt:.2f} | {fmt_pct(float(np.mean(pts)))} | [{fmt_pct(c[0])}, {fmt_pct(c[1])}] |")
    out["provenance"] = provenance(t0)
    (RESULTS / "arm-grid.json").write_text(json.dumps(rounded(out), indent=1) + "\n")
    (RESULTS / "arm-grid.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))



def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("run", "summarize", "grid", "grid-summarize"))
    ap.add_argument("datasets", nargs="*", help="grid: datasets (default: the three with biases)")
    ap.add_argument("--seeds", default="0,1,2", help="grid: index seeds")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()
    if args.action == "run":
        run(args.workers, args.threads)
    elif args.action == "summarize":
        summarize()
    elif args.action == "grid":
        threads = args.threads or max(1, THREADS // args.workers)
        for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "STOPPING_THREADS"):
            os.environ[var] = str(threads)
        grid(args.datasets or list(GRID_DATASETS), [int(x) for x in args.seeds.split(",")], args.workers, threads)
        grid_summarize()
    else:
        grid_summarize()


if __name__ == "__main__":
    main()
