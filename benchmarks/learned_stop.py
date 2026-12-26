"""Learned per-query probe budgets as baselines for the stopping table (1,024-list indexes).

Two baselines, named for the work they follow, not reproductions of it:

  laet_gbdt   LAET-style (Li et al., SIGMOD 2020): gradient-boosted trees predict log(probes needed) from
              coarse-score features plus features of the first F=8 lists' real search results; the query
              is then given budget max(F, m * exp(prediction)).
  lasso_poly  QASP-LITE-style: Lasso on degree-2 polynomial features of the coarse-score features only
              (no list scan before the prediction); budget m * exp(prediction).

Label: the probes the query needs for full recall@10 in the given routing order (rank of the last list
holding a true neighbour). Training rows are exactly the rows ivf_tune.fit fitted its biases on
(api._split fit rows, seed = index seed); the multiplier m is tuned per target on ivf-tune's check slice,
the rows the stopping rules are tuned on. The test queries are used only for reporting, two ways as in
stopping.py: at exactly the target recall along m (equal recall), and with the check-tuned m at the
recall it reaches (deployable). Work = nlist + vectors in the opened lists; for laet_gbdt that includes
its first F lists even when the budget is smaller.

  flock /tmp/heavy-compute.lock uv run --group bench --with scikit-learn python benchmarks/learned_stop.py --workers 3
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

THREADS = int(os.environ.get("LEARNED_THREADS", "4"))
os.environ["STOPPING_THREADS"] = str(THREADS)
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = str(THREADS)

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CACHE, DATASETS, INDEX_SEEDS, NLIST, RESULTS, TARGETS, K, code_hash, interp_at, interp_rows, provenance, tag  # noqa: E402
from stopping import (  # noqa: E402
    FIT_HOLDOUT,
    FIT_MAX,
    coverage_from_order,
    equal_recall_stats,
    load_queries,
    order_from_scores,
    param_curve,
    recall_prefix,
    work_prefix,
)
from summarize import boot_counts, fmt_pct, rounded, two_level_ci  # noqa: E402

VERSION = 1
OUT_DIR = CACHE / "learned"
F_LISTS = 8  # LAET: lists searched before the prediction
R_TOP = 32  # coarse scores used as features
SOURCES = ["benchmarks/learned_stop.py", "benchmarks/stopping.py", "benchmarks/common.py", "src/ivf_tune/partition.py"]
M_GRID = [float(x) for x in np.geomspace(0.02, 64.0, 49)]


def coarse_features(scores_sorted: np.ndarray, sizes_ranked: np.ndarray, qn: np.ndarray) -> np.ndarray:
    """Top-R scores relative to the best, three gaps, log sizes and cumulative size of the top 8, |q|."""
    s0 = scores_sorted[:, :1]
    rel = scores_sorted[:, 1:R_TOP] - s0
    gaps = np.stack([s0[:, 0] - scores_sorted[:, 1], s0[:, 0] - scores_sorted[:, 9], s0[:, 0] - scores_sorted[:, R_TOP - 1]], 1)
    ls = np.log1p(sizes_ranked[:, :8].astype(np.float64))
    cum = np.log1p(sizes_ranked[:, :8].sum(axis=1, keepdims=True).astype(np.float64))
    return np.hstack([rel, gaps, ls, cum, qn[:, None]]).astype(np.float64)


def laet_features(backend: Any, x: np.ndarray, order: np.ndarray, s_sorted: np.ndarray, metric: str) -> np.ndarray:
    """Features of the first F lists' real search: 1st and 10th result, ratios to the first coarse
    score, and how many of the running top 10 came from the first list."""
    lists = np.ascontiguousarray(order[:, :F_LISTS].astype(np.int64))
    part = backend.partition
    plain = part.label_scores(x, lists)
    if metric == "l2":
        xc = x - part.mu  # the scan's coarse distance |x - mu - c'|^2, as Partition.route computes it
        x2 = np.einsum("nd,nd->n", xc, xc)
        coarse = np.ascontiguousarray((x2[:, None] - plain).astype(np.float32))
    else:
        coarse = np.ascontiguousarray(plain.astype(np.float32))
    d, i = backend.search_lists(np.ascontiguousarray(x), lists, coarse, K)
    d = np.where(np.isfinite(d), d, np.nan).astype(np.float64)
    first = backend.owners(np.where(i < 0, 0, i)) == lists[:, :1]
    from_first = (first & (i >= 0)).sum(axis=1)
    c0 = s_sorted[:, 0].astype(np.float64)
    denom = np.where(np.abs(c0) > 1e-12, c0, 1e-12)
    feats = np.stack([d[:, 0], d[:, K - 1], d[:, 0] / denom, d[:, K - 1] / denom, d[:, K - 1] - d[:, 0], from_first], 1)
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)


def interp_rows_to(recall: np.ndarray, value: np.ndarray, target: np.ndarray) -> np.ndarray:
    """interp_rows with a per-row target."""
    reach = recall >= target[:, None]
    j = reach.argmax(axis=1)
    rows = np.arange(len(recall))
    i = np.maximum(j - 1, 0)
    r0, r1 = recall[rows, i], recall[rows, j]
    v0, v1 = value[rows, i], value[rows, j]
    f = np.where(j == 0, 0.0, (target - r0) / np.where(r1 > r0, r1 - r0, 1.0))
    out = np.where(j == 0, v1, v0 + f * (v1 - v0)).astype(np.float64)
    out[~reach.any(axis=1)] = np.nan
    return out


def ranked(part: Any, x: np.ndarray, bias: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    sc = part.scores(x, bias)
    order = order_from_scores(sc)
    return order, np.take_along_axis(sc, order[:, :R_TOP], 1)


def p_true(order: np.ndarray, labels: np.ndarray) -> np.ndarray:
    n, nlist = order.shape
    rankpos = np.empty_like(order)
    np.put_along_axis(rankpos, order, np.arange(nlist, dtype=np.int32)[None, :], 1)
    return np.take_along_axis(rankpos, labels.astype(np.int32), 1).max(axis=1) + 1


def run_job(job: tuple[str, int]) -> str:
    import resource

    import faiss
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import Lasso
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler

    import ivf_tune
    from ivf_tune.api import _split

    faiss.omp_set_num_threads(THREADS)
    name, seed = job
    t0 = time.perf_counter()
    out = OUT_DIR / f"v{VERSION}.{tag(name, seed)}.json"
    fit_q, test, metric = load_queries(name)
    index = faiss.read_index(str(CACHE / f"{tag(name, seed)}.index"))
    backend = ivf_tune.as_backend(index)
    part = backend.partition
    sizes = part.sizes.astype(np.int64)
    tuning = ivf_tune.Tuning.load(CACHE / f"{tag(name, seed)}.tuning.npz")
    truth = np.load(CACHE / f"{name}.truth.npz")
    _, chk, fit_rows = _split(len(fit_q), FIT_HOLDOUT, FIT_MAX, seed)
    chk, fit_rows = np.sort(chk), np.sort(fit_rows)
    assert len(chk) == tuning.report.check_queries and len(fit_rows) == tuning.report.fit_queries
    sweep = np.load(CACHE / f"{tag(name, seed)}.sweep.npz")
    counts = boot_counts(len(test))
    n_test = len(test)
    routers = {"centroids": None}
    if tuning.uses_bias:
        routers["ivf_tune"] = tuning.bias
    hits_c, work_c = sweep["hits_centroids"], sweep["work_centroids"]
    rec_c, wrk_c = hits_c.mean(0) / K, work_c.mean(0)
    bc = (counts @ hits_c.astype(np.float32) / (n_test * K), counts @ work_c / n_test)
    fixed_boot = {t: interp_rows(*bc, t) for t in TARGETS}
    fixed_w = {t: interp_at(rec_c, wrk_c, t) for t in TARGETS}
    targets: dict[str, dict[str, Any]] = {f"{t:.2f}": {} for t in TARGETS}
    boots: dict[str, np.ndarray] = {}
    info: dict[str, Any] = {}
    for router, bias in routers.items():
        hits_t, work_t = sweep[f"hits_{router}"], sweep[f"work_{router}"]
        sets = {}
        for split, rows in (("train", fit_rows), ("check", chk), ("test", None)):
            x = test if rows is None else np.ascontiguousarray(fit_q[rows])
            lab_ids = truth["test"] if rows is None else truth["fit"][rows]
            labels = backend.owners(lab_ids)
            order, s_sorted = ranked(part, x, bias)
            qn = np.linalg.norm(x, axis=1)
            fc = coarse_features(s_sorted, sizes[order[:, :8]], qn)
            fl = laet_features(backend, x, order, s_sorted, metric)
            entry = {"coarse": fc, "laet": np.hstack([fc, fl]), "p": p_true(order, labels)}
            if split == "check":
                entry["hits"], entry["work"] = coverage_from_order(order, labels, sizes)
            sets[split] = entry
            del order
        y = np.log(sets["train"]["p"].astype(np.float64))
        t_fit = time.perf_counter()
        gbdt = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.1, max_leaf_nodes=31, random_state=seed)
        gbdt.fit(sets["train"]["laet"], y)
        t_gbdt = time.perf_counter() - t_fit
        t_fit = time.perf_counter()
        lasso = make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False), StandardScaler(), Lasso(alpha=1e-3, max_iter=3000, tol=1e-3))
        lasso.fit(sets["train"]["coarse"], y)
        t_lasso = time.perf_counter() - t_fit
        models = {"laet_gbdt": (gbdt, "laet", F_LISTS), "lasso_poly": (lasso, "coarse", 1)}
        for mname, (model, feat, floor) in models.items():
            method = f"{mname}_{router}"
            pred = {s: model.predict(sets[s][feat]) for s in ("check", "test")}

            def stop_idx(split: str, m: float, pred: dict[str, np.ndarray] = pred, floor: int = floor) -> np.ndarray:
                p = np.ceil(m * np.exp(pred[split]))
                return (np.clip(p, floor, NLIST) - 1).astype(np.int32)

            ch = sets["check"]["hits"]
            m_tuned: dict[float, float] = {}
            for t in TARGETS:
                lo, hi = -8.0, 8.0  # log m; check recall increases with m
                for _ in range(40):
                    mid = 0.5 * (lo + hi)
                    if recall_prefix(stop_idx("check", float(np.exp(mid))), ch).mean() >= t:
                        hi = mid
                    else:
                        lo = mid
                m_tuned[t] = float(np.exp(hi))
            _, rec_m, wrk_m, prb_m = param_curve(lambda m: stop_idx("test", m), M_GRID, hits_t, work_t, False)
            for t in TARGETS:
                key = f"{t:.2f}"
                st, boot_w = equal_recall_stats(rec_m, wrk_m, prb_m, t, counts)
                st["change"] = st["work"] / fixed_w[t] - 1
                targets[key][method] = st
                boots[f"boot.{key}.{method}"] = boot_w / fixed_boot[t] - 1
                s = stop_idx("test", m_tuned[t])
                w = work_prefix(s, work_t)
                r = recall_prefix(s, hits_t)
                r_mean = float(r.mean())
                fc_at = interp_at(rec_c, wrk_c, r_mean)
                targets[key][f"{method}_tuned"] = {
                    "work": float(w.mean()),
                    "recall": r_mean,
                    "mean_probes": float((s + 1).mean()),
                    "p10": float(np.percentile(r, 10)),
                    "share_below_half": float((r < 0.5).mean()),
                    "m": m_tuned[t],
                    "change": float(w.mean()) / fixed_w[t] - 1,
                    "fixed_centroids_at_achieved": fc_at,
                    "change_vs_fixed_centroids_at_achieved": float(w.mean()) / fc_at - 1 if fc_at else None,
                }
                boots[f"boot.{key}.{method}_tuned"] = (counts @ w) / n_test / fixed_boot[t] - 1
                # paired at the achieved recall: method work and fixed@r on the same resample, r per resample
                r_b = (counts @ r) / n_test
                fixed_at_r = interp_rows_to(bc[0], bc[1], r_b)
                boots[f"boot.{key}.{method}_tuned_at_achieved"] = (counts @ w) / n_test / fixed_at_r - 1
            info[method] = {
                "m_tuned": {f"{t:.2f}": m_tuned[t] for t in TARGETS},
                "train_rows": int(len(fit_rows)),
                "check_rows": int(len(chk)),
                "features": int(sets["train"][feat].shape[1]),
                "train_r2_log_p": float(model.score(sets["train"][feat], y)),
                "test_r2_log_p": float(model.score(sets["test"][feat], np.log(sets["test"]["p"].astype(np.float64)))),
                "fit_seconds": t_gbdt if mname == "laet_gbdt" else t_lasso,
            }
        del sets
    np.savez(out.with_suffix(".npz"), **boots)
    res = {
        "dataset": name,
        "index_seed": seed,
        "targets": targets,
        "models": info,
        "code_hash": code_hash(SOURCES),
        "peak_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
        "seconds": time.perf_counter() - t0,
        "threads": THREADS,
    }
    out.write_text(json.dumps(rounded(res), indent=1))
    return f"  {name} seed{seed}: {res['seconds']:.0f}s, peak RSS {res['peak_rss_gb']:.1f} GB"


def load(name: str, seed: int) -> tuple[dict[str, Any], dict[str, dict[str, np.ndarray]]] | None:
    f = OUT_DIR / f"v{VERSION}.{tag(name, seed)}.json"
    if not (f.exists() and f.with_suffix(".npz").exists()):
        return None
    z = np.load(f.with_suffix(".npz"))
    boots = {f"{t:.2f}": {k.split(f"boot.{t:.2f}.", 1)[1]: z[k] for k in z.files if k.startswith(f"boot.{t:.2f}.")} for t in TARGETS}
    return json.loads(f.read_text()), boots


def summarize(datasets: list[str], t0: float, load0: Any, workers: int) -> None:
    from reanalyse import load_stop

    data: dict[str, Any] = {}
    md = [
        "# Learned per-query budgets vs fixed nprobe and patience (1,024 lists)",
        "",
        "Work change vs fixed nprobe in centroid order, mean of index seeds 0-2, two-level (seed x query) "
        "bootstrap CI. Equal recall: read at exactly the target along each rule's own parameter (m for the "
        "learned budgets, patience for patience). Deployable: parameter tuned on ivf-tune's check slice, run "
        "once on test, compared with fixed nprobe at the recall it reached (paired, recall resampled too). "
        "Models train on the rows ivf-tune fitted its biases on; no test query is used for training or tuning. "
        "laet_gbdt = LAET-style GBDT after 8 lists; lasso_poly = QASP-LITE-style Lasso on degree-2 coarse "
        "features. Rows for the ivf-tune order exist only where ivf-tune kept biases.",
        "",
    ]
    for kind in ("equal", "deployable"):
        md += [
            f"## {'Equal recall' if kind == 'equal' else 'Deployable (check-tuned), vs fixed nprobe at achieved recall'}",
            "",
            "| Dataset | Target | LAET-style GBDT | Lasso-poly | Patience | LAET-style GBDT, ivf-tune order | Patience, ivf-tune order |",
            "|---|---:|---|---|---|---|---|",
        ]
        deployable = json.loads((RESULTS / "deployable-at-achieved.json").read_text())["mean"] if kind == "deployable" else {}
        for name in datasets:
            runs = {s: load(name, s) for s in INDEX_SEEDS}
            stops = {s: load_stop(name, s) for s in INDEX_SEEDS}
            for t in TARGETS:
                key = f"{t:.2f}"
                cells = []
                for meth, stop_m in (
                    ("laet_gbdt_centroids", None),
                    ("lasso_poly_centroids", None),
                    (None, "patience_centroids"),
                    ("laet_gbdt_ivf_tune", None),
                    (None, "patience_ivf_tune"),
                ):
                    if meth:
                        if meth not in runs[INDEX_SEEDS[0]][0]["targets"][key]:
                            cells.append("-")
                            continue
                        if kind == "equal":
                            pts = [runs[s][0]["targets"][key][meth]["change"] for s in INDEX_SEEDS]
                            bt = {s: runs[s][1][key][meth] for s in INDEX_SEEDS}
                            extra = ""
                        else:
                            e = [runs[s][0]["targets"][key][f"{meth}_tuned"] for s in INDEX_SEEDS]
                            pts = [x["change_vs_fixed_centroids_at_achieved"] for x in e]
                            bt = {s: runs[s][1][key][f"{meth}_tuned_at_achieved"] for s in INDEX_SEEDS}
                            extra = f" ({np.mean([x['recall'] for x in e]):.3f})"
                        c = two_level_ci(bt)["ci95_two_level"]
                        data.setdefault(name, {}).setdefault(key, {})[f"{meth}{'' if kind == 'equal' else '_tuned'}"] = {
                            "change": float(np.mean(pts)), "seeds": pts, "ci95_two_level": c,
                        }
                        cells.append(f"{fmt_pct(float(np.mean(pts)))} [{fmt_pct(c[0])}, {fmt_pct(c[1])}]{extra}")
                    else:
                        if stop_m == "patience_ivf_tune" and "laet_gbdt_ivf_tune" not in runs[INDEX_SEEDS[0]][0]["targets"][key]:
                            cells.append("-")
                            continue
                        m = stop_m if kind == "equal" else f"{stop_m}_tuned"
                        pts = [stops[s][0]["targets"][key][m]["change"] for s in INDEX_SEEDS]
                        c = two_level_ci({s: stops[s][1][key][m] for s in INDEX_SEEDS})["ci95_two_level"]
                        if kind == "deployable":  # like-for-like reading from reanalyse.py deployable
                            dep = deployable[name][key][m]
                            cells.append(
                                f"{fmt_pct(dep['vs_fixed_centroids_at_achieved'])} [{fmt_pct(dep['ci95_vs_c'][0])}, "
                                f"{fmt_pct(dep['ci95_vs_c'][1])}] ({dep['recall']:.3f})"
                            )
                        else:
                            cells.append(f"{fmt_pct(float(np.mean(pts)))} [{fmt_pct(c[0])}, {fmt_pct(c[1])}]")
                md.append(f"| {name} | {key} | " + " | ".join(cells) + " |")
        md.append("")
    models = {f"{n}.seed{s}": load(n, s)[0]["models"] for n in datasets for s in INDEX_SEEDS}
    md += ["## Model fit (log probes needed), mean R^2 over seeds", "", "| Dataset | Model | Train R^2 | Test R^2 |", "|---|---|---:|---:|"]
    for n in datasets:
        for meth in models[f"{n}.seed0"]:
            tr = np.mean([models[f"{n}.seed{s}"][meth]["train_r2_log_p"] for s in INDEX_SEEDS])
            te = np.mean([models[f"{n}.seed{s}"][meth]["test_r2_log_p"] for s in INDEX_SEEDS])
            md.append(f"| {n} | {meth} | {tr:.3f} | {te:.3f} |")
    payload = {
        "config": {"nlist": NLIST, "f_lists": F_LISTS, "r_top": R_TOP, "m_grid": [M_GRID[0], M_GRID[-1], len(M_GRID)], "version": VERSION, "workers": workers, "threads_per_worker": THREADS},
        "results": data,
        "models": models,
        "per_seed_runtime_s": {f"{n}.seed{s}": load(n, s)[0]["seconds"] for n in datasets for s in INDEX_SEEDS},
        "provenance": provenance(t0, {"code_hash": code_hash(SOURCES)}, load0),
    }
    (RESULTS / "learned-stop-nlist1024.json").write_text(json.dumps(rounded(payload), indent=1) + "\n")
    (RESULTS / "learned-stop-nlist1024.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="*", default=list(DATASETS))
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0, load0 = time.perf_counter(), os.getloadavg()
    jobs = [(n, s) for n in args.datasets for s in INDEX_SEEDS if load(n, s) is None]
    if jobs and not args.summarize_only:
        import multiprocessing as mp

        jobs.sort(key=lambda j: -(CACHE / f"{tag(j[0], j[1])}.index").stat().st_size)
        print(f"{len(jobs)} jobs, {args.workers} workers x {THREADS} threads", flush=True)
        with mp.get_context("spawn").Pool(args.workers, maxtasksperchild=1) as pool:
            for line in pool.imap_unordered(run_job, jobs):
                print(line, flush=True)
    if all(load(n, s) is not None for n in args.datasets for s in INDEX_SEEDS):
        summarize(args.datasets, t0, load0, args.workers)


if __name__ == "__main__":
    main()
