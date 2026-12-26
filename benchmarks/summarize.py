"""Statistics from prepare.py sweeps and timing.py runs: results/<dataset>.json and results/summary.md.

Work at each target recall is interpolated along the full probe sweep. Intervals are a two-level paired
bootstrap: each resample draws the index seeds with replacement and one resample of the test queries,
applied to both routers and every drawn seed (two_level_ci). Timing changes are
paired within each repeat, since the arms ran interleaved in it.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CACHE, DATASETS, INDEX_SEEDS, RESULTS, TARGETS, K, interp_at, interp_rows, tag

BOOT = 2000
ROUTERS = ("centroids", "ivf_tune")


def boot_counts(n: int, seed: int = 0) -> np.ndarray:
    """(BOOT, n) resample counts: row b says how often each test query appears in resample b."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n, np.full(n, 1 / n), size=BOOT).astype(np.float32)


def ci(x: np.ndarray) -> list[float]:
    x = x[np.isfinite(x)]
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))] if len(x) else [float("nan")] * 2


def two_level_ci(per_seed_boot: dict[int, np.ndarray] | list[np.ndarray], seed: int = 1) -> dict[str, Any]:
    """Hierarchical bootstrap over index seeds and test queries.

    per_seed_boot[s][b] is seed s's statistic on query resample b (the same resample rows for every
    seed, since the test queries are shared). Resample b draws len(seeds) seeds with replacement and
    averages their statistic on query resample b, so both seed and query variance enter the interval.
    With three seeds the seed level is coarse; the seed values and a 3-seed t-interval come with it."""
    arr = np.stack(list(per_seed_boot.values()) if isinstance(per_seed_boot, dict) else per_seed_boot)
    s, b = arr.shape
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, s, size=(b, s))
    vals = arr[pick, np.arange(b)[:, None]].mean(axis=1)
    return {"ci95_two_level": ci(vals), "ci95_query_only": ci(arr.mean(axis=0))}


def t_interval(x: list[float] | np.ndarray) -> list[float]:
    """95% Student-t interval of the mean over index seeds (df = n - 1)."""
    x = np.asarray(x, dtype=np.float64)
    tq = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776}.get(len(x) - 1, 1.96)
    h = tq * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else float("nan")
    return [float(x.mean() - h), float(x.mean() + h)]


def work_at(rec: np.ndarray, wrk: np.ndarray, target: float) -> float:
    v = interp_at(rec, wrk, target)
    return float("nan") if v is None else v


def analyse_work(name: str, metas: dict[int, dict[str, Any]], counts: np.ndarray) -> dict[str, Any]:
    per_seed: dict[int, dict[str, Any]] = {}
    boot_changes: dict[float, list[np.ndarray]] = {t: [] for t in TARGETS}
    for seed in INDEX_SEEDS:
        s = np.load(CACHE / f"{tag(name, seed)}.sweep.npz")
        n = s["hits_centroids"].shape[0]
        mean, boot = {}, {}
        for r in ROUTERS:
            hits, work = s[f"hits_{r}"].astype(np.float32), s[f"work_{r}"]
            mean[f"recall_{r}"], mean[f"work_{r}"] = hits.mean(0) / K, work.mean(0)
            # the same query resample for both routers and every seed: paired intervals
            boot[f"recall_{r}"], boot[f"work_{r}"] = counts @ hits / (n * K), counts @ work / n
        row: dict[str, Any] = {}
        for t in TARGETS:
            a = work_at(mean["recall_centroids"], mean["work_centroids"], t)
            b = work_at(mean["recall_ivf_tune"], mean["work_ivf_tune"], t)
            bc = (
                interp_rows(boot["recall_ivf_tune"], boot["work_ivf_tune"], t)
                / interp_rows(boot["recall_centroids"], boot["work_centroids"], t)
                - 1
            )
            boot_changes[t].append(bc)
            row[f"{t:.2f}"] = {"centroids_work": a, "ivf_tune_work": b, "change": b / a - 1, "ci95": ci(bc)}
        rep = metas[seed]["report"]
        deployed = metas[seed]["deployed"]
        per_seed[seed] = {
            "routing": metas[seed]["routing"],
            "reason": rep["reason"],
            "at_recall": row,
            "deployed": deployed,
        }
        if seed == INDEX_SEEDS[0]:  # one seed's curves, index p - 1 = p probes; enough for the chart
            per_seed[seed]["curves"] = {
                r: {
                    "recall": np.round(mean[f"recall_{r}"], 5).tolist(),
                    "work": np.round(mean[f"work_{r}"]).astype(int).tolist(),
                }
                for r in ROUTERS
            }
    pooled = {}
    for t in TARGETS:
        changes = [per_seed[s]["at_recall"][f"{t:.2f}"]["change"] for s in INDEX_SEEDS]
        two = two_level_ci(boot_changes[t])
        pooled[f"{t:.2f}"] = {
            "change": float(np.mean(changes)),
            "ci95": two["ci95_two_level"],  # seed x query; the query-only interval follows
            "ci95_query_only": two["ci95_query_only"],
            "seed_min": float(np.min(changes)),
            "seed_max": float(np.max(changes)),
        }
    return {"seeds": per_seed, "seeds_mean": pooled}


def timing_suffix() -> str:
    """v2 timing (idle guard, foreign-CPU accounting) supersedes the first run when present."""
    return "-v2" if any((RESULTS / "raw").glob("timing-*t-v2")) else ""


def analyse_timing(name: str, seed: int, threads: int) -> dict[str, Any] | None:
    path = RESULTS / "raw" / f"timing-{threads}t{timing_suffix()}" / f"{tag(name, seed)}.json"
    if not path.exists():
        return None
    raw = json.loads(path.read_text())
    n, nprobes, reps = raw["test_queries"], raw["nprobes"], raw["repeats"]
    rec = {
        arm: np.array([raw["recall"][f"{arm}@{p}"] for p in nprobes])
        for arm in ("faiss", "zero_bias", "ivf_tune")
    }
    measure = "cpu_seconds" if threads == 1 else "wall_seconds"
    out: dict[str, Any] = {
        "measure": "CPU time" if threads == 1 else "wall time",
        "repeats": reps,
        "source": str(path.relative_to(RESULTS)),
        "flagged_repeats": raw.get("flagged_repeats"),
        "loadavg_before": raw.get("loadavg_before"),
    }
    for t in TARGETS:
        per_rep: dict[str, list[float]] = {a: [] for a in rec}
        for r in range(reps):
            for arm in rec:
                us = np.array([raw[measure][f"{arm}@{p}"][r] for p in nprobes]) * 1e6 / n
                v = interp_at(rec[arm], us, t)
                per_rep[arm].append(float("nan") if v is None else v)
        arr = {a: np.array(v) for a, v in per_rep.items()}
        if not np.isfinite(arr["faiss"]).all() or not np.isfinite(arr["ivf_tune"]).all():
            continue

        def summary(x: np.ndarray) -> dict[str, float]:
            return {"median": float(np.median(x)), "min": float(x.min()), "max": float(x.max())}

        out[f"{t:.2f}"] = {
            "us_per_query": {a: summary(v) for a, v in arr.items()},
            "change_end_to_end": summary(arr["ivf_tune"] / arr["faiss"] - 1),
            "change_routing_only": summary(arr["ivf_tune"] / arr["zero_bias"] - 1),
            "path_overhead": summary(arr["zero_bias"] / arr["faiss"] - 1),
        }
    ratios = [np.array(raw[measure][f"ivf_tune@{p}"]) / np.array(raw[measure][f"faiss@{p}"]) for p in nprobes]
    spread = [np.median(v) / np.min(v) - 1 for v in raw[measure].values()]
    out["noise"] = {
        "repeat_spread_median": float(np.median(spread)),
        "repeat_spread_max": float(np.max(spread)),
        "same_nprobe_ivf_tune_over_faiss_median": float(np.median(np.concatenate(ratios))),
    }
    out["tuning_extra_rss_bytes"] = raw["tuning_extra_rss_bytes"]
    out["tuning_file_bytes"] = raw["tuning_file_bytes"]
    return out


def rounded(x: Any) -> Any:
    """x with floats cut to 6 significant digits, for compact JSON."""
    if isinstance(x, float):
        return float(f"{x:.6g}")
    if isinstance(x, dict):
        return {k: rounded(v) for k, v in x.items()}
    if isinstance(x, list):
        return [rounded(v) for v in x]
    return x


def fmt_pct(x: float | None) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{100 * x:+.1f}%"


def main() -> None:
    suffix = timing_suffix()
    wide = max(
        (int(d.name[7:].split("t")[0]) for d in (RESULTS / "raw").glob(f"timing-*t{suffix}")), default=1
    )
    md = [
        "| Dataset | Biases kept | Work @0.90 | Work @0.95 | Work @0.99 | CPU 1 thread @0.95 "
        f"| Wall {wide} threads @0.95 | Deployed: nprobe, test recall, work (per seed) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    counts_by_n: dict[int, np.ndarray] = {}
    for name in DATASETS:
        if not all((CACHE / f"{tag(name, s)}.meta.json").exists() for s in INDEX_SEEDS):
            print(f"{name}: phase 1 incomplete, skipped")
            continue
        metas = {s: json.loads((CACHE / f"{tag(name, s)}.meta.json").read_text()) for s in INDEX_SEEDS}
        n = metas[INDEX_SEEDS[0]]["test_queries"]
        counts = counts_by_n.setdefault(n, boot_counts(n))
        result: dict[str, Any] = {
            "dataset": name,
            **{k: metas[INDEX_SEEDS[0]][k] for k in ("metric", "dim", "n_base", "nlist", "fit_queries", "k")},
            "test_queries": n,
            "index_seeds": list(INDEX_SEEDS),
            "faiss": metas[INDEX_SEEDS[0]]["faiss"],
            "ivf_tune": metas[INDEX_SEEDS[0]]["ivf_tune"],
            "list_sizes": {s: metas[s]["list_sizes"] for s in INDEX_SEEDS},
            "coverage_vs_search_max_recall_gap": max(
                abs(c["real_recall"] - c["coverage_recall"]) for m in metas.values() for c in m["validation"]
            ),
        }
        result["work"] = analyse_work(name, metas, counts)
        for threads in sorted({1, wide}):
            result[f"timing_{threads}t"] = {
                s: r for s in INDEX_SEEDS if (r := analyse_timing(name, s, threads)) is not None
            }
        (RESULTS / f"{name}.json").write_text(json.dumps(rounded(result), indent=1) + "\n")

        routings = [result["work"]["seeds"][s]["routing"] for s in INDEX_SEEDS]
        cells = []
        for t in TARGETS:
            p = result["work"]["seeds_mean"][f"{t:.2f}"]
            lo, hi = p["ci95"]
            cells.append(f"{fmt_pct(p['change'])} [{fmt_pct(lo)}, {fmt_pct(hi)}]")

        def cpu_cell(threads: int, result: dict[str, Any] = result) -> str:
            vals = [
                r["0.95"]["change_end_to_end"]["median"]
                for r in result[f"timing_{threads}t"].values()
                if "0.95" in r and r is not None
            ]
            return fmt_pct(float(np.mean(vals))) if vals else "n/a"

        dep = []
        for s in INDEX_SEEDS:
            d = result["work"]["seeds"][s]["deployed"]
            c, u = d["centroids"], d["ivf_tune"]
            dep.append(
                f"{c['nprobe']}→{u['nprobe']}, {c['test_recall']:.3f}→{u['test_recall']:.3f}, "
                f"{fmt_pct(u['work'] / c['work'] - 1)}"
            )
        md.append(
            f"| {name} | {routings.count('biases')}/{len(routings)} | {' | '.join(cells)} "
            f"| {cpu_cell(1)} | {cpu_cell(wide)} "
            f"| {'; '.join(dep)} |"
        )
        print(md[-1], flush=True)

    (RESULTS / "summary.md").write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
