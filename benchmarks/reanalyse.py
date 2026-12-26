"""Reanalysis of cached results; reads caches only, never searches or fits.

  adopt       results/provenance/: legacy provenance record plus copies of the small cached metadata
  arms        spread of ivf-tune's 8 fitted arms on the select slice, from every meta.json
  ci          two-level (index seed x test query) bootstrap intervals: Table 1, stopping, query shift
  deployable  check-slice-tuned stopping rules against fixed nprobe at the recall each one reached

Run `ci` and `deployable` under the shared lock (multi-threaded matmuls):
  flock /tmp/heavy-compute.lock env OMP_NUM_THREADS=12 uv run --group bench python benchmarks/reanalyse.py ci
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    CACHE,
    DATASETS,
    HERE,
    INDEX_SEEDS,
    RESULTS,
    TARGETS,
    K,
    interp_at,
    interp_rows,
    provenance,
    tag,
)
from summarize import boot_counts, fmt_pct, rounded, t_interval, two_level_ci

STOP_DIR = CACHE / "stopping"
STOP_VERSION = 8
TUNED = ("patience_centroids_tuned", "patience_ivf_tune_tuned", "gap_centroids_tuned", "relaxed_ball_tuned")
EQUAL = ("patience_centroids", "patience_ivf_tune", "gap_centroids", "relaxed_ball")
PROV = RESULTS / "provenance"
LEGACY_COMMIT = "7b6d369"  # ivf-tune 0.2.0: the commit every cached result was produced at


def write(stem: str, payload: dict[str, Any], md: list[str]) -> None:
    (RESULTS / f"{stem}.json").write_text(json.dumps(rounded(payload), indent=1) + "\n")
    (RESULTS / f"{stem}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def cell(change: float, lo: float, hi: float) -> str:
    return f"{fmt_pct(change)} [{fmt_pct(lo)}, {fmt_pct(hi)}]"


def boot_curves(counts: np.ndarray, hits: np.ndarray, work: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = len(hits)
    return counts @ hits.astype(np.float32) / (n * K), counts @ work / n


# --------------------------------------------------------------------------------------------- adopt
def scrub(text: str) -> str:
    """Drop machine-specific absolute paths from copied logs."""
    text = re.sub(r"/home/[^/\s]+/dev/ivf-tune/", "", text)
    return re.sub(r"/home/[^/\s]+", "~", text)


def adopt() -> None:
    t0 = time.perf_counter()
    PROV.mkdir(parents=True, exist_ok=True)
    copied: dict[str, list[str]] = {"meta": [], "stopping": [], "t2i-10M": [], "logs": []}
    (PROV / "meta").mkdir(exist_ok=True)
    for f in sorted(CACHE.glob("*.meta.json")):
        shutil.copy2(f, PROV / "meta" / f.name)
        copied["meta"].append(f.name)
    (PROV / "stopping").mkdir(exist_ok=True)
    for f in sorted(STOP_DIR.glob(f"v{STOP_VERSION}.*.json")):
        shutil.copy2(f, PROV / "stopping" / f.name)
        copied["stopping"].append(f.name)
    (PROV / "t2i-10M").mkdir(exist_ok=True)
    for f in sorted((CACHE / "t2i-10M").glob("*.json")):
        shutil.copy2(f, PROV / "t2i-10M" / f.name)
        copied["t2i-10M"].append(f.name)
    (PROV / "logs").mkdir(exist_ok=True)
    for f in sorted((HERE / "logs").glob("*.log")):
        (PROV / "logs" / f.name).write_text(scrub(f.read_text()))
        copied["logs"].append(f.name)

    def first_load(log: str) -> str | None:
        p = HERE / "logs" / log
        if not p.exists():
            return None
        m = re.search(r"load \(([^)]*)\)", p.read_text())
        return m.group(1) if m else None

    timing: dict[str, Any] = {}
    for d in sorted((RESULTS / "raw").glob("timing-*t")):
        for f in sorted(d.glob("*.seed*.json")):
            r = json.loads(f.read_text())
            timing[f"{d.name}/{f.name}"] = {"loadavg_before": r["loadavg_before"], "loadavg_after": r["loadavg_after"]}
    t10 = json.loads((CACHE / "t2i-10M" / "timing-sq8.json").read_text())
    legacy = {
        "note": "Results produced before the provenance block existed. Versions are those recorded in the "
        "files themselves (meta.json faiss/ivf_tune fields, timing environment.json, stopping config).",
        "git_commit": LEGACY_COMMIT,
        "ivf_tune": "0.2.0",
        "versions": {"faiss": "1.16.0", "numpy": "2.5.5", "python": "3.12.16", "kernel": "7.3.6-cachyos"},
        "cpu": "AMD Ryzen 5 7600X 6-Core Processor",
        "files": {
            "results/<dataset>.json, results/summary.md": "summarize.py over cache sweeps and raw/timing-*t",
            "results/stopping.{json,md}": f"stopping.py, cache v{STOP_VERSION}",
            "results/ablations.{json,md}": "ablations.py summarize",
            "results/impact-t2i-10M-sq8.{json,md}": "impact.py sq8, timing-sq8.json (one session)",
        },
        "measured_under_load": {
            "raw/timing-1t/t2i-1M.seed0.json": "1-min load 6.14 (5-min 9.31) before the run",
            "raw/timing-12t/t2i-1M.seed0.json": "1-min load 5.26 before the run",
            "raw/timing-12t/{deep-1M,sift-128-euclidean}.seed0.json": "load 13.3 / 12.8 before, mostly left "
            "over from the same process's previous dataset (loadavg cannot tell); superseded by timing-*t-v2",
            "t2i-10M/sweep-pq4.json": f"sweep started at load ({first_load('impact-t2i-10M-pq4.log')}); "
            "its recall and work stand, its untimed seconds do not",
            "t2i-10M/sweep-sq8.json": f"sweep (k_factor choice by time) started at load "
            f"({first_load('impact-t2i-10M-sq8.log')}); kf 2 vs 4 differ by 0.4% in time, a tie",
            "t2i-10M/timing-sq8.json": f"load before {t10['load_before']}, after {t10['load_after']} "
            "(12 own threads plus about 2.6 more); one session, kept as session 'legacy'",
        },
        "timing_loads": timing,
        "copied": copied,
        "provenance_of_this_file": provenance(t0),
    }
    (PROV / "legacy.json").write_text(json.dumps(rounded(legacy), indent=1) + "\n")
    print(f"adopted {sum(len(v) for v in copied.values())} files into {PROV.relative_to(HERE.parent)}")


# ---------------------------------------------------------------------------------------------- arms
def arms() -> None:
    t0 = time.perf_counter()
    rows: list[dict[str, Any]] = []
    for f in sorted(CACHE.glob("*.meta.json")):
        m = json.loads(f.read_text())
        rep = m["report"]
        base = rep["centroids_select_work_interp"]
        a = [(r["arm"]["tau_frac"], r["arm"]["gamma"], r["select_work_interp"] / base - 1) for r in rep["arms"]]
        ch = rep["chosen_arm"]
        best = min(a, key=lambda x: x[2])
        rows.append(
            {
                "index": f.name[: -len(".meta.json")],
                "nlist": m["nlist"],
                "routing": rep["routing"],
                "best": {"tau": best[0], "gamma": best[1], "select_change": best[2]},
                "worst_select_change": max(x[2] for x in a),
                "chosen": None if ch is None else {"tau": ch["tau_frac"], "gamma": ch["gamma"]},
                "second_best_select_change": sorted(x[2] for x in a)[1],
                "arms": [{"tau": x[0], "gamma": x[1], "select_change": x[2]} for x in a],
                "best_tau_at_grid_edge": best[0] in (min(x[0] for x in a), max(x[0] for x in a)),
            }
        )
    md = [
        "# ivf-tune's 8 arms on the select slice (fit data only)",
        "",
        "Interpolated work at 0.95 recall on the select slice (3,000 fit queries never used to fit the "
        "biases), per arm, vs centroids on the same rows. These are the numbers `ivf_tune.fit` chose the arm "
        "from; no test query is involved. Grid: tau_frac {0.1, 0.2, 0.3, 0.5} x gamma {0.5, 1.0}.",
        "",
        "| Index | Routing | Best arm (tau, gamma) | Best | 2nd best | Worst | Best tau at grid edge |",
        "|---|---|---|---:|---:|---:|---|",
    ]
    for r in rows:
        b = r["best"]
        md.append(
            f"| {r['index']} | {r['routing']} | {b['tau']}, {b['gamma']} | {fmt_pct(b['select_change'])} "
            f"| {fmt_pct(r['second_best_select_change'])} | {fmt_pct(r['worst_select_change'])} "
            f"| {'yes' if r['best_tau_at_grid_edge'] else 'no'} |"
        )
    taus = [r["best"]["tau"] for r in rows]
    md += ["", "Best tau across indexes: " + ", ".join(f"{t}: {taus.count(t)}" for t in sorted(set(taus)))]
    write("arm-spread", {"rows": rows, "provenance": provenance(t0)}, md)


# ------------------------------------------------------------------------------------------------ ci
def ci_routing(counts: np.ndarray) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in DATASETS:
        per_seed: dict[float, dict[int, np.ndarray]] = {t: {} for t in TARGETS}
        points: dict[float, list[float]] = {t: [] for t in TARGETS}
        for seed in INDEX_SEEDS:
            s = np.load(CACHE / f"{tag(name, seed)}.sweep.npz")
            hc, wc, hv, wv = s["hits_centroids"], s["work_centroids"], s["hits_ivf_tune"], s["work_ivf_tune"]
            bc, bv = boot_curves(counts, hc, wc), boot_curves(counts, hv, wv)
            mc = (hc.mean(0) / K, wc.mean(0))
            mv = (hv.mean(0) / K, wv.mean(0))
            for t in TARGETS:
                per_seed[t][seed] = interp_rows(*bv, t) / interp_rows(*bc, t) - 1
                points[t].append(interp_at(*mv, t) / interp_at(*mc, t) - 1)
        out[name] = {
            f"{t:.2f}": {
                "change": float(np.mean(points[t])),
                "seeds": points[t],
                **two_level_ci(per_seed[t]),
                "t_interval_3_seeds": t_interval(points[t]),
            }
            for t in TARGETS
        }
        print(f"  routing {name} done", flush=True)
    return out


def load_stop(name: str, seed: int) -> tuple[dict[str, Any], dict[str, dict[str, np.ndarray]]]:
    f = STOP_DIR / f"v{STOP_VERSION}.{name}.seed{seed}.json"
    raw = json.loads(f.read_text())
    z = np.load(f.with_suffix(".npz"))
    boots = {
        f"{t:.2f}": {k.split(f"boot.{t:.2f}.", 1)[1]: z[k] for k in z.files if k.startswith(f"boot.{t:.2f}.")}
        for t in TARGETS
    }
    return raw, boots


def ci_stopping() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in DATASETS:
        loaded = {s: load_stop(name, s) for s in INDEX_SEEDS}
        block: dict[str, Any] = {}
        for t in TARGETS:
            key = f"{t:.2f}"
            methods = [m for m in loaded[INDEX_SEEDS[0]][1][key] if m != "fixed_centroids"]
            block[key] = {}
            for m in methods:
                pts = [loaded[s][0]["targets"][key][m]["change"] for s in INDEX_SEEDS]
                block[key][m] = {
                    "change": float(np.mean(pts)),
                    "seeds": pts,
                    **two_level_ci({s: loaded[s][1][key][m] for s in INDEX_SEEDS}),
                    "t_interval_3_seeds": t_interval(pts),
                }
        out[name] = block
    return out


def ci_shift(counts: np.ndarray) -> dict[str, Any]:
    out: dict[str, Any] = {}
    zs = {s: np.load(CACHE / f"{tag('t2i-1M', s)}.shift.npz") for s in INDEX_SEEDS}
    for t in TARGETS:
        per_seed, pts = {}, []
        for s, z in zs.items():
            hc, wc, hv, wv = z["hits_centroids"], z["work_centroids"], z["hits_ivf_tune"], z["work_ivf_tune"]
            per_seed[s] = interp_rows(*boot_curves(counts, hv, wv), t) / interp_rows(*boot_curves(counts, hc, wc), t) - 1
            pts.append(interp_at(hv.mean(0) / K, wv.mean(0), t) / interp_at(hc.mean(0) / K, wc.mean(0), t) - 1)
        out[f"{t:.2f}"] = {"change": float(np.mean(pts)), "seeds": pts, **two_level_ci(per_seed), "t_interval_3_seeds": t_interval(pts)}
    return out


def ci_all() -> None:
    import os

    t0, load0 = time.perf_counter(), os.getloadavg()
    counts = boot_counts(10_000)
    routing = ci_routing(counts)
    stopping = ci_stopping()
    shift = ci_shift(counts)
    md = [
        "# Two-level bootstrap intervals (index seed x test query)",
        "",
        "Each of 2,000 resamples draws 3 index seeds with replacement and one multinomial resample of the "
        "10,000 test queries (the same rows for every seed and method, as in the original paired bootstrap), "
        "then averages the seeds' work change. `query-only` is the old interval (seeds averaged first, so "
        "seed variance never enters). With 3 seeds the seed level is coarse: per-seed values are listed in "
        "the JSON, with a 3-seed t-interval as a check.",
        "",
        "## Table 1: ivf-tune routing vs centroids, work at equal recall",
        "",
        "| Dataset | Target | Change | Two-level 95% CI | Query-only CI | Seeds (min, max) |",
        "|---|---:|---:|---|---|---|",
    ]
    for name, rows in routing.items():
        for key, r in rows.items():
            lo, hi = r["ci95_two_level"]
            qlo, qhi = r["ci95_query_only"]
            md.append(
                f"| {name} | {key} | {fmt_pct(r['change'])} | [{fmt_pct(lo)}, {fmt_pct(hi)}] "
                f"| [{fmt_pct(qlo)}, {fmt_pct(qhi)}] | {fmt_pct(min(r['seeds']))}, {fmt_pct(max(r['seeds']))} |"
            )
    md += [
        "",
        "## Query shift (T2I, text-fitted biases on image queries)",
        "",
        "| Target | Change | Two-level 95% CI | Query-only CI |",
        "|---:|---:|---|---|",
    ]
    for key, r in shift.items():
        md.append(
            f"| {key} | {fmt_pct(r['change'])} | [{fmt_pct(r['ci95_two_level'][0])}, {fmt_pct(r['ci95_two_level'][1])}] "
            f"| [{fmt_pct(r['ci95_query_only'][0])}, {fmt_pct(r['ci95_query_only'][1])}] |"
        )
    show = ("patience_centroids", "patience_ivf_tune", "patience_centroids_tuned", "patience_ivf_tune_tuned", "oracle_centroids")
    md += [
        "",
        "## Stopping rules vs fixed nprobe (centroid order), two-level CI",
        "",
        "Equal-recall rows are read at exactly the target; `_tuned` rows are the deployable check-slice-tuned "
        "rules at their achieved recall (see deployable-at-achieved.md for the like-for-like reading).",
        "",
        "| Dataset | Target | " + " | ".join(show) + " |",
        "|---|---:|" + "---|" * len(show),
    ]
    for name, blk in stopping.items():
        for key, b in blk.items():
            md.append(
                f"| {name} | {key} | "
                + " | ".join(cell(b[m]["change"], *b[m]["ci95_two_level"]) for m in show)
                + " |"
            )
    payload = {
        "method": "two-level bootstrap: B=2000, seeds resampled with replacement (rng seed 1), query "
        "resample = summarize.boot_counts(10000, seed=0), shared across seeds and methods",
        "routing": routing,
        "shift": shift,
        "stopping": stopping,
        "provenance": provenance(t0, {"inputs": f"cache sweeps, shift npz, stopping v{STOP_VERSION}"}, load0),
    }
    write("ci-two-level", payload, md)


# ---------------------------------------------------------------------------------------- deployable
def deployable() -> None:
    import os

    t0, load0 = time.perf_counter(), os.getloadavg()
    counts = boot_counts(10_000)
    per: dict[str, Any] = {}
    checks: list[float] = []
    for name in DATASETS:
        per[name] = {}
        for seed in INDEX_SEEDS:
            raw, boots = load_stop(name, seed)
            s = np.load(CACHE / f"{tag(name, seed)}.sweep.npz")
            hc, wc, hv, wv = s["hits_centroids"], s["work_centroids"], s["hits_ivf_tune"], s["work_ivf_tune"]
            bc, bv = boot_curves(counts, hc, wc), boot_curves(counts, hv, wv)
            mc, mv = (hc.mean(0) / K, wc.mean(0)), (hv.mean(0) / K, wv.mean(0))
            for t in TARGETS:
                key = f"{t:.2f}"
                fixed_boot_t = interp_rows(*bc, t)
                # identity check: the cached ivf-tune bootstrap must be reproduced by these counts
                rec_fv = interp_rows(*bv, t) / fixed_boot_t - 1
                checks.append(float(np.abs(rec_fv - boots[key]["fixed_ivf_tune"]).max()))
                for m in TUNED:
                    e = raw["targets"][key][m]
                    r, w = float(e["recall"]), float(e["work"])
                    boot_w = (boots[key][m].astype(np.float64) + 1) * fixed_boot_t  # method's resampled mean work
                    fc, fv = interp_at(*mc, r), interp_at(*mv, r)
                    entry = {
                        "recall": r,
                        "work": w,
                        "change_vs_fixed_at_target": float(e["change"]),
                        "fixed_centroids_at_achieved": fc,
                        "fixed_ivf_tune_at_achieved": fv,
                        "change_vs_fixed_centroids_at_achieved": w / fc - 1,
                        "change_vs_fixed_ivf_tune_at_achieved": w / fv - 1,
                        "boot_vs_c": boot_w / interp_rows(*bc, r) - 1,
                        "boot_vs_v": boot_w / interp_rows(*bv, r) - 1,
                        "boot_mean_work_vs_point": float(np.nanmean(boot_w) / w - 1),
                    }
                    per[name].setdefault(key, {}).setdefault(m, {})[seed] = entry
    assert max(checks) < 1e-4, f"bootstrap counts do not reproduce the cached resamples: {max(checks)}"

    agg: dict[str, Any] = {}
    md = [
        "# Deployable stopping rules at the recall they reached",
        "",
        "Each rule's parameter is tuned per target on ivf-tune's check slice (fit queries), then run once on "
        "the test queries. It reaches a test recall r near the target. Here its mean work is compared with fixed "
        "nprobe interpolated to exactly r along the same index's sweep, centroid order and ivf-tune order. "
        "Mean over index seeds 0-2. CI: two-level bootstrap (seed x query); the rule's resampled work comes "
        "from the cached v8 resamples, but its recall is held at the full-sample r (the per-query stops were "
        "not cached), so the interval covers work noise only.",
        "",
        "| Dataset | Target | Rule | Achieved recall | vs fixed@target (old) | vs fixed cent. @achieved | vs fixed ivf-tune @achieved |",
        "|---|---:|---|---:|---:|---|---|",
    ]
    losses: list[str] = []
    for name in DATASETS:
        agg[name] = {}
        for t in TARGETS:
            key = f"{t:.2f}"
            agg[name][key] = {}
            for m in TUNED:
                ent = per[name][key][m]
                pc = [ent[s]["change_vs_fixed_centroids_at_achieved"] for s in INDEX_SEEDS]
                pv = [ent[s]["change_vs_fixed_ivf_tune_at_achieved"] for s in INDEX_SEEDS]
                a = {
                    "recall": float(np.mean([ent[s]["recall"] for s in INDEX_SEEDS])),
                    "change_vs_fixed_at_target": float(np.mean([ent[s]["change_vs_fixed_at_target"] for s in INDEX_SEEDS])),
                    "vs_fixed_centroids_at_achieved": float(np.mean(pc)),
                    "vs_fixed_ivf_tune_at_achieved": float(np.mean(pv)),
                    "seeds_vs_c": pc,
                    "seeds_vs_v": pv,
                    "ci95_vs_c": two_level_ci({s: ent[s]["boot_vs_c"] for s in INDEX_SEEDS})["ci95_two_level"],
                    "ci95_vs_v": two_level_ci({s: ent[s]["boot_vs_v"] for s in INDEX_SEEDS})["ci95_two_level"],
                }
                agg[name][key][m] = a
                if m.startswith("patience") and a["vs_fixed_centroids_at_achieved"] > 0:
                    losses.append(f"{name} {key} {m}")
                md.append(
                    f"| {name} | {key} | {m.replace('_tuned', '')} | {a['recall']:.3f} | {fmt_pct(a['change_vs_fixed_at_target'])} "
                    f"| {cell(a['vs_fixed_centroids_at_achieved'], *a['ci95_vs_c'])} "
                    f"| {cell(a['vs_fixed_ivf_tune_at_achieved'], *a['ci95_vs_v'])} |"
                )

    def rng_of(m: str, field: str) -> list[float]:
        v = [agg[n][f"{t:.2f}"][m][field] for n in DATASETS for t in TARGETS]
        return [float(min(v)), float(max(v))]

    summary = {
        m: {
            "vs_fixed_centroids_at_achieved_range": rng_of(m, "vs_fixed_centroids_at_achieved"),
            "vs_fixed_at_target_range_old": rng_of(m, "change_vs_fixed_at_target"),
        }
        for m in TUNED
    }
    summary["patience_cells_worse_than_fixed_at_achieved"] = losses
    md += ["", "## Ranges over 7 datasets x 3 targets (savings are negative)", ""]
    for m in TUNED:
        a, b = summary[m]["vs_fixed_centroids_at_achieved_range"], summary[m]["vs_fixed_at_target_range_old"]
        md.append(f"- {m}: {fmt_pct(a[0])} to {fmt_pct(a[1])} at achieved recall (old reading vs fixed@target: {fmt_pct(b[0])} to {fmt_pct(b[1])})")
    md.append(f"- Patience cells worse than fixed nprobe at equal achieved recall: {losses or 'none'}")
    for name in DATASETS:
        for key in per[name]:
            for m in per[name][key]:
                for s in per[name][key][m]:
                    per[name][key][m][s] = {k: v for k, v in per[name][key][m][s].items() if not k.startswith("boot_vs")}
    payload = {
        "per_seed": per,
        "mean": agg,
        "summary": summary,
        "bootstrap_identity_check_max_abs": max(checks),
        "provenance": provenance(t0, {"inputs": f"stopping v{STOP_VERSION} caches + sweeps"}, load0),
    }
    write("deployable-at-achieved", payload, md)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("adopt", "arms", "ci", "deployable"))
    a = ap.parse_args()
    {"adopt": adopt, "arms": arms, "ci": ci_all, "deployable": deployable}[a.action]()


if __name__ == "__main__":
    main()
