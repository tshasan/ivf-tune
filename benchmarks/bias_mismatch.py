"""Marginal-mismatch diagnostic: does ||m|| at b=0 predict where ivf-tune's bias helps?

m_c = (mean soft routing mass on list c, at the fit's temperature) - (list c's share of the fit queries'
true top-k neighbours). The fit's gradient at b = 0 (gamma = 0) is m / tau. Uses cached indexes and cached
fit-query truth only; nothing is rebuilt or refitted. Writes results/bias-mismatch.{json,md}.
"""

from __future__ import annotations

import json
import resource
import time

import faiss
import numpy as np
from common import CACHE, DATASETS, INDEX_SEEDS, RESULTS, load, provenance

import ivf_tune
from ivf_tune._fit import candidates

TAUS = (0.1, 0.2, 0.5)  # tau_frac values among the default arms


def spearman(a, b):
    """Spearman rho (average ranks) and an exact two-sided permutation p-value (n = 7)."""
    import itertools  # noqa: PLC0415

    def rk(x):
        x = np.asarray(x, float)
        return np.array([(x < v).sum() + ((x == v).sum() + 1) / 2 for v in x])

    ra, rb = rk(a), rk(b)
    rho = float(np.corrcoef(ra, rb)[0, 1]) if ra.std() > 0 and rb.std() > 0 else float("nan")
    perms = [abs(np.corrcoef(ra, np.array(p))[0, 1]) for p in itertools.permutations(rb)]
    return rho, float(np.mean(np.array(perms) >= abs(rho) - 1e-12))


def main() -> None:
    t0 = time.perf_counter()
    faiss.omp_set_num_threads(12)
    out: dict = {"datasets": {}}
    for name in DATASETS:
        _, fit_q, _, _ = load(name)
        fit_truth = np.load(CACHE / f"{name}.truth.npz")["fit"]
        res = json.load(open(RESULTS / f"{name}.json"))
        gain = res["work"]["seeds_mean"]["0.95"]["change"]
        rows = []
        for seed in INDEX_SEEDS:
            t = f"{name}.seed{seed}"
            meta = json.load(open(CACHE / f"{t}.meta.json"))
            rep = meta["report"]
            best = min(a["select_work_interp"] for a in rep["arms"])
            arm_gain = best / rep["centroids_select_work_interp"] - 1  # best arm on selection queries
            index = faiss.read_index(str(CACHE / f"{t}.index"))
            backend = ivf_tune.as_backend(index)
            part = backend.partition
            labels = backend.owners(fit_truth)
            c = candidates(part, fit_q, labels)
            n, nlist = len(c.lists), part.nlist
            flat = c.lists.ravel()
            nu = np.bincount(flat, weights=c.target.ravel(), minlength=nlist) / n  # sums to 1
            row = {"seed": seed, "routing": meta["routing"], "arm_selection_gain": arm_gain, "spread": c.spread}
            # hard assignment: top-1 centroid by score (candidates are sorted by list id, so use argmax of raw)
            top1 = c.lists[np.arange(n), np.argmax(c.raw, axis=1)]
            p0 = np.bincount(top1, minlength=nlist) / n
            mh = p0 - nu
            row["hard"] = {"tv": float(0.5 * np.abs(mh).sum()), "l2": float(np.linalg.norm(mh))}
            row["soft"] = {}
            for tf in TAUS:
                tau = np.float32(tf * c.spread)
                z = c.raw / tau
                z -= z.max(axis=1, keepdims=True)
                np.exp(z, out=z)
                z /= z.sum(axis=1, keepdims=True)
                p = np.bincount(flat, weights=z.ravel(), minlength=nlist) / n
                m = p - nu
                row["soft"][str(tf)] = {"tv": float(0.5 * np.abs(m).sum()), "l2": float(np.linalg.norm(m)),
                                        "l2_rel": float(np.linalg.norm(m) / np.linalg.norm(nu))}
            rows.append(row)
            del index
        out["datasets"][name] = {"gain_095": gain, "kept": sum(r["routing"] == "biases" for r in rows), "seeds": rows}
        print(name, gain, flush=True)

    def avg(name, f):
        return float(np.mean([f(r) for r in out["datasets"][name]["seeds"]]))

    names = list(DATASETS)
    gains = [-out["datasets"][n]["gain_095"] for n in names]  # positive = work saved
    arm_gains = [-avg(n, lambda r: r["arm_selection_gain"]) for n in names]
    variants = {"hard_tv": lambda r: r["hard"]["tv"], "hard_l2": lambda r: r["hard"]["l2"]}
    for tf in TAUS:
        variants[f"soft{tf}_tv"] = lambda r, tf=tf: r["soft"][str(tf)]["tv"]
        variants[f"soft{tf}_l2"] = lambda r, tf=tf: r["soft"][str(tf)]["l2"]
        variants[f"soft{tf}_l2rel"] = lambda r, tf=tf: r["soft"][str(tf)]["l2_rel"]
    out["variants"] = {}
    for v, f in variants.items():
        vals = [avg(n, f) for n in names]
        out["variants"][v] = {"values": dict(zip(names, vals)),
                              "spearman_vs_deployed_gain": spearman(vals, gains),
                              "spearman_vs_best_arm_selection_gain": spearman(vals, arm_gains)}
    out["best_arm_selection_gain"] = dict(zip(names, arm_gains))
    out["provenance"] = provenance(t0)
    out["wall_seconds"] = time.perf_counter() - t0
    out["peak_ram_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    (RESULTS / "bias-mismatch.json").write_text(json.dumps(out, indent=1))

    L = ["| Dataset | kept | gain@0.95 | best-arm sel. gain | " + " | ".join(variants) + " |",
         "|" + "---|" * (4 + len(variants))]
    for n in names:
        d = out["datasets"][n]
        L.append(f"| {n} | {d['kept']}/3 | {-d['gain_095']*100:.1f}% | {arm_gains[names.index(n)]*100:.1f}% | "
                 + " | ".join(f"{out['variants'][v]['values'][n]:.4f}" for v in variants) + " |")
    L += ["", "Spearman rho (p) of ||m|| vs deployed gain / vs best-arm selection gain:", ""]
    for v in variants:
        a, b = out["variants"][v]["spearman_vs_deployed_gain"], out["variants"][v]["spearman_vs_best_arm_selection_gain"]
        L.append(f"- {v}: {a[0]:+.2f} (p={a[1]:.3f}) / {b[0]:+.2f} (p={b[1]:.3f})")
    L += ["", f"wall {out['wall_seconds']:.0f}s, peak RAM {out['peak_ram_mb']:.0f} MB"]
    (RESULTS / "bias-mismatch.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
