"""The paper's constructed instances, loaded into real Faiss IndexIVFFlat indexes.

Each instance fixes the lists and the quantizer (no training): the quantizer holds the router's
representatives and every point is added to its theorem list with add_core. Faiss then searches in
float32 as it would any index. Reported per instance: the probes Faiss needs to return the true
nearest neighbour (recall@1) under each router, and the work k + vectors scanned, against the theorem.

  cosine      Theorem cosine gap, k-query version in R^{2k} and one-query version in R^{k^2+k+1}
  planar      Theorem planar gap (exact coordinates from checks/check_ivf_gap.py of the paper repo,
              rounded to float32 once), mean router vs rerouted representatives
  certainty   Theorem price of certainty at q = 0: Faiss at nprobe 1, the exact ball stop on Faiss's
              own results, and the adversarial twins that make every early stop wrong

Single core, a few seconds: uv run --group bench python benchmarks/hard_instances.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from fractions import Fraction
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
import faiss  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS, provenance  # noqa: E402
from summarize import rounded  # noqa: E402

faiss.omp_set_num_threads(1)


def build(reps: np.ndarray, lists: list[np.ndarray], metric: str) -> Any:
    """IndexIVFFlat whose quantizer holds `reps` and whose list j holds exactly lists[j]."""
    k, d = reps.shape
    fm = faiss.METRIC_INNER_PRODUCT if metric == "ip" else faiss.METRIC_L2
    quant = faiss.IndexFlatIP(d) if metric == "ip" else faiss.IndexFlatL2(d)
    quant.add(np.ascontiguousarray(reps, dtype=np.float32))
    index = faiss.IndexIVFFlat(quant, d, k, fm)
    index.is_trained = True
    x = np.ascontiguousarray(np.vstack(lists), dtype=np.float32)
    assign = np.concatenate([np.full(len(row), j, dtype=np.int64) for j, row in enumerate(lists)])
    ids = np.arange(len(x), dtype=np.int64)
    index.add_core(len(x), faiss.swig_ptr(x), faiss.swig_ptr(ids), faiss.swig_ptr(assign))
    assert index.ntotal == len(x)
    return index


def probes_needed(index: Any, q: np.ndarray, answer: int) -> tuple[int | None, list[int]]:
    """Smallest nprobe at which Faiss's top-1 is `answer` (None if never), and top-1 per nprobe."""
    tops = []
    for p in range(1, index.nlist + 1):
        params = faiss.SearchParametersIVF()
        params.nprobe = p
        tops.append(int(index.search(np.ascontiguousarray(q[None], dtype=np.float32), 1, params=params)[1][0, 0]))
    ok = [p for p, t in enumerate(tops, 1) if t == answer]
    # recall@1 must hold from the first success on: a later list cannot hide the answer again
    first = ok[0] if ok and all(t == answer for t in tops[ok[0] - 1 :]) else None
    return first, tops


def work(index: Any, q: np.ndarray, p: int) -> int:
    """nlist + vectors in the first p lists of q's routing order."""
    lists = index.quantizer.search(np.ascontiguousarray(q[None], dtype=np.float32), p)[1][0]
    return index.nlist + int(sum(index.invlists.list_size(int(c)) for c in lists))


# ------------------------------------------------------------------------------------------ cosine
def cosine_k_queries(k: int) -> dict[str, Any]:
    d = 2 * k
    E, F = np.eye(d)[:k], np.eye(d)[k:]
    rows, tips = [], []
    for i in range(k):
        tip = (np.sqrt(3) * E[i] + F[i]) / 2
        s = (np.arange(k - 1) + 1) / (100 * k**3)
        ordinary = np.sqrt(1 - s[:, None] ** 2) * E[i] - s[:, None] * F[i]
        rows.append(np.vstack([tip, ordinary]))
        tips.append(tip)
    means = np.array([r.sum(0) / np.linalg.norm(r.sum(0)) for r in rows])
    by_mean, by_tip = build(means, rows, "ip"), build(np.array(tips), rows, "ip")
    out = []
    for i in range(k):
        q = (-E[i] + 3 * F[i]) / np.sqrt(10)
        answer = i * k  # the tip is slot 0 of row i
        pm, _ = probes_needed(by_mean, q, answer)
        pt, _ = probes_needed(by_tip, q, answer)
        out.append({"query": i, "probes_mean_router": pm, "probes_tip_router": pt,
                    "work_mean": work(by_mean, q, pm) if pm else None, "work_tip": work(by_tip, q, pt) if pt else None})
    wm = sum(o["work_mean"] or 0 for o in out)
    wt = sum(o["work_tip"] or 0 for o in out)
    return {
        "k": k, "dim": d, "n": k * k,
        "queries": out,
        "all_mean_router_last": all(o["probes_mean_router"] == k for o in out),
        "all_tip_router_first": all(o["probes_tip_router"] == 1 for o in out),
        "work_ratio_faiss": wm / wt if wt else None,
        "work_ratio_theorem": (k + 1) / 2,
    }


def cosine_one_query(k: int, t: float = 1e-3) -> dict[str, Any]:
    d = k * k + k + 1
    basis = np.eye(d)
    q, e, b = basis[0], basis[1 : k + 1], basis[k + 1 :]
    a = [e[0]] + [0.4 * q + np.sqrt(21) / 5 * e[i] for i in range(1, k)]
    z = 0.5 * q + np.sqrt(3) / 2 * e[0]
    rows = []
    for i in range(k):
        docs = []
        for slot in range(k):
            if i == 0 and slot == 0:
                docs.append(z)
                continue
            p = i * k + slot
            docs.append(((1 - t * t) * a[i] + 2 * t * b[p]) / (1 + t * t))
        rows.append(np.array(docs))
    means = np.array([r.sum(0) / np.linalg.norm(r.sum(0)) for r in rows])
    reps_tip = means.copy()
    reps_tip[0] = z
    by_mean, by_tip = build(means, rows, "ip"), build(reps_tip, rows, "ip")
    pm, _ = probes_needed(by_mean, q, 0)
    pt, _ = probes_needed(by_tip, q, 0)
    return {
        "k": k, "dim": d, "n": k * k, "perturbation_t": t,
        "probes_mean_router": pm, "probes_tip_router": pt,
        "work_mean": work(by_mean, q, pm) if pm else None, "work_tip": work(by_tip, q, pt) if pt else None,
        "work_ratio_theorem": (k + 1) / 2,
    }


# ------------------------------------------------------------------------------------------ planar
def planar(k: int) -> dict[str, Any]:
    sys.path.insert(0, str(PAPER_CHECKS))
    from check_ivf_gap import mean, planar_layouts  # exact rational construction of the paper

    original, _swapped, rerouted, queries, scale = planar_layouts(k)

    def f(point: tuple[Fraction, ...]) -> list[float]:
        return [float(c / scale) for c in point]

    rows = [np.array([f(p) for p in row]) for row in original]
    pos = {p: (j, s) for j, row in enumerate(original) for s, p in enumerate(row)}
    means = np.array([f(mean(row)) for row in original])
    rer = np.array([f(p) for p in rerouted])
    by_mean, by_rer = build(means, rows, "l2"), build(rer, rows, "l2")
    out = []
    for qi, (q, answer) in enumerate(queries):
        qv = np.array(f(q))
        j, s = pos[answer]
        aid = j * k + s
        pm, tops_m = probes_needed(by_mean, qv, aid)
        pr, _ = probes_needed(by_rer, qv, aid)
        # float64 reference on the same rounded inputs: exact mean-router rank of the answer list
        d64 = ((means - qv) ** 2).sum(1)
        rank64 = int((d64 < d64[j]).sum()) + 1
        out.append({"query": qi, "probes_mean_router_faiss": pm, "probes_rerouted_faiss": pr,
                    "faiss_top1_at_full_probe_correct": tops_m[-1] == aid, "float64_mean_rank": rank64})
    return {
        "k": k, "n": k * k, "queries": len(queries),
        "theorem_mean_probes": k // 2 + 1,
        "per_query": out,
        "faiss_mean_router_matches_theorem": sum(o["probes_mean_router_faiss"] == k // 2 + 1 for o in out),
        "faiss_rerouted_one_probe": sum(o["probes_rerouted_faiss"] == 1 for o in out),
        "faiss_full_probe_correct": sum(o["faiss_top1_at_full_probe_correct"] for o in out),
        "float64_rank_matches_theorem": sum(o["float64_mean_rank"] == k // 2 + 1 for o in out),
        "work_ratio_theorem": 1 + k / 4,
    }


# --------------------------------------------------------------------------------------- certainty
def certainty_lists(k: int, twin: int | None = None) -> tuple[np.ndarray, list[np.ndarray]]:
    e = np.eye(k)
    u = e[0]
    cents = np.array([np.zeros(k)] + [2 * e[j] for j in range(1, k)])
    rho0 = sum(11 / 10 + s / (100 * k) for s in range(1, k))
    lists = [np.array([-rho0 * u] + [(11 / 10 + t / (100 * k)) * u for t in range(1, k)])]
    for j in range(1, k):
        if j == twin:
            pts = [1.01 * e[j], 3.01 * e[j]]
            pts += [(2 - 0.02 / (k - 2)) * e[j] + (t - (k + 1) / 2) / (100 * k) * u for t in range(2, k)]
        else:
            pts = [3.01 * e[j]] + [(2 - 101 / (100 * (k - 1))) * e[j] + (t - k / 2) / (100 * k) * u for t in range(1, k)]
        lists.append(np.array(pts))
    return cents, lists


def certainty(k: int) -> dict[str, Any]:
    cents, lists = certainty_lists(k)
    radii = [float(np.linalg.norm(r - c, axis=1).max()) for r, c in zip(lists, cents, strict=True)]
    means_ok = max(float(np.abs(r.mean(0) - c).max()) for r, c in zip(lists, cents, strict=True))
    index = build(cents, lists, "l2")
    q = np.zeros(k)
    answer = 1  # (11/10 + 1/(100k)) e_0, slot 1 of list 0
    p_oracle, _ = probes_needed(index, q, answer)
    # exact ball stop on Faiss's results: open lists in routing order, stop once every unopened list's
    # lower bound max(0, |q - c_j| - rho_j) exceeds the best distance found
    order = index.quantizer.search(np.ascontiguousarray(q[None], dtype=np.float32), k)[1][0]
    opened = 0
    for p in range(1, k + 1):
        params = faiss.SearchParametersIVF()
        params.nprobe = p
        dist = float(np.sqrt(index.search(np.ascontiguousarray(q[None], dtype=np.float32), 1, params=params)[0][0, 0]))
        rest = [max(0.0, float(np.linalg.norm(q - cents[c])) - radii[c]) for c in order[p:]]
        opened = p
        if all(lb > dist for lb in rest):
            break
    twins = []
    for j in range(1, k):
        tc, tl = certainty_lists(k, twin=j)
        t_radii = [float(np.linalg.norm(r - c, axis=1).max()) for r, c in zip(tl, tc, strict=True)]
        t_means = max(float(np.abs(r.mean(0) - c).max()) for r, c in zip(tl, tc, strict=True))
        ti = build(tc, tl, "l2")
        t_answer = j * k  # 1.01 e_j is slot 0 of list j
        pt, tops = probes_needed(ti, q, t_answer)
        t_order = [int(c) for c in ti.quantizer.search(np.ascontiguousarray(q[None], dtype=np.float32), k)[1][0]]
        twins.append({
            "list": j,
            "metadata_unchanged": bool(t_means < 1e-6 and np.allclose(t_radii, radii, atol=1e-6)),
            "probes_needed": pt,
            "rank_of_list_j": t_order.index(j) + 1,
            "faiss_top1_at_nprobe1_wrong": tops[0] != t_answer,
        })
    return {
        "k": k, "n": k * k,
        "means_exact_max_err": means_ok, "radii": radii,
        "oracle_probes_faiss": p_oracle, "oracle_work": work(index, q, p_oracle) if p_oracle else None,
        "ball_stop_opened_lists": opened, "ball_stop_work": work(index, q, opened),
        "theorem_oracle_work": 2 * k, "theorem_exact_work": k + k * k,
        "twins": twins,
        "every_twin_needs_its_list": all(t["metadata_unchanged"] and t["probes_needed"] == t["rank_of_list_j"] for t in twins),
        "max_twin_rank": max(t["rank_of_list_j"] for t in twins),
        "work_ratio_theorem": (k + 1) / 2,
    }


PAPER_CHECKS = Path(os.environ.get("CENTROID_GAP_CHECKS", Path(__file__).resolve().parents[2] / "centroid-gap" / "checks"))


def main() -> None:
    t0 = time.perf_counter()
    res: dict[str, Any] = {
        "cosine_k_queries": [cosine_k_queries(k) for k in (4, 8, 16)],
        "cosine_one_query": [cosine_one_query(k) for k in (4, 8, 16)],
        "certainty": [certainty(k) for k in (3, 4, 8, 16)],
    }
    if (PAPER_CHECKS / "check_ivf_gap.py").exists():
        res["planar"] = [planar(k) for k in (4, 8, 16, 64)]
    res["provenance"] = provenance(t0)
    (RESULTS / "hard-instances.json").write_text(json.dumps(rounded(res), indent=1) + "\n")
    md = [
        "# The constructed instances on real Faiss",
        "",
        "IndexIVFFlat with a fixed quantizer (the router's representatives) and the theorem's lists added "
        "verbatim (add_core); float32 search, top-1. Probes = smallest nprobe from which Faiss returns the "
        "true nearest neighbour. Work = k + vectors scanned.",
        "",
        "## Cosine gap, k queries in R^2k (inner product)",
        "",
        "| k | N | Mean router: probes (all queries) | Tip router: probes | Work ratio Faiss | Theorem |",
        "|---:|---:|---|---|---:|---:|",
    ]
    for r in res["cosine_k_queries"]:
        pm = sorted({o["probes_mean_router"] for o in r["queries"]}, key=lambda x: (x is None, x))
        pt = sorted({o["probes_tip_router"] for o in r["queries"]}, key=lambda x: (x is None, x))
        md.append(f"| {r['k']} | {r['n']} | {pm} | {pt} | {r['work_ratio_faiss']:.2f} | {r['work_ratio_theorem']:.2f} |")
    md += ["", "## Cosine gap, one query in R^(k^2+k+1)", "", "| k | dim | Mean router probes | Tip router probes | Work mean / tip | Theorem ratio |", "|---:|---:|---:|---:|---|---:|"]
    for r in res["cosine_one_query"]:
        md.append(f"| {r['k']} | {r['dim']} | {r['probes_mean_router']} | {r['probes_tip_router']} | {r['work_mean']} / {r['work_tip']} | {r['work_ratio_theorem']:.2f} |")
    if "planar" in res:
        md += [
            "",
            "## Planar gap (L2), coordinates rounded once to float32",
            "",
            "| k | N | Queries | Faiss mean router at theorem's s+1 | Faiss rerouted at 1 probe | Faiss correct at full probe | float64 mean-router rank = s+1 |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in res["planar"]:
            md.append(f"| {r['k']} | {r['n']} | {r['queries']} | {r['faiss_mean_router_matches_theorem']} | {r['faiss_rerouted_one_probe']} | {r['faiss_full_probe_correct']} | {r['float64_rank_matches_theorem']} |")
    md += [
        "",
        "## Price of certainty at q = 0 (L2)",
        "",
        "| k | N | Oracle: probes, work | Exact ball stop on Faiss results: lists, work | Theorem oracle / exact work | Twins: metadata unchanged and answer only in list j |",
        "|---:|---:|---|---|---|---|",
    ]
    for r in res["certainty"]:
        md.append(
            f"| {r['k']} | {r['n']} | {r['oracle_probes_faiss']}, {r['oracle_work']} | {r['ball_stop_opened_lists']}, {r['ball_stop_work']} "
            f"| {r['theorem_oracle_work']} / {r['theorem_exact_work']} | {'all ' + str(len(r['twins'])) if r['every_twin_needs_its_list'] else 'NO'} |"
        )
    (RESULTS / "hard-instances.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
