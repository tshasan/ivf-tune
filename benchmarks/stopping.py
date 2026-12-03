"""Per-query stopping rules on the cached IVF indexes: results/stopping.json and stopping.md.

All rules are evaluated at k = 10 on exactly the indexes, routed orders and test sweeps that
prepare.py cached.  Targets are recall@10 = 0.90 / 0.95 / 0.99.  Work is the same cost model as the
rest of the benchmark: nlist (coarse scan) + the number of vectors in the opened lists.

Methods
-------
fixed           : one nprobe for every query; work interpolated along the full mean-recall sweep.
budget oracle   : per-query probe count from the lower convex hull of (recall, work), solved with a
                  Lagrangian bisection on lambda so mean test recall equals the target.
exact safe stop : beta = 1.0, guaranteed recall@10 = 1.  Two variants: prefix (open lists in order
                  until no remaining list can beat the running 10th score) and skipping (never open
                  a list that is already provably irrelevant).  See the note below.
relaxed ball    : the same radius rule with beta tuned on a disjoint validation slice of fit_q.
patience        : stop after `pat` consecutive lists leave the running top-10 unchanged; `pat` is
                  tuned on the validation slice, for both probe orders.
norm-gap        : keep every list whose coarse score is within tau * (s_0 - s_31) of the best
                  coarse score; tau tuned on the validation slice.

Exact safe stop without scanning every list
-------------------------------------------
For a valid per-list lower bound on distance, LB(q, j) <= dist(q, C_j), the prefix safe rule stops
after p lists iff min_{unopened j} LB(q, j) > kth_p, where kth_p is the running 10th distance.
Let true_kth be the true 10th-neighbour distance of q.  Because kth_p >= true_kth always, a list with
LB > true_kth is prunable at *every* step and a list with LB <= true_kth is prunable at *no* step.
Moreover every list containing a true top-10 point has LB <= that point's distance <= true_kth, so
after the last list with LB <= true_kth is opened the running kth is exactly true_kth and every
remaining list has LB > true_kth.  Therefore

    prefix p_safe   = 1 + max{ rank(j) : LB(q, j) <= true_kth }

exactly, with no list scan and recall exactly 1.  The lists with LB <= true_kth are also the ones the
online skipping rule can never prune; it may additionally open a list with LB > true_kth if the
running kth has not yet fallen below that list's bound, so its work is simulated exactly from the
running kth sequence (and is at most the prefix work).  We compute the per-list exact max radius
(ball bound), and for L2 also the exact all-Voronoi-bisector bound; for unit-norm inner-product data
we compute the exact spherical-cap half-angle.  The result is verified on a random subset by actually
scanning every opened list and comparing with the cached ground truth.

Statistics are a paired bootstrap over the 10,000 test queries: 2,000 multinomial resamples drawn
once per dataset with summarize.boot_counts(n, seed=0), applied to every method and index seed, then
averaged across the three index seeds before taking the 2.5 / 97.5 percentiles.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

# Threads per worker process; main() runs 12 // THREADS (dataset, seed) jobs at once.  Set before
# importing numpy/faiss so spawned workers inherit it.
THREADS = int(os.environ.get("STOPPING_THREADS", "3"))
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = str(THREADS)

import h5py  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

import faiss  # noqa: E402

faiss.omp_set_num_threads(THREADS)

from common import (  # noqa: E402
    CACHE,
    DATA,
    DATASETS,
    FBIN,
    HOLDOUT,
    INDEX_SEEDS,
    NLIST,
    RESULTS,
    SPLIT_SEED,
    TARGETS,
    TEST_QUERIES,
    K,
    _disjoint,
    fbin,
    i8bin,
    interp_at,
    interp_rows,
    tag,
)
from summarize import boot_counts, ci  # noqa: E402

import ivf_tune  # noqa: E402

BOOT = 2000
# Tuned rules are tuned on ivf_tune's own *check* slice of fit_q: the rows ivf_tune.fit neither fits
# the biases on nor uses to pick the arm (api._split with fit()'s defaults and seed = index seed).
# The old slice, fit_q[:5000], overlapped the bias-fitting rows.
FIT_HOLDOUT, FIT_MAX = 6000, 50_000
EXTRA_PROBES = 128  # patience/relaxed-ball scan head-room above the 0.99 fixed nprobe
CACHE_DIR = CACHE / "stopping"  # durable: /tmp is wiped on reboot
CACHE_VERSION = 8
TUNED = ("relaxed_ball", "patience_centroids", "patience_ivf_tune", "gap_centroids")
METHODS = (
    "fixed_centroids",
    "fixed_ivf_tune",
    "oracle_centroids",
    "oracle_ivf_tune",
    "safe_ball_prefix",
    "safe_ball_skip",
    "safe_strong_prefix",
    "safe_strong_skip",
    # read at exactly the target test recall along each rule's parameter curve (as fixed nprobe is)
    *TUNED,
    # deployable: parameter tuned on the check slice, test recall as achieved
    *(f"{m}_tuned" for m in TUNED),
)


# --------------------------------------------------------------------------------------------- queries
def load_queries(name: str) -> tuple[np.ndarray, np.ndarray, str]:
    """(fit_q, test, metric) identical to common.load, without reading the base vectors."""
    if name in FBIN:
        stem, metric = FBIN[name]
        test = fbin(DATA / f"{stem}-query.fbin", TEST_QUERIES)
        fit_q = _disjoint(fbin(DATA / f"{stem}-learn.fbin", HOLDOUT), test)
        return fit_q, test, metric
    if name == "spacev-1M":
        queries = i8bin(DATA / "spacev-query.i8bin", 29_316)
        order = np.random.default_rng(SPLIT_SEED).permutation(len(queries))
        test = np.ascontiguousarray(queries[order[:TEST_QUERIES]])
        fit_q = _disjoint(queries[order[TEST_QUERIES:]], test)
        return fit_q, test, "l2"
    with h5py.File(DATA / f"{name}.hdf5", "r") as f:
        train = np.ascontiguousarray(f["train"][:], dtype=np.float32)
        test = np.ascontiguousarray(f["test"][:], dtype=np.float32)
        distance = f.attrs["distance"]
    metric = "l2"
    if distance == "angular":
        for a in (train, test):
            a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
        metric = "ip"
    held = np.zeros(len(train), dtype=bool)
    held[np.random.default_rng(SPLIT_SEED).choice(len(train), HOLDOUT, replace=False)] = True
    return np.ascontiguousarray(train[held]), test, metric


# ---------------------------------------------------------------------------------------- list access
def codes_view(inv: Any, c: int, d: int) -> np.ndarray:
    """Read-only (n, d) float32 view of list c's raw flat codes inside the Faiss inverted lists."""
    n = inv.list_size(c)
    ptr = inv.get_codes(c)
    return faiss.rev_swig_ptr(ptr, n * d * 4).view(np.float32).reshape(n, d)


def ids_view(inv: Any, c: int) -> np.ndarray:
    n = inv.list_size(c)
    return faiss.rev_swig_ptr(inv.get_ids(c), n)


def order_from_scores(scores: np.ndarray, block: int = 2048) -> np.ndarray:
    """Stable descending argsort per row, in the same blocks prepare.coverage_sweep used."""
    n, nlist = scores.shape
    out = np.empty((n, nlist), dtype=np.int32)
    for s in range(0, n, block):
        e = min(n, s + block)
        out[s:e] = np.argsort(-scores[s:e], axis=1, kind="stable")
    return out


def coverage_from_order(
    order: np.ndarray, labels: np.ndarray, sizes: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """(hits, work) like prepare.coverage_sweep, from a routed list order and list-id labels."""
    n, nlist = order.shape
    rankpos = np.empty_like(order)
    np.put_along_axis(rankpos, order, np.arange(nlist, dtype=np.int32)[None, :], 1)
    r = np.take_along_axis(rankpos, labels.astype(np.int32), 1)
    h = np.zeros((n, nlist), dtype=np.int32)
    np.add.at(h, (np.repeat(np.arange(n), r.shape[1]), r.ravel()), 1)
    hits = h.cumsum(axis=1).astype(np.uint8)
    work = (nlist + sizes[order].cumsum(axis=1)).astype(np.float32)
    return hits, work


def merge_profiles(top_by_list: np.ndarray, order: np.ndarray, pcap: int) -> tuple[np.ndarray, np.ndarray]:
    """changed[i, p] and exact running 10th score kth[i, p] from per-list top-10 scores.

    Scores are higher-is-better (L2 uses -squared distance).  A list changes the running top-10 iff
    its best score beats the previous 10th-best score; 10 scores per list are enough because a list
    can contribute at most 10 items.  -inf padding handles lists shorter than 10."""
    n = len(order)
    rows = np.arange(n)
    run = np.full((n, 10), -np.inf, dtype=np.float32)
    kth = np.empty((n, pcap), dtype=np.float32)
    changed = np.empty((n, pcap), dtype=bool)
    for p in range(pcap):
        new = top_by_list[rows, order[:, p], :]
        prev = kth[:, p - 1] if p else np.float32(-np.inf)
        ch = new[:, -1] > prev
        changed[:, p] = ch
        hit = np.nonzero(ch)[0]
        if len(hit):
            merged = np.concatenate([run[hit], new[hit]], axis=1)
            run[hit] = np.sort(np.partition(merged, 10, axis=1)[:, 10:], axis=1)
        kth[:, p] = run[:, 0]
    return changed, kth


def patience_stop(changed: np.ndarray, pat: int) -> np.ndarray:
    """First rank p after which the last `pat` probed lists did not change the running top-10."""
    n, pcap = changed.shape
    stop = np.full(n, pcap - 1, dtype=np.int32)
    done = np.zeros(n, dtype=bool)
    last = np.full(n, -1, dtype=np.int32)
    for p in range(pcap):
        last = np.where(changed[:, p], p, last)
        hit = (~done) & ((p - last) >= pat)
        stop[hit] = p
        done |= hit
        if done.all():
            break
    return stop


# ---------------------------------------------------------------------------------------- safe bounds
def voronoi_lb(d2: np.ndarray, cdist: np.ndarray, step: int = 32) -> np.ndarray:
    """Exact lower bound on dist(q, C_j) from all Voronoi bisectors (L2).

    For x in the Voronoi cell of c_j, ||x - c_j|| <= ||x - c_i|| for every i, so
    dist(q, cell_j) >= max_i max(0, (d_j^2 - d_i^2) / (2 ||c_i - c_j||)).
    """
    n, nlist = d2.shape
    out = np.zeros((n, nlist), dtype=np.float32)
    for s in range(0, n, step):
        e = min(n, s + step)
        # (b, i, j): if q_b is closer to c_i than c_j, the cell of c_j lies behind the
        # bisector at this distance; q is then outside the cell and must cross it.
        v = (d2[s:e, None, :] - d2[s:e, :, None]) / (2.0 * cdist[None, :, :])
        out[s:e] = np.maximum(v, 0.0).max(axis=1)
    return out


def list_geometry(index: Any, centroids: np.ndarray, truth_test: np.ndarray, d: int, metric: str):
    """Exact per-list radius, spherical-cap angle (unit IP only), base norm range and truth vectors."""
    inv = index.invlists
    nlist = index.nlist
    radii = np.empty(nlist, dtype=np.float32)
    caps = np.zeros(nlist, dtype=np.float32)
    has_zero = np.zeros(nlist, dtype=bool)
    all_zero = np.zeros(nlist, dtype=bool)
    flat = truth_test.ravel().astype(np.int64)
    order = np.argsort(flat, kind="stable")
    flat_sorted = flat[order]
    tv = np.empty((truth_test.shape[0], truth_test.shape[1], d), dtype=np.float32)
    tv_flat = tv.reshape(-1, d)
    norms_min, norms_max = np.inf, -np.inf
    unit_err = 0.0
    for c in range(nlist):
        x = codes_view(inv, c, d)
        diff = x - centroids[c]
        radii[c] = np.linalg.norm(diff, axis=1).max()
        norms = np.linalg.norm(x, axis=1)
        norms_min = min(norms_min, float(norms.min()))
        norms_max = max(norms_max, float(norms.max()))
        if metric == "ip":
            nz = norms > 1e-6
            has_zero[c] = bool((~nz).any())
            all_zero[c] = bool(not nz.any())
            if nz.any():
                unit_err = max(unit_err, float(np.abs(norms[nz] - 1.0).max()))
                cc = centroids[c] / max(np.linalg.norm(centroids[c]), 1e-12)
                cos = np.clip(x[nz] @ cc / norms[nz], -1.0, 1.0)
                caps[c] = np.arccos(cos).max()
        # extract exactly the ground-truth neighbour vectors that live in this list.  A neighbour
        # id can appear in several queries' truth rows, so handle the duplicate ranges as well.
        ids = ids_view(inv, c)
        first = np.searchsorted(flat_sorted, ids, side="left")
        last = np.searchsorted(flat_sorted, ids, side="right")
        ok = last > first
        if ok.any():
            tv_flat[order[first[ok]]] = x[ok]
            for k in np.nonzero((last - first) > 1)[0]:
                tv_flat[order[first[k] : last[k]]] = x[k]
        if (c + 1) % 256 == 0:
            gc.collect()
    unit_ok = (
        bool(unit_err <= 1e-3) if metric == "ip" else bool(norms_min >= 1 - 1e-3 and norms_max <= 1 + 1e-3)
    )
    return centroids, radii, caps, has_zero, all_zero, unit_ok, (norms_min, norms_max, unit_err), tv


def true_neighbour_scores(tv: np.ndarray, q: np.ndarray, metric: str) -> np.ndarray:
    """(n, 10) exact true-neighbour distances (L2, ascending) or scores (IP, descending)."""
    n, k, _ = tv.shape
    vals = np.empty((n, k), dtype=np.float32)
    for r in range(k):
        if metric == "l2":
            vals[:, r] = ((tv[:, r, :] - q) ** 2).sum(axis=1)
        else:
            vals[:, r] = (tv[:, r, :] * q).sum(axis=1)
    return np.sort(vals, axis=1) if metric == "l2" else np.sort(vals, axis=1)[:, ::-1]


def true_kth_from_truth(tv: np.ndarray, q: np.ndarray, metric: str) -> np.ndarray:
    """True 10th distance (L2, squared) or 10th score (IP) for every query."""
    return true_neighbour_scores(tv, q, metric)[:, -1]


# ---------------------------------------------------------------------------------------- method maths
def fixed_stats(hits: np.ndarray, work: np.ndarray, target: float) -> dict[str, float]:
    rec = hits.mean(axis=0) / K
    wrk = work.mean(axis=0)
    w = interp_at(rec, wrk, target)
    p = int(np.nonzero(rec >= target)[0][0]) + 1 if (rec >= target).any() else NLIST
    r = hits[:, p - 1].astype(np.float64) / K
    return {
        "work": float(w) if w is not None else float("nan"),
        "nprobe": p,
        "mean_probes": float(p),
        "recall": float(r.mean()),
        "p10": float(np.percentile(r, 10)),
        "share_below_half": float((r < 0.5).mean()),
        "work_at_nprobe": float(work[:, p - 1].mean()),
    }


def oracle_stats(
    hits: np.ndarray, work: np.ndarray, target: float
) -> tuple[dict[str, float], np.ndarray, float]:
    """Lagrangian lower-convex-hull budget oracle.

    Picks are solved once on the full test sweep.  The paired bootstrap reuses these fixed picks
    (a weighted mean of each query's picked work) rather than re-solving the Lagrangian on every
    resample: this is the standard fast paired interval and keeps the oracle's choice identical to
    the point estimate being reported."""
    rec = hits.astype(np.float32) / K
    lo, hi = 0.0, 1.0
    rows = np.arange(len(rec))
    for _ in range(60):
        lam = 0.5 * (lo + hi)
        pick = (rec - lam * work).argmax(axis=1)
        if float(rec[rows, pick].mean()) >= target:
            lo = lam
        else:
            hi = lam
    pick = (rec - lo * work).argmax(axis=1)
    r = rec[rows, pick].astype(np.float64)
    w = work[rows, pick].astype(np.float64)
    return (
        {
            "work": float(w.mean()),
            "recall": float(r.mean()),
            "mean_probes": float((pick + 1).mean()),
            "p10": float(np.percentile(r, 10)),
            "share_below_half": float((r < 0.5).mean()),
            "lambda": float(lo),
            "recall_gap": float(r.mean() - target),
        },
        w.astype(np.float32),
        float(lo),
    )


def ball_pstop(ranked_lb2: np.ndarray, kth2: np.ndarray, pcap: int, nlist: int) -> np.ndarray:
    """First prefix rank where every remaining list's distance LB exceeds the running 10th distance^2.

    ranked_lb2 is (n, nlist) lower-bound squared distances in probe order; kth2 is (n, pcap)."""
    suffix_min = np.minimum.accumulate(ranked_lb2[:, ::-1], axis=1)[:, ::-1]
    rest = np.empty_like(ranked_lb2)
    rest[:, :-1] = suffix_min[:, 1:]
    rest[:, -1] = np.inf
    stop = np.full(len(ranked_lb2), nlist - 1, dtype=np.int32)
    hit = rest[:, :pcap] > kth2
    any_hit = hit.any(axis=1)
    stop[any_hit] = hit[any_hit].argmax(axis=1)
    return stop


def ball_pstop_ip(ranked_ub: np.ndarray, kth: np.ndarray, pcap: int, nlist: int) -> np.ndarray:
    suffix_max = np.maximum.accumulate(ranked_ub[:, ::-1], axis=1)[:, ::-1]
    rest = np.empty_like(ranked_ub)
    rest[:, :-1] = suffix_max[:, 1:]
    rest[:, -1] = -np.inf
    stop = np.full(len(ranked_ub), nlist - 1, dtype=np.int32)
    hit = rest[:, :pcap] < kth
    any_hit = hit.any(axis=1)
    stop[any_hit] = hit[any_hit].argmax(axis=1)
    return stop


def work_prefix(stop: np.ndarray, work_sweep: np.ndarray) -> np.ndarray:
    return work_sweep[np.arange(len(stop)), stop].astype(np.float64)


def recall_prefix(stop: np.ndarray, hits_sweep: np.ndarray) -> np.ndarray:
    return hits_sweep[np.arange(len(stop)), stop].astype(np.float64) / K


def param_curve(
    stop_fn: Any, grid: list[float], hits: np.ndarray, work: np.ndarray, integer: bool, refine: int = 16
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per-query test (recall, work, probes) along a monotone stopping parameter.

    Every rule here stops later as its parameter grows, so mean recall and work are nondecreasing in
    it, exactly like fixed nprobe.  The grid is refined inside the bracket of each target so linear
    interpolation to the target (a mixture of the two neighbouring parameter values, as for fixed
    nprobe) is tight.  Returns params (G,), recall (n, G), work (n, G), probes (n, G)."""
    cols: dict[float, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def add(p: float) -> None:
        if p not in cols:
            s = stop_fn(p)
            cols[p] = (recall_prefix(s, hits), work_prefix(s, work), (s + 1).astype(np.float64))

    for p in grid:
        add(p)
    for t in TARGETS:
        ps = sorted(cols)
        mr = np.array([cols[p][0].mean() for p in ps])
        j = int(np.argmax(mr >= t)) if (mr >= t).any() else None
        if j is None or j == 0:
            continue
        lo, hi = ps[j - 1], ps[j]
        if integer:
            inner = range(int(lo) + 1, int(hi))
            step = max(1, len(inner) // refine)
            for p in list(inner)[::step]:
                add(float(p))
        else:
            for p in np.linspace(lo, hi, refine + 2)[1:-1]:
                add(float(p))
    ps = sorted(cols)
    rec = np.stack([cols[p][0] for p in ps], axis=1)
    wrk = np.stack([cols[p][1] for p in ps], axis=1)
    prb = np.stack([cols[p][2] for p in ps], axis=1)
    # guard: monotone in mean (float ties in the bound can break strict monotonicity by ~1e-7)
    mr = rec.mean(axis=0)
    assert np.all(np.diff(mr) >= -1e-6), f"stopping curve not monotone: {np.diff(mr).min()}"
    return np.asarray(ps), rec, wrk, prb


def equal_recall_stats(
    rec: np.ndarray, wrk: np.ndarray, prb: np.ndarray, target: float, counts: np.ndarray
) -> tuple[dict[str, float], np.ndarray]:
    """Work at exactly `target` mean test recall along a parameter curve, plus bootstrap mean work."""
    n = len(rec)
    mr, mw, mp = rec.mean(axis=0), wrk.mean(axis=0), prb.mean(axis=0)
    w = interp_at(mr, mw, target)
    p = interp_at(mr, mp, target)
    j = int(np.argmax(mr >= target)) if (mr >= target).any() else len(mr) - 1
    r_hi = rec[:, j]
    boot_w = interp_rows(counts @ rec / n, counts @ wrk / n, target)
    return (
        {
            "work": float(w) if w is not None else float("nan"),
            "recall": float(target) if w is not None else float(mr[-1]),
            "mean_probes": float(p) if p is not None else float("nan"),
            "p10": float(np.percentile(r_hi, 10)),
            "share_below_half": float((r_hi < 0.5).mean()),
            "bracket_recall": [float(mr[max(j - 1, 0)]), float(mr[j])],
        },
        boot_w,
    )


def safe_stop_stats(
    nonprun: np.ndarray,
    order: np.ndarray,
    work_sweep: np.ndarray,
    hits_sweep: np.ndarray,
    sizes: np.ndarray,
    nlist: int,
) -> dict[str, Any]:
    """Exact prefix safe stop from the nonprunable-list matrix.

    The returned skip fields use the always-open set {LB <= true_kth}; they are a lower bound on
    the online skipping rule and are replaced by online_skip() once the running kth is available."""
    ranked = np.take_along_axis(nonprun, order, 1)
    any_np = ranked.any(axis=1)
    last = nlist - 1 - np.argmax(ranked[:, ::-1], axis=1)
    psafe = np.where(any_np, last + 1, 0).astype(np.int32)
    pref_w = work_prefix(np.maximum(psafe - 1, 0), work_sweep)
    pref_r = recall_prefix(np.maximum(psafe - 1, 0), hits_sweep)
    opened = nonprun.sum(axis=1)
    skip_w = nlist + (nonprun.astype(np.float64) @ sizes.astype(np.float64))
    return {
        "prefix_work_per_query": pref_w.astype(np.float32),
        "skip_work_per_query": skip_w.astype(np.float32),
        "prefix": {
            "work": float(pref_w.mean()),
            "recall": float(pref_r.mean()),
            "recall_min": float(pref_r.min()),
            "mean_probes": float(psafe.mean()),
            "p10": float(np.percentile(pref_r, 10)),
            "share_below_half": float((pref_r < 0.5).mean()),
        },
        "skip": {
            "work": float(skip_w.mean()),
            "recall": 1.0,
            "recall_min": 1.0,
            "mean_probes": float(opened.mean()),
            "p10": 1.0,
            "share_below_half": 0.0,
        },
        "psafe": psafe,
        "opened": opened,
        "nonprun": nonprun,
    }


def online_skip(
    ranked_bound: np.ndarray,
    psafe: np.ndarray,
    kth: np.ndarray,
    order: np.ndarray,
    sizes: np.ndarray,
    nlist: int,
    is_l2: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact online skipping-safe-stop work.

    Lists are considered in probe order until the prefix safe stop rank psafe.  A list is skipped
    (not scanned) exactly when its bound is already below the running 10th-best score; otherwise it
    is opened and its vectors are counted.  The running kth sequence is exact from the inversion.
    """
    n = len(psafe)
    work = np.full(n, float(nlist), dtype=np.float64)
    opened = np.zeros(n, dtype=np.int32)
    maxp = int(psafe.max()) if n else 0
    for p in range(maxp):
        active = np.nonzero(psafe > p)[0]
        if len(active) == 0:
            break
        j = order[active, p]
        b = ranked_bound[active, p]
        k = kth[active, p]
        if is_l2:
            kth2 = -k  # kth is -distance^2
            eps = 1e-6 * (kth2 + 1.0)
            keep = (b * b) <= (kth2 + eps)
        else:
            eps = 1e-6 * (np.abs(k) + 1.0)
            keep = b >= (k - eps)
        rows = active[keep]
        work[rows] += sizes[j[keep]]
        opened[rows] += 1
    return work, opened


def verify_safe_stop(
    index: Any,
    queries: np.ndarray,
    truth: np.ndarray,
    order: np.ndarray,
    psafe: np.ndarray,
    nonprun: np.ndarray,
    true_kth: np.ndarray,
    true_sorted: np.ndarray,
    metric: str,
    sample: int = 8,
    seed: int = 0,
) -> dict[str, float]:
    """Scan every opened list for a random subset and check exact recall@10 and the kth distance."""
    rng = np.random.default_rng(seed)
    n_early = min(sample // 2, len(queries))
    early = np.argsort(psafe, kind="stable")[:n_early]
    rest = rng.choice(len(queries), min(sample - n_early, len(queries)), replace=False)
    idxs = np.unique(np.concatenate([early, rest]))
    inv = index.invlists
    d = index.d
    worst = {
        "prefix_recall": 1.0,
        "skip_recall": 1.0,
        "prefix_distance_recall": 1.0,
        "skip_distance_recall": 1.0,
        "prefix_kth_relerr": 0.0,
        "skip_kth_relerr": 0.0,
    }

    def merge(best_s: np.ndarray, best_i: np.ndarray, bs: np.ndarray, bi: np.ndarray):
        all_s, all_i = np.concatenate([best_s, bs]), np.concatenate([best_i, bi])
        sel = np.argsort(-all_s) if len(all_s) <= 10 else np.argpartition(all_s, len(all_s) - 10)[-10:]
        sel = sel[np.argsort(-all_s[sel])]
        return all_s[sel], all_i[sel]

    for i in idxs:
        q = queries[i]
        tset = set(truth[i].tolist())
        for kind, lists in (
            ("prefix", order[i, : max(int(psafe[i]), 1)]),
            ("skip", np.nonzero(nonprun[i])[0]),
        ):
            best_s = np.full(10, -np.inf, dtype=np.float32)
            best_i = np.full(10, -1, dtype=np.int64)
            for c in lists:
                c = int(c)
                x = codes_view(inv, c, d)
                sc = -((x - q) ** 2).sum(axis=1) if metric == "l2" else x @ q
                part = np.argpartition(sc, len(sc) - 10)[-10:] if len(sc) >= 10 else np.arange(len(sc))
                best_s, best_i = merge(best_s, best_i, sc[part].astype(np.float32), ids_view(inv, c)[part])
            hit = len(tset & set(best_i.tolist())) / K
            worst[f"{kind}_recall"] = min(worst[f"{kind}_recall"], hit)
            found = -best_s if metric == "l2" else best_s  # best first, like true_sorted
            closest = np.isclose(found, true_sorted[i], rtol=1e-5, atol=1e-6)
            worst[f"{kind}_distance_recall"] = min(worst[f"{kind}_distance_recall"], float(closest.mean()))
            got = -float(best_s[-1]) if metric == "l2" else float(best_s[-1])
            worst[f"{kind}_kth_relerr"] = max(
                worst[f"{kind}_kth_relerr"],
                abs(got - float(true_kth[i])) / max(1.0, abs(float(true_kth[i]))),
            )
    return worst


def invert_rows(
    q: np.ndarray, order: np.ndarray, pcap: int, d: int, metric: str, inv: Any, chunk: int = 2000
) -> tuple[np.ndarray, np.ndarray]:
    """Exact changed/kth profiles for a subset of queries over the first `pcap` probed lists."""
    m, nlist = order.shape
    rankpos = np.empty_like(order)
    np.put_along_axis(rankpos, order, np.arange(nlist, dtype=np.int32)[None, :], 1)
    top = np.full((m, nlist, 10), -np.inf, dtype=np.float32)
    qsq = (q.astype(np.float32) ** 2).sum(axis=1) if metric == "l2" else None
    for s in range(0, m, chunk):
        e = min(m, s + chunk)
        for c in range(nlist):
            sel = np.nonzero(rankpos[s:e, c] < pcap)[0]
            if len(sel) == 0:
                continue
            sel = sel + s
            x = codes_view(inv, c, d)
            sc = q[sel] @ x.T
            if metric == "l2":
                sc = 2.0 * sc - qsq[sel, None] - (x * x).sum(axis=1)[None, :]
            n = x.shape[0]
            if n >= 10:
                idx = np.argpartition(sc, n - 10, axis=1)[:, -10:]
                vals = np.take_along_axis(sc, idx, axis=1)
            else:
                vals = np.full((len(sel), 10), -np.inf, dtype=np.float32)
                vals[:, 10 - n :] = sc
            vals.sort(axis=1)
            top[sel, c, :] = vals
    return merge_profiles(top, order, pcap)


# ------------------------------------------------------------------------------------------- one seed
def analyse_seed(
    name: str, seed: int, fit_q: np.ndarray, test: np.ndarray, metric: str, counts: np.ndarray
) -> dict[str, Any]:
    t0 = time.perf_counter()
    nlist = NLIST
    is_l2 = metric == "l2"
    index = faiss.read_index(str(CACHE / f"{tag(name, seed)}.index"))
    backend = ivf_tune.as_backend(index)
    part = backend.partition
    sizes = part.sizes.astype(np.int64)
    d = index.d
    tuning = ivf_tune.Tuning.load(CACHE / f"{tag(name, seed)}.tuning.npz")
    truth = np.load(CACHE / f"{name}.truth.npz")
    test_truth, fit_truth = truth["test"], truth["fit"]
    assert len(fit_truth) == len(fit_q), f"{name}: cached fit truth mismatch"
    from ivf_tune.api import _split

    _, chk, _ = _split(len(fit_q), FIT_HOLDOUT, FIT_MAX, seed)  # same call as ivf_tune.fit(seed=seed)
    chk = np.sort(chk)
    assert len(chk) == tuning.report.check_queries, (
        f"{name} seed{seed}: check slice {len(chk)} != tuning's {tuning.report.check_queries}"
    )
    n_test, n_val = len(test), len(chk)
    val, val_truth = np.ascontiguousarray(fit_q[chk]), fit_truth[chk]
    assert len(test_truth) == n_test, f"{name}: cached test truth mismatch"

    sweep = np.load(CACHE / f"{tag(name, seed)}.sweep.npz")
    hits_c, work_c = sweep["hits_centroids"], sweep["work_centroids"]
    hits_v, work_v = sweep["hits_ivf_tune"], sweep["work_ivf_tune"]

    # ---- routed orders, exactly as prepare.coverage_sweep computed them -------------------------
    s_test = part.scores(test)
    s_val = part.scores(val)
    order_ct = order_from_scores(s_test)
    order_cv = order_from_scores(s_val)
    s_test_v = part.scores(test, tuning.bias)
    s_val_v = part.scores(val, tuning.bias)
    order_vt = order_from_scores(s_test_v)
    order_vv = order_from_scores(s_val_v)
    del s_test_v, s_val_v

    h_ct, w_ct = coverage_from_order(order_ct, backend.owners(test_truth), sizes)
    h_vt, w_vt = coverage_from_order(order_vt, backend.owners(test_truth), sizes)
    h_cv, w_cv = coverage_from_order(order_cv, backend.owners(val_truth), sizes)
    h_vv, _w_vv = coverage_from_order(order_vv, backend.owners(val_truth), sizes)
    order_check = {
        "centroid_hits_maxdiff": int(np.abs(h_ct.astype(np.int16) - hits_c.astype(np.int16)).max()),
        "centroid_work_maxdiff": float(np.abs(w_ct - work_c).max()),
        "ivf_tune_hits_maxdiff": int(np.abs(h_vt.astype(np.int16) - hits_v.astype(np.int16)).max()),
        "ivf_tune_work_maxdiff": float(np.abs(w_vt - work_v).max()),
        # identity of the check slice: ivf_tune's reported centroid check work/recall at its nprobe
        "check_slice_work": [
            float(w_cv[:, tuning.report.centroids.nprobe - 1].mean()),
            float(tuning.report.centroids.check_work),
        ],
        "check_slice_recall": [
            float(h_cv[:, tuning.report.centroids.nprobe - 1].mean() / K),
            float(tuning.report.centroids.check_recall),
        ],
    }
    del h_ct, h_vt, w_ct, w_vt

    # ---- geometry: radii, caps, ground-truth vectors, true 10th distances (validation + test)
    q_all = np.ascontiguousarray(np.vstack([val, test]))
    truth_all = np.vstack([val_truth, test_truth])
    owners_all = backend.owners(truth_all)
    centroids, radii, caps, has_zero, all_zero, unit_ok, norm_range, tv = list_geometry(
        index, part.centroids, truth_all, d, metric
    )
    unit_err = float(norm_range[2])
    true_sorted_all = true_neighbour_scores(tv, q_all, metric)
    del tv
    gc.collect()
    true_kth_all = true_sorted_all[:, -1]
    true_kth = true_kth_all[n_val:]  # test slice: safe-stop / verification
    true_sorted_test = true_sorted_all[n_val:]
    true_score_all = (-true_kth_all if metric == "l2" else true_kth_all).astype(np.float32)

    # ---- exact safe-stop bounds for the test queries -------------------------------------------
    qn = np.linalg.norm(test, axis=1).astype(np.float32)
    mu = np.asarray(part.mu, dtype=np.float32)
    qprime_sq = (((test - mu).astype(np.float32)) ** 2).sum(axis=1)
    tol = 1e-6 * (np.abs(true_kth[:, None]) + 1.0)
    if metric == "l2":
        d2 = np.maximum(qprime_sq[:, None] - s_test, 0.0)
        ball_lb = np.maximum(0.0, np.sqrt(d2) - radii[None, :])
        nonprun_ball = np.multiply(ball_lb, ball_lb) <= true_kth[:, None] + tol
        cdist = np.linalg.norm(centroids[:, None, :] - centroids[None, :, :], axis=2)
        np.fill_diagonal(cdist, np.inf)
        vor = voronoi_lb(d2, cdist)
        lb = np.maximum(ball_lb, vor)
        lb_ball_ranked = np.take_along_axis(ball_lb, order_ct, 1)
        lb_strong_ranked = np.take_along_axis(lb, order_ct, 1)
        np.multiply(lb, lb, out=lb)
        # conservative: prune only when the bound is strictly (beyond float32 noise) larger
        nonprun_strong = lb <= true_kth[:, None] + tol
        del d2, ball_lb, vor, lb, cdist
        safe_bound = "ball+voronoi"
    else:
        ball_ub = s_test + qn[:, None] * radii[None, :]
        nonprun_ball = ball_ub >= true_kth[:, None] - tol
        ub_ball_ranked = np.take_along_axis(ball_ub, order_ct, 1)
        if unit_ok:
            cn = centroids / np.maximum(np.linalg.norm(centroids, axis=1, keepdims=True), 1e-12)
            cos = (test @ cn.T) / np.maximum(qn[:, None], 1e-12)
            psi = np.arccos(np.clip(cos, -1.0, 1.0))
            cap_ub = qn[:, None] * (np.cos(np.maximum(0.0, psi - caps[None, :])) + unit_err)
            if has_zero.any():  # a zero vector scores 0 against every query
                cap_ub = np.maximum(cap_ub, np.where(has_zero, 0.0, -np.inf)[None, :])
                cap_ub[:, all_zero] = 0.0
            ub = np.minimum(ball_ub, cap_ub)
            del cn, cos, psi, cap_ub
            safe_bound = "ball+spherical-cap"
        else:
            ub = ball_ub
            safe_bound = "ball-only (base not unit norm)"
        ub_strong_ranked = np.take_along_axis(ub, order_ct, 1)
        nonprun_strong = ub >= true_kth[:, None] - tol
        del ball_ub, ub
        lb_ball_ranked = ub_ball_ranked
        lb_strong_ranked = ub_strong_ranked
    safe_ball = safe_stop_stats(nonprun_ball, order_ct, work_c, hits_c, sizes, nlist)
    safe_strong = safe_stop_stats(nonprun_strong, order_ct, work_c, hits_c, sizes, nlist)
    verify = verify_safe_stop(
        index,
        test,
        test_truth,
        order_ct,
        safe_strong["psafe"],
        nonprun_strong,
        true_kth,
        true_sorted_test,
        metric,
        sample=24,
        seed=seed,
    )
    verify_ball = verify_safe_stop(
        index,
        test,
        test_truth,
        order_ct,
        safe_ball["psafe"],
        nonprun_ball,
        true_kth,
        true_sorted_test,
        metric,
        sample=24,
        seed=seed,
    )
    del nonprun_ball, nonprun_strong
    gc.collect()

    # ---- probe orders and true-neighbour ranks over validation + test -------------------------
    nq = len(q_all)
    order_c = np.vstack([order_cv, order_ct]).astype(np.int32)
    order_v = np.vstack([order_vv, order_vt]).astype(np.int32)
    rankpos_c = np.empty(order_c.shape, dtype=np.int32)
    rankpos_v = np.empty(order_v.shape, dtype=np.int32)
    np.put_along_axis(rankpos_c, order_c, np.arange(nlist, dtype=np.int32)[None, :], 1)
    np.put_along_axis(rankpos_v, order_v, np.arange(nlist, dtype=np.int32)[None, :], 1)

    def max_true_rank(rankpos: np.ndarray, labels: np.ndarray) -> np.ndarray:
        ranks = np.take_along_axis(rankpos, labels.astype(np.int32), 1)
        return (ranks.max(axis=1) + 1).astype(np.int32)

    p_true_c = max_true_rank(rankpos_c, owners_all)
    p_true_v = max_true_rank(rankpos_v, owners_all)

    # ---- per-list top-10 for patience and relaxed ball (union of both probe orders) -----------
    rec_c = hits_c.mean(axis=0) / K
    rec_v = hits_v.mean(axis=0) / K
    nprobe99_c = int(np.nonzero(rec_c >= 0.99)[0][0]) + 1
    nprobe99_v = int(np.nonzero(rec_v >= 0.99)[0][0]) + 1
    pcap_c = min(nlist, nprobe99_c + EXTRA_PROBES)
    pcap_v = min(nlist, nprobe99_v + EXTRA_PROBES)
    inv = index.invlists
    top_by_list = np.full((nq, nlist, 10), -np.inf, dtype=np.float32)
    qsq_all = (q_all.astype(np.float32) ** 2).sum(axis=1) if metric == "l2" else None
    chunk = 5000
    for s in range(0, nq, chunk):
        e = min(nq, s + chunk)
        for c in range(nlist):
            sel = np.nonzero((rankpos_c[s:e, c] < pcap_c) | (rankpos_v[s:e, c] < pcap_v))[0]
            if len(sel) == 0:
                continue
            sel = sel + s
            x = codes_view(inv, c, d)
            sc = q_all[sel] @ x.T
            if metric == "l2":
                sc = 2.0 * sc - qsq_all[sel, None] - (x * x).sum(axis=1)[None, :]
            n = x.shape[0]
            if n >= 10:
                idx = np.argpartition(sc, n - 10, axis=1)[:, -10:]
                vals = np.take_along_axis(sc, idx, axis=1)
            else:
                vals = np.full((len(sel), 10), -np.inf, dtype=np.float32)
                vals[:, 10 - n :] = sc
            vals.sort(axis=1)
            top_by_list[sel, c, :] = vals
        gc.collect()
    del qsq_all
    changed_c, kth_c = merge_profiles(top_by_list, order_c, pcap_c)
    changed_v, kth_v = merge_profiles(top_by_list, order_v, pcap_v)
    del top_by_list
    gc.collect()

    # The running 10th score is exactly the true 10th score once every list holding a true
    # neighbour has been opened (rank p_true).  For the ~1-4% of queries with p_true beyond the
    # capped union scan we do one small full scan of just those rows, so patience and relaxed-ball
    # are exact over all nlist probe counts without a full 15,000-query scan.
    changed_c_full = np.zeros((nq, nlist), dtype=bool)
    changed_c_full[:, :pcap_c] = changed_c
    kth_c_full = np.empty((nq, nlist), dtype=np.float32)
    kth_c_full[:, :pcap_c] = kth_c
    kth_c_full[:, pcap_c:] = true_score_all[:, None]
    changed_v_full = np.zeros((nq, nlist), dtype=bool)
    changed_v_full[:, :pcap_v] = changed_v
    rows_c = np.nonzero(p_true_c > pcap_c)[0]
    if len(rows_c):
        cs, ks = invert_rows(q_all[rows_c], order_c[rows_c], nlist, d, metric, inv)
        changed_c_full[rows_c] = cs
        kth_c_full[rows_c] = ks
    rows_v = np.nonzero(p_true_v > pcap_v)[0]
    if len(rows_v):
        cs_v, _ = invert_rows(q_all[rows_v], order_v[rows_v], nlist, d, metric, inv)
        changed_v_full[rows_v] = cs_v
    straggler_counts = {
        "centroids": len(rows_c),
        "ivf_tune": len(rows_v),
        "validation_plus_test": int(nq),
    }
    del changed_c, changed_v, kth_c, kth_v, rankpos_c, rankpos_v
    gc.collect()

    # ---- coarse scores in probe order (for relaxed ball and norm-gap) -------------------------
    s_ranked_all = np.take_along_axis(s_test, order_ct, 1)
    gap_scale_test = (s_ranked_all[:, 0] - s_ranked_all[:, 31]).astype(np.float64)
    s_ranked_val = np.take_along_axis(s_val, order_cv, 1)
    gap_scale_val = (s_ranked_val[:, 0] - s_ranked_val[:, 31]).astype(np.float64)
    vprime_sq = (((val - mu).astype(np.float32)) ** 2).sum(axis=1)
    if metric == "l2":
        d_ranked_all = np.sqrt(np.maximum(qprime_sq[:, None] - s_ranked_all, 0.0))
        d_ranked_val = np.sqrt(np.maximum(vprime_sq[:, None] - s_ranked_val, 0.0))
        rho_ranked_all = radii[order_ct]
        rho_ranked_val = radii[order_cv]
    else:
        d_ranked_all = s_ranked_all
        d_ranked_val = s_ranked_val
        rho_ranked_all = radii[order_ct]
        rho_ranked_val = radii[order_cv]
        qn_val = np.linalg.norm(val, axis=1).astype(np.float32)
    del s_ranked_all, s_ranked_val

    # ---- exact online skipping-safe-stop work (needs the running kth sequence) ----------------
    skip_ball_w, skip_ball_open = online_skip(
        lb_ball_ranked, safe_ball["psafe"], kth_c_full[n_val:], order_ct, sizes, nlist, is_l2
    )
    skip_strong_w, skip_strong_open = online_skip(
        lb_strong_ranked, safe_strong["psafe"], kth_c_full[n_val:], order_ct, sizes, nlist, is_l2
    )
    for obj, w, o in (
        (safe_ball, skip_ball_w, skip_ball_open),
        (safe_strong, skip_strong_w, skip_strong_open),
    ):
        obj["skip_work_per_query"] = w.astype(np.float32)
        obj["skip"] = {
            "work": float(w.mean()),
            "recall": 1.0,
            "recall_min": 1.0,
            "mean_probes": float(o.mean()),
            "p10": 1.0,
            "share_below_half": 0.0,
        }
    del lb_ball_ranked, lb_strong_ranked, skip_ball_w, skip_strong_w
    del skip_ball_open, skip_strong_open
    gc.collect()

    # ---- tune patience on validation, evaluate on test ----------------------------------------
    # changed_*_full is exact for every query: for p >= p_true no further list can change the
    # running top-10, and every p_true below the capped scan is known, while the rare p_true above
    # it was filled by invert_rows().
    rows_v = np.arange(n_val)

    def patience_tune(changed: np.ndarray, hs: np.ndarray) -> dict[float, int]:
        changed_val = changed[:n_val]

        def val_recall(pat: int) -> float:
            ps = patience_stop(changed_val, pat)
            return float(hs[rows_v, ps].mean() / K)

        best: dict[float, int] = {}
        for t in TARGETS:
            a, b = 1, nlist
            while a < b:
                mid = (a + b) // 2
                if val_recall(mid) >= t:
                    b = mid
                else:
                    a = mid + 1
            best[t] = a
        return best

    pat_c = patience_tune(changed_c_full, h_cv)
    pat_v = patience_tune(changed_v_full, h_vv)

    # ---- tune relaxed ball beta on validation ------------------------------------------------
    def relaxed_pstop(
        d_rank: np.ndarray,
        rho_rank: np.ndarray,
        kth: np.ndarray,
        beta: float,
        is_l2: bool,
        qn_rank_ip: np.ndarray | None = None,
    ) -> np.ndarray:
        if is_l2:
            lb = np.maximum(0.0, d_rank - beta * rho_rank)
            np.multiply(lb, lb, out=lb)
            return ball_pstop(lb, -kth, nlist, nlist)  # kth is -distance^2
        ub = d_rank + beta * qn_rank_ip * rho_rank
        return ball_pstop_ip(ub, kth, nlist, nlist)

    qn_rank = None if is_l2 else np.broadcast_to(qn_val[:, None], (n_val, nlist))
    qn_rank_test = None if is_l2 else np.broadcast_to(qn[:, None], (n_test, nlist))
    kneed_val = kth_c_full[:n_val]
    kneed_test = kth_c_full[n_val:]

    def relaxed_val_recall(beta: float) -> float:
        ps = relaxed_pstop(d_ranked_val, rho_ranked_val, kneed_val, beta, is_l2, qn_rank)
        return float(h_cv[rows_v, ps].mean() / K)

    # beta = 0 puts every remaining point at its centroid (aggressive); beta = 1 is the safe ball.
    # Validation recall increases with beta, so bisect for the smallest beta that reaches the target.
    beta_tuned: dict[float, float] = {}
    for t in TARGETS:
        a, b = 0.0, 1.0
        for _ in range(40):
            mid = 0.5 * (a + b)
            if relaxed_val_recall(mid) >= t:
                b = mid
            else:
                a = mid
        beta_tuned[t] = b

    # ---- tune norm-gap tau on validation ------------------------------------------------------
    def gap_p(val_scores: np.ndarray, scale: np.ndarray, tau: float) -> np.ndarray:
        thr = val_scores[:, 0] - tau * scale
        return np.maximum(1, (val_scores >= thr[:, None]).sum(axis=1)).astype(np.int32)

    def gap_val_recall(tau: float) -> float:
        p = gap_p(s_val_ranked_for_gap, gap_scale_val, tau)
        return float(h_cv[rows_v, np.minimum(p - 1, nlist - 1)].mean() / K)

    s_val_ranked_for_gap = np.take_along_axis(s_val, order_cv, 1)
    tau_tuned: dict[float, float] = {}
    hi_tau = 64.0 if gap_val_recall(8.0) < 0.99 else 8.0
    for t in TARGETS:
        a, b = 0.0, hi_tau
        for _ in range(40):
            mid = 0.5 * (a + b)
            if gap_val_recall(mid) >= t:
                b = mid
            else:
                a = mid
        tau_tuned[t] = b

    # ---- assemble per-target results ----------------------------------------------------------
    boot_rec_c = counts @ hits_c.astype(np.float32) / (n_test * K)
    boot_work_c = counts @ work_c / n_test
    boot_rec_v = counts @ hits_v.astype(np.float32) / (n_test * K)
    boot_work_v = counts @ work_v / n_test
    fixed_boot = {t: interp_rows(boot_rec_c, boot_work_c, t) for t in TARGETS}
    ivf_boot = {t: interp_rows(boot_rec_v, boot_work_v, t) for t in TARGETS}
    del boot_rec_c, boot_work_c, boot_rec_v, boot_work_v
    gc.collect()
    # ---- test curves over each tuned rule's parameter (equal-recall reading) --------------------
    t_curves = time.perf_counter()
    s_test_ranked = np.take_along_axis(s_test, order_ct, 1)
    pat_grid = [float(p) for p in (*range(1, 65), 80, 96, 128, 160, 192, 256, 384, 512, 768, nlist)]
    curves = {
        "patience_centroids": param_curve(
            lambda p: patience_stop(changed_c_full[n_val:], int(p)), pat_grid, hits_c, work_c, True
        ),
        "patience_ivf_tune": param_curve(
            lambda p: patience_stop(changed_v_full[n_val:], int(p)), pat_grid, hits_v, work_v, True
        ),
        "relaxed_ball": param_curve(
            lambda b: relaxed_pstop(d_ranked_all, rho_ranked_all, kneed_test, b, is_l2, qn_rank_test),
            [float(b) for b in np.linspace(0.0, 1.0, 33)],
            hits_c,
            work_c,
            False,
        ),
        "gap_centroids": param_curve(
            lambda tau: np.minimum(gap_p(s_test_ranked, gap_scale_test, tau) - 1, nlist - 1),
            [float(x) for x in np.linspace(0.0, hi_tau, 33)],
            hits_c,
            work_c,
            False,
        ),
    }
    curve_info = {
        "curve_points": {m: len(c[0]) for m, c in curves.items()},
        "curve_seconds": time.perf_counter() - t_curves,
    }
    targets: dict[str, Any] = {}
    boot_changes: dict[str, dict[str, np.ndarray]] = {}
    params: dict[str, Any] = {
        "pcap_centroids": pcap_c,
        "pcap_ivf_tune": pcap_v,
        "nprobe99_centroids": nprobe99_c,
        "nprobe99_ivf_tune": nprobe99_v,
        "unit_norm_base": unit_ok,
        "base_norm_range": [float(norm_range[0]), float(norm_range[1]), float(norm_range[2])],
        "safe_bound": safe_bound,
        "stragglers": straggler_counts,
        "patience_centroids": {f"{t:.2f}": pat_c[t] for t in TARGETS},
        "patience_ivf_tune": {f"{t:.2f}": pat_v[t] for t in TARGETS},
        "beta": {f"{t:.2f}": beta_tuned[t] for t in TARGETS},
        "tau": {f"{t:.2f}": tau_tuned[t] for t in TARGETS},
        "val_queries": int(n_val),
        "val_slice": "ivf_tune check slice (api._split, holdout 6000, seed = index seed)",
        **curve_info,
    }
    for t in TARGETS:
        fixed = {
            "fixed_centroids": fixed_stats(hits_c, work_c, t),
            "fixed_ivf_tune": fixed_stats(hits_v, work_v, t),
        }
        orc, ow, lam = oracle_stats(hits_c, work_c, t)
        orv, owv, lamv = oracle_stats(hits_v, work_v, t)

        per_q: dict[str, np.ndarray] = {
            "oracle_centroids": ow,
            "oracle_ivf_tune": owv,
            "safe_ball_prefix": safe_ball["prefix_work_per_query"],
            "safe_ball_skip": safe_ball["skip_work_per_query"],
            "safe_strong_prefix": safe_strong["prefix_work_per_query"],
            "safe_strong_skip": safe_strong["skip_work_per_query"],
        }
        recs: dict[str, float] = {
            "oracle_centroids": orc["recall"],
            "oracle_ivf_tune": orv["recall"],
            "safe_ball_prefix": safe_ball["prefix"]["recall"],
            "safe_ball_skip": 1.0,
            "safe_strong_prefix": safe_strong["prefix"]["recall"],
            "safe_strong_skip": 1.0,
        }
        spread: dict[str, tuple[float, float]] = {
            "oracle_centroids": (orc["p10"], orc["share_below_half"]),
            "oracle_ivf_tune": (orv["p10"], orv["share_below_half"]),
            "safe_ball_prefix": (safe_ball["prefix"]["p10"], safe_ball["prefix"]["share_below_half"]),
            "safe_ball_skip": (1.0, 0.0),
            "safe_strong_prefix": (safe_strong["prefix"]["p10"], safe_strong["prefix"]["share_below_half"]),
            "safe_strong_skip": (1.0, 0.0),
        }
        probes: dict[str, float] = {
            "oracle_centroids": orc["mean_probes"],
            "oracle_ivf_tune": orv["mean_probes"],
            "safe_ball_prefix": safe_ball["prefix"]["mean_probes"],
            "safe_ball_skip": safe_ball["skip"]["mean_probes"],
            "safe_strong_prefix": safe_strong["prefix"]["mean_probes"],
            "safe_strong_skip": safe_strong["skip"]["mean_probes"],
        }

        # relaxed ball on test with the validation-tuned beta
        beta = beta_tuned[t]
        ps = relaxed_pstop(d_ranked_all, rho_ranked_all, kneed_test, beta, is_l2, qn_rank_test)
        per_q["relaxed_ball_tuned"] = work_prefix(ps, work_c)
        recs["relaxed_ball_tuned"] = float(recall_prefix(ps, hits_c).mean())
        spread["relaxed_ball_tuned"] = (
            float(np.percentile(recall_prefix(ps, hits_c), 10)),
            float((recall_prefix(ps, hits_c) < 0.5).mean()),
        )
        probes["relaxed_ball_tuned"] = float((ps + 1).mean())

        # patience
        ps = patience_stop(changed_c_full[n_val:], pat_c[t])
        per_q["patience_centroids_tuned"] = work_prefix(ps, work_c)
        recs["patience_centroids_tuned"] = float(recall_prefix(ps, hits_c).mean())
        spread["patience_centroids_tuned"] = (
            float(np.percentile(recall_prefix(ps, hits_c), 10)),
            float((recall_prefix(ps, hits_c) < 0.5).mean()),
        )
        probes["patience_centroids_tuned"] = float((ps + 1).mean())
        ps = patience_stop(changed_v_full[n_val:], pat_v[t])
        per_q["patience_ivf_tune_tuned"] = work_prefix(ps, work_v)
        recs["patience_ivf_tune_tuned"] = float(recall_prefix(ps, hits_v).mean())
        spread["patience_ivf_tune_tuned"] = (
            float(np.percentile(recall_prefix(ps, hits_v), 10)),
            float((recall_prefix(ps, hits_v) < 0.5).mean()),
        )
        probes["patience_ivf_tune_tuned"] = float((ps + 1).mean())

        # norm-gap
        p = gap_p(np.take_along_axis(s_test, order_ct, 1), gap_scale_test, tau_tuned[t])
        ps = np.minimum(p - 1, nlist - 1)
        per_q["gap_centroids_tuned"] = work_prefix(ps, work_c)
        recs["gap_centroids_tuned"] = float(recall_prefix(ps, hits_c).mean())
        spread["gap_centroids_tuned"] = (
            float(np.percentile(recall_prefix(ps, hits_c), 10)),
            float((recall_prefix(ps, hits_c) < 0.5).mean()),
        )
        probes["gap_centroids_tuned"] = float(p.mean())

        # fixed work arrays for bootstrap comparisons
        per_q["fixed_ivf_tune"] = None  # filled from the interpolated mean curve below

        results: dict[str, Any] = {
            "fixed_centroids": {
                **fixed["fixed_centroids"],
                "change": 0.0,
            },
            "fixed_ivf_tune": {
                **fixed["fixed_ivf_tune"],
                "change": fixed["fixed_ivf_tune"]["work"] / fixed["fixed_centroids"]["work"] - 1,
            },
        }
        boot_changes_t: dict[str, np.ndarray] = {}
        boot_changes_t["fixed_ivf_tune"] = ivf_boot[t] / fixed_boot[t] - 1
        for method in (
            "oracle_centroids",
            "oracle_ivf_tune",
            "safe_ball_prefix",
            "safe_ball_skip",
            "safe_strong_prefix",
            "safe_strong_skip",
            "relaxed_ball_tuned",
            "patience_centroids_tuned",
            "patience_ivf_tune_tuned",
            "gap_centroids_tuned",
        ):
            mw = per_q[method]
            mean_w = float(mw.mean())
            results[method] = {
                "work": mean_w,
                "recall": recs[method],
                "mean_probes": probes[method],
                "p10": spread[method][0],
                "share_below_half": spread[method][1],
                "change": mean_w / fixed["fixed_centroids"]["work"] - 1,
            }
            boot_changes_t[method] = (counts @ mw) / n_test / fixed_boot[t] - 1
        # equal-recall reading: every tuned rule at exactly the target test recall, like fixed nprobe
        for method, (_, rec_m, wrk_m, prb_m) in curves.items():
            st, boot_w = equal_recall_stats(rec_m, wrk_m, prb_m, t, counts)
            st["change"] = st["work"] / fixed["fixed_centroids"]["work"] - 1
            results[method] = st
            boot_changes_t[method] = boot_w / fixed_boot[t] - 1
        results["oracle_centroids"].update({"lambda": lam, "recall_gap": orc["recall_gap"]})
        results["oracle_ivf_tune"].update({"lambda": lamv, "recall_gap": orv["recall_gap"]})
        targets[f"{t:.2f}"] = results
        boot_changes[f"{t:.2f}"] = boot_changes_t

    # fallback diagnostics
    fallbacks = {
        "nprobe99_c": nprobe99_c,
        "nprobe99_v": nprobe99_v,
        "p_vs_nlist": [pcap_c / nlist, pcap_v / nlist],
    }
    checks = {
        "orders": order_check,
        "safe_ball_recall_mean": float(safe_ball["prefix"]["recall"]),
        "safe_ball_recall_min": float(safe_ball["prefix"]["recall_min"]),
        "safe_strong_recall_mean": float(safe_strong["prefix"]["recall"]),
        "safe_strong_recall_min": float(safe_strong["prefix"]["recall_min"]),
        "safe_ball_psafe_mean": float(safe_ball["psafe"].mean()),
        "safe_strong_psafe_mean": float(safe_strong["psafe"].mean()),
        "safe_strong_psafe_p10": float(np.percentile(safe_strong["psafe"], 10)),
        "safe_ball_opened_mean": float(safe_ball["opened"].mean()),
        "safe_strong_opened_mean": float(safe_strong["opened"].mean()),
        "true_kth_finite": bool(np.isfinite(true_kth).all()),
        "safe_verify": verify,
        "safe_verify_ball": verify_ball,
        "fallbacks": fallbacks,
    }
    return {
        "targets": targets,
        "params": params,
        "checks": checks,
        "boot_changes": boot_changes,
        "seconds": time.perf_counter() - t0,
    }


# ---------------------------------------------------------------------------------------- aggregation
def mean_methods(seed_results: dict[int, dict[str, Any]], seeds: list[int]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for t in TARGETS:
        key = f"{t:.2f}"
        block: dict[str, Any] = {}
        for method in METHODS:
            ms = [seed_results[s]["targets"][key][method] for s in seeds]
            boots = np.mean(
                [seed_results[s]["boot_changes"][key].get(method, np.zeros(BOOT)) for s in seeds], axis=0
            )
            lo, hi = ci(boots)
            entry = {
                "work": float(np.mean([m["work"] for m in ms])),
                "change": float(np.mean([m["change"] for m in ms])),
                "ci95": [lo, hi],
                "recall": float(np.mean([m["recall"] for m in ms])),
                "mean_probes": float(np.mean([m["mean_probes"] for m in ms])),
                "p10": float(np.mean([m["p10"] for m in ms])),
                "share_below_half": float(np.mean([m["share_below_half"] for m in ms])),
            }
            if "recall_gap" in ms[0]:
                entry["recall_gap"] = float(np.mean([m["recall_gap"] for m in ms]))
            if "lambda" in ms[0]:
                entry["lambda"] = float(np.mean([m["lambda"] for m in ms]))
            block[method] = entry
        out[key] = block
    return out


def rounded(x: Any) -> Any:
    if isinstance(x, float):
        return float(f"{x:.6g}")
    if isinstance(x, dict):
        return {k: rounded(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [rounded(v) for v in x]
    if isinstance(x, np.floating):
        return rounded(float(x))
    if isinstance(x, np.integer):
        return int(x)
    return x


def fmt_pct(x: float) -> str:
    return "n/a" if not np.isfinite(x) else f"{100 * x:+.1f}%"


def md_tables(data: dict[str, Any]) -> str:
    names = [n for n in DATASETS if n in data]
    seeds = sorted({s for n in names for s in data[n]["index_seeds"]})
    lines = [
        "Stopping rules at k=10 on the cached 1024-list IVF-Flat indexes. Work = nlist + number of",
        "vectors in the opened lists (a work count, not a time). Cells are the change in mean work vs.",
        "fixed nprobe with centroid routing, averaged over index seeds "
        + ", ".join(map(str, seeds))
        + ", with a 95% paired-bootstrap CI",
        "(2,000 resamples over the 10,000 test queries, the same resamples for every method and seed).",
        "",
        "**Equal recall.** Every rule except the exact safe stops is read at exactly the target mean",
        "test recall@10, by linear interpolation along its own parameter (nprobe, patience, beta, tau),",
        "the same way for all of them. This is a mixture of two neighbouring settings, as fixed nprobe",
        "is in summarize.py. The oracles pick a per-query budget with the test truth: ceilings, not",
        "rules. Exact safe stops always return recall 1.000 and are shown at that recall.",
        "",
    ]
    cols = [
        ("Fixed ivf-tune", "fixed_ivf_tune"),
        ("Patience cent.", "patience_centroids"),
        ("Patience ivf-tune", "patience_ivf_tune"),
        ("Norm-gap", "gap_centroids"),
        ("Relaxed ball", "relaxed_ball"),
        ("Oracle cent.", "oracle_centroids"),
        ("Oracle ivf-tune", "oracle_ivf_tune"),
    ]

    def ci_cell(e: dict[str, Any]) -> str:
        lo, hi = e.get("ci95", [float("nan")] * 2)
        return f"{fmt_pct(e['change'])} [{fmt_pct(lo)}, {fmt_pct(hi)}]"

    for t in TARGETS:
        key = f"{t:.2f}"
        lines += [
            f"### Target recall@10 = {t:.2f}",
            "",
            "| Dataset | Fixed cent. work | "
            + " | ".join(c for c, _ in cols)
            + " | Exact safe stop (best of 4) |",
            "|---|---:|" + "---:|" * len(cols) + "---:|",
        ]
        for name in names:
            m = data[name]["mean"][key]
            safe = min(
                ("safe_ball_prefix", "safe_ball_skip", "safe_strong_prefix", "safe_strong_skip"),
                key=lambda x: m[x]["change"],
            )
            lines.append(
                f"| {name} | {m['fixed_centroids']['work']:,.0f} | "
                + " | ".join(ci_cell(m[k]) for _, k in cols)
                + f" | {fmt_pct(m[safe]['change'])} |"
            )
        lines.append("")
    lines += [
        "### Deployable: parameters tuned on held-out queries",
        "",
        "Patience, norm-gap tau and relaxed-ball beta tuned per target on ivf-tune's check slice of the",
        "fit queries (3,000 queries per index seed that ivf_tune.fit used neither to fit the biases nor",
        "to pick its arm), then run once on the test queries. Cells: work change (test recall@10",
        "achieved). Patience is an integer, so its recall can overshoot.",
        "",
        "| Dataset | Target | Patience cent. | Patience ivf-tune | Norm-gap | Relaxed ball |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in names:
        for t in TARGETS:
            m = data[name]["mean"][f"{t:.2f}"]
            lines.append(
                f"| {name} | {t:.2f} | "
                + " | ".join(
                    f"{fmt_pct(m[k + '_tuned']['change'])} ({m[k + '_tuned']['recall']:.3f})"
                    for k in ("patience_centroids", "patience_ivf_tune", "gap_centroids", "relaxed_ball")
                )
                + " |"
            )
    lines += [
        "",
        "### Exact safe stops (recall 1.000)",
        "",
        "| Dataset | Work change: ball prefix / ball skip / strong prefix / strong skip "
        "| Lists opened (strong skip, mean) |",
        "|---|---|---:|",
    ]
    for name in names:
        m = data[name]["mean"]["0.95"]
        c = data[name]["checks"]
        lines.append(
            f"| {name} | "
            + " / ".join(
                fmt_pct(m[k]["change"])
                for k in ("safe_ball_prefix", "safe_ball_skip", "safe_strong_prefix", "safe_strong_skip")
            )
            + f" (vs fixed @0.95) | {c['safe_strong_opened_mean']:,.0f} |"
        )
    lines += [
        "",
        "Exact-safe-stop notes:",
        "- Ball bound uses each list's exact maximum Euclidean radius around its centroid.",
        "- Strong bound adds the exact all-Voronoi-bisector lower bound for L2, or the exact spherical-cap",
        "  half-angle for unit-norm inner-product base vectors; T2I vectors are not unit norm, so it uses",
        "  the ball bound only. SpaceV and SIFT are L2 datasets; NYTimes has 204 all-zero vectors, handled",
        "  explicitly by the cap bound.",
        "- The prefix and skipping ranks are computed exactly from the bound (see the module docstring),",
        "  not by scanning lists. For verification, every opened list is scanned for 24 test queries per",
        "  seed (12 random, 12 earliest stops): the retrieved distance multiset matches the exact truth",
        "  distance multiset and the cached list-coverage recall is 1.000 for every query. Id-set recall",
        "  can be below 1 when vectors tie or duplicate (NYTimes, int8 SpaceV) though distances are exact.",
        "- 'prefix' opens lists in probe order until no remaining list can beat the running 10th score.",
        "  'skip' additionally never opens a list whose bound is already below the running 10th score.",
        "",
        "Patience is simulated exactly from each list's top-10 scores (cached per query): it counts the",
        "same work a real search would do, but no wall-clock time is measured here.",
    ]
    return "\n".join(lines) + "\n"


def cache_file(name: str, seed: int) -> Path:
    return CACHE_DIR / f"v{CACHE_VERSION}.{name}.seed{seed}.json"


def load_cached(name: str, seed: int) -> dict[str, Any] | None:
    f = cache_file(name, seed)
    npz_file = f.with_suffix(".npz")
    if not (f.exists() and npz_file.exists()):
        return None
    raw = json.loads(f.read_text())
    z = np.load(npz_file)
    raw["boot_changes"] = {
        t: {k.split(f"boot.{t}.", 1)[1]: z[k] for k in z.files if k.startswith(f"boot.{t}.")}
        for t in [f"{x:.2f}" for x in TARGETS]
    }
    return raw


def run_job(job: tuple[str, int]) -> str:
    """One (dataset, index seed) analysis in its own process; result goes to the durable cache."""
    import resource

    name, seed = job
    fit_q, test, metric = load_queries(name)
    assert len(test) == TEST_QUERIES
    res = analyse_seed(name, seed, fit_q, test, metric, boot_counts(len(test)))
    res["peak_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    res["threads"] = THREADS
    f = cache_file(name, seed)
    np.savez(
        f.with_suffix(".npz"),
        **{f"boot.{t}.{m}": arr for t, d in res["boot_changes"].items() for m, arr in d.items()},
    )
    f.write_text(json.dumps(rounded({k: v for k, v in res.items() if k != "boot_changes"}), indent=1))
    c = res["checks"]
    return (
        f"  {name} seed{seed}: {res['seconds']:.0f}s, peak RSS {res['peak_rss_gb']:.1f} GB, safe recall "
        f"ball/strong {c['safe_ball_recall_min']:.4f}/{c['safe_strong_recall_min']:.4f}, "
        f"orders {c['orders']}"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="*", default=list(DATASETS))
    ap.add_argument("--seeds", default=",".join(map(str, INDEX_SEEDS)))
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--workers", type=int, default=0, help="parallel jobs (default 12 // STOPPING_THREADS)")
    ap.add_argument("--out-json", default=str(RESULTS / "stopping.json"))
    ap.add_argument("--out-md", default=str(RESULTS / "stopping.md"))
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s != ""]
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    load_before = os.getloadavg()

    # every (dataset, seed) not already in the durable cache, largest datasets first
    jobs = [(n, s) for n in args.datasets for s in seeds if args.no_cache or load_cached(n, s) is None]
    jobs.sort(key=lambda j: -(CACHE / f"{tag(j[0], j[1])}.index").stat().st_size)
    workers = max(1, min(len(jobs), args.workers or 12 // THREADS))
    print(f"{len(jobs)} jobs, {workers} workers x {THREADS} threads", flush=True)
    if jobs:
        import multiprocessing as mp

        with mp.get_context("spawn").Pool(workers, maxtasksperchild=1) as pool:
            for line in pool.imap_unordered(run_job, jobs):
                print(line, flush=True)

    queries: dict[str, tuple[np.ndarray, np.ndarray, str]] = {}
    data: dict[str, Any] = {}
    for name in args.datasets:
        t_dataset = time.perf_counter()
        fit_q, test, metric = load_queries(name)
        assert len(test) == TEST_QUERIES
        queries[name] = (fit_q, test, metric)
        n_test = len(test)
        seed_results = {seed: load_cached(name, seed) for seed in seeds}
        assert all(r is not None for r in seed_results.values()), f"{name}: missing cached seeds"
        seed_results = {s: seed_results[s] for s in seeds}
        meta = json.loads((CACHE / f"{tag(name, seeds[0])}.meta.json").read_text())
        entry = {
            "metric": metric,
            "dim": int(meta["dim"]),
            "nlist": int(meta["nlist"]),
            "n_base": int(meta["n_base"]),
            "test_queries": n_test,
            "val_queries": [seed_results[s]["params"]["val_queries"] for s in seeds],
            "index_seeds": seeds,
            "safe_bound": seed_results[seeds[0]]["params"]["safe_bound"],
            "unit_norm_base": seed_results[seeds[0]]["params"]["unit_norm_base"],
            "base_norm_range": seed_results[seeds[0]]["params"]["base_norm_range"],
            "seeds": {
                str(s): rounded({k: v for k, v in r.items() if k != "boot_changes"})
                for s, r in seed_results.items()
            },
            "mean": rounded(mean_methods(seed_results, seeds)),
            "checks": rounded(
                {
                    "orders": {s: seed_results[s]["checks"]["orders"] for s in seeds},
                    "safe_ball_recall_mean": min(
                        seed_results[s]["checks"]["safe_ball_recall_mean"] for s in seeds
                    ),
                    "safe_ball_recall_min": min(
                        seed_results[s]["checks"]["safe_ball_recall_min"] for s in seeds
                    ),
                    "safe_strong_recall_mean": min(
                        seed_results[s]["checks"]["safe_strong_recall_mean"] for s in seeds
                    ),
                    "safe_strong_recall_min": min(
                        seed_results[s]["checks"]["safe_strong_recall_min"] for s in seeds
                    ),
                    "safe_verify": seed_results[seeds[0]]["checks"]["safe_verify"],
                    "safe_verify_ball": seed_results[seeds[0]]["checks"]["safe_verify_ball"],
                    "safe_ball_psafe_mean": float(
                        np.mean([seed_results[s]["checks"]["safe_ball_psafe_mean"] for s in seeds])
                    ),
                    "safe_strong_psafe_mean": float(
                        np.mean([seed_results[s]["checks"]["safe_strong_psafe_mean"] for s in seeds])
                    ),
                    "safe_ball_opened_mean": float(
                        np.mean([seed_results[s]["checks"]["safe_ball_opened_mean"] for s in seeds])
                    ),
                    "safe_strong_opened_mean": float(
                        np.mean([seed_results[s]["checks"]["safe_strong_opened_mean"] for s in seeds])
                    ),
                    "true_kth_finite": all(seed_results[s]["checks"]["true_kth_finite"] for s in seeds),
                    "pcap_centroids": [seed_results[s]["params"]["pcap_centroids"] for s in seeds],
                    "pcap_ivf_tune": [seed_results[s]["params"]["pcap_ivf_tune"] for s in seeds],
                }
            ),
            "runtime_seconds": float(sum(seed_results[s]["seconds"] for s in seeds)),
            "peak_rss_gb": float(max(seed_results[s].get("peak_rss_gb", float("nan")) for s in seeds)),
        }
        data[name] = entry
        # free everything large for this dataset before the next one
        queries[name] = (None, None, metric)  # type: ignore[assignment]
        del fit_q, test, seed_results
        gc.collect()
        print(f"{name}: done in {time.perf_counter() - t_dataset:.0f}s", flush=True)

    payload = {
        "config": {
            "k": K,
            "nlist": NLIST,
            "targets": list(TARGETS),
            "index_seeds": seeds,
            "bootstrap_resamples": BOOT,
            "bootstrap_seed": 0,
            "val_slice": "ivf_tune check slice of the fit queries (never used to fit or select)",
            "work_model": "nlist + number of vectors in opened lists",
            "threads_per_worker": THREADS,
            "workers": workers,
            "wall_seconds_this_run": time.perf_counter() - t_all,
            "load_before": list(load_before),
            "load_after": list(os.getloadavg()),
            "versions": {
                "numpy": np.__version__,
                "faiss": faiss.__version__,
                "ivf_tune": ivf_tune.__version__,
            },
            "script": "benchmarks/stopping.py",
        },
        "datasets": data,
    }
    Path(args.out_json).write_text(json.dumps(rounded(payload), indent=1) + "\n")
    Path(args.out_md).write_text(md_tables(data))
    print(f"wrote {args.out_json} and {args.out_md}")


if __name__ == "__main__":
    main()
