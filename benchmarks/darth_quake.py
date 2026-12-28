"""DARTH-style and Quake-APS-style per-query stopping on the cached 1M IVF indexes (1,024 lists).

Two published declarative-recall stopping rules, reimplemented on our fixed Faiss IndexIVFFlat in
centroid order, so they run on the same indexes, query splits and work metric as patience and the
LAET-style baseline (learned_stop.py). Neither is the authors' binary; both follow the authors' code.

darth   DARTH (Chatzakis, Papakonstantinou, Palpanas, SIGMOD 2026; arXiv 2505.19001), classic IVF
        variant, after github.com/MChatzakis/DARTH (MIT): faiss/IndexIVF.cpp, faiss/impl/
        DeclarativeRecall.cpp, darth-runners/darth_pipeline.cpp. A LightGBM regressor (100 trees,
        lr 0.1, 31 leaves, min 20 per leaf, seed 42) predicts the current recall@10 from 11 search-
        progress features: list step, distances so far, heap inserts, distance to the first centroid,
        and min, max, mean, variance, 25/50/75th percentile of the running top-10 distances. It is
        called every `pi` distances, first after ipi = distsRt/8, then pi = mpi + (ipi - mpi) *
        max(0, Rt - Rp) rounded up to the logging interval 10, with mpi = distsRt/40 (the code's
        classic-IVF divisors), distsRt = mean distances training queries need to reach Rt. The
        search stops as soon as Rp >= Rt, mid-list. Training: 10,000 random rows of the rows ivf-tune
        fitted its biases on (DARTH's default count), observations every 10 distances, recall@10 as
        label; to bound cost we keep OBS_PER_QUERY of each query's observations, drawn uniformly
        (same distribution, fewer rows). Training features are rounded to 6 decimals as in the code.
quake   Quake APS (Mohoney et al., OSDI 2025), after github.com/marius-team/quake (MIT):
        src/cpp/include/geometry.h (compute_boundary_distances, hyperspherical_cap_volume,
        compute_recall_profile) and QueryCoordinator::serial_scan. Candidates are the f_M * nlist
        nearest centroids; after each scanned list the radius is the running 10th distance (L2: not
        squared; IP: acos of the 10th inner product); when it moved by more than 0.1% (the code's
        default recompute threshold) the per-candidate probabilities are recomputed from the cap of the
        query ball beyond each bisector with the nearest centroid (regularised incomplete beta, 1,001-
        point table for L2 as in the code; a 100,001-point table for the code's exact IP call),
        P0 = prod(1 - v_j), scaled by partition size and renormalised; the search stops when the
        summed probability of the scanned lists reaches the target, or after all candidates. No
        partition maintenance: the index is fixed.

Each rule is read two ways, both on test queries never used for training or tuning:
  declared   the rule as published: Rt = the target (Quake: f_M = 0.10, the code default).
  tuned      its threshold (Quake: threshold and f_M in {0.05, 0.10, 0.25, 0.50, scan cap}) chosen on ivf-tune's
             check slice, the rows patience and the LAET-style budgets are tuned on: the least check
             work whose check recall reaches the target.
Both are compared with fixed nprobe at the test recall actually reached (two-level seed x query
bootstrap, recall resampled too), as learned_stop.py's deployable rows are. Work = nlist + vectors
scanned (DARTH may stop inside a list); predictor and boundary-distance overheads are not counted, as
for the LAET-style features. The scan runs on the GPU (torch) from the Faiss lists, positions in Faiss
scan order; the GBDT is evaluated on the GPU by tree traversal and checked against LightGBM.

  LD_LIBRARY_PATH=/run/opengl-driver/lib flock /tmp/heavy-compute.lock uv run --group bench \
      --with torch --with lightgbm --with scipy python benchmarks/darth_quake.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

THREADS = int(os.environ.get("DQ_THREADS", "12"))
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = str(THREADS)
os.environ["STOPPING_THREADS"] = str(THREADS)

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CACHE, INDEX_SEEDS, NLIST, RESULTS, TARGETS, K, code_hash, interp_at, provenance, tag  # noqa: E402
from stopping import EXTRA_PROBES, FIT_HOLDOUT, FIT_MAX, codes_view, ids_view, load_queries, order_from_scores  # noqa: E402
from summarize import boot_counts, fmt_pct, rounded, two_level_ci  # noqa: E402

VERSION = 1
OUT_DIR = CACHE / "darth_quake"
SOURCES = ["benchmarks/darth_quake.py", "benchmarks/stopping.py", "benchmarks/common.py", "src/ivf_tune/partition.py"]
DEFAULT_DATASETS = ("nytimes-256-angular", "turing-1M")  # largest and smallest patience gain

N_TRAIN = 10_000
OBS_PER_QUERY = 300
LOG_INT = 10
IPI_DIV, MPI_DIV = 8.0, 40.0
LGB_PARAMS = {
    "objective": "regression", "verbosity": -1, "seed": 42, "num_threads": THREADS, "learning_rate": 0.1,
    "num_leaves": 31, "min_data_in_leaf": 20, "max_depth": -1, "min_sum_hessian_in_leaf": 1e-3,
    "min_gain_to_split": 0.0, "feature_fraction": 1.0, "bagging_fraction": 1.0, "bagging_freq": 0,
    "lambda_l1": 0.0, "lambda_l2": 0.0, "bin_construct_sample_cnt": 200_000,
}
N_ROUNDS = 100
DARTH_TAUS = np.round(np.arange(0.70, 1.0 + 1e-9, 0.0025), 4)
QUAKE_FM = (0.05, 0.10, 0.25, 0.50)
QUAKE_DEFAULT_FM = 0.10
QUAKE_TAUS = np.round(np.arange(0.50, 1.0 + 1e-9, 0.0025), 4)
RECOMPUTE = 0.001
CHUNK = 160  # scan positions per GPU step (multiple of LOG_INT)
SMOKE = int(os.environ.get("DQ_SMOKE", "0"))  # >0: that many queries per split, output under smoke/


def out_dir() -> Path:
    return OUT_DIR / f"smoke{SMOKE}" if SMOKE else OUT_DIR


# ------------------------------------------------------------------------------------------ GBDT
class TorchGBDT:
    """LightGBM regression booster as flat node tables, evaluated on the GPU by traversal."""

    def __init__(self, booster: Any, device: Any) -> None:
        import torch

        dump = booster.dump_model()
        trees = [t["tree_structure"] for t in dump["tree_info"]]
        tabs = []
        depth = 0
        for root in trees:
            feat, thr, left, right, leaf, val = [], [], [], [], [], []

            def add(node: dict[str, Any], dep: int) -> int:
                nonlocal depth
                depth = max(depth, dep)
                i = len(feat)
                feat.append(0), thr.append(0.0), left.append(i), right.append(i), leaf.append(True), val.append(0.0)
                if "leaf_value" in node and "split_feature" not in node:
                    val[i] = float(node["leaf_value"])
                    return i
                assert node["decision_type"] == "<=", node["decision_type"]
                assert node.get("missing_type", "None") in ("None", "NaN"), node.get("missing_type")
                leaf[i] = False
                feat[i] = int(node["split_feature"])
                thr[i] = float(node["threshold"])
                left[i] = add(node["left_child"], dep + 1)
                right[i] = add(node["right_child"], dep + 1)
                return i

            add(root, 0)
            tabs.append((feat, thr, left, right, leaf, val))
        nn = max(len(t[0]) for t in tabs)

        def pad(j: int, fill: Any, dtype: Any) -> Any:
            a = np.full((len(tabs), nn), fill, dtype=dtype)
            for r, t in enumerate(tabs):
                a[r, : len(t[j])] = t[j]
            return torch.as_tensor(a, device=device)

        self.feat, self.thr = pad(0, 0, np.int64), pad(1, 0.0, np.float64)
        self.left, self.right = pad(2, 0, np.int64), pad(3, 0, np.int64)
        self.leaf, self.val = pad(4, True, bool), pad(5, 0.0, np.float64)
        self.depth, self.ntrees = depth, len(tabs)
        self.device = device

    def predict(self, x: Any, rows: int = 1 << 19) -> Any:
        import torch

        out = torch.empty(len(x), dtype=torch.float64, device=self.device)
        t_idx = torch.arange(self.ntrees, device=self.device)[None, :]
        for s in range(0, len(x), rows):
            xb = x[s : s + rows].to(torch.float64)
            node = torch.zeros((len(xb), self.ntrees), dtype=torch.int64, device=self.device)
            for _ in range(self.depth):
                f = self.feat[t_idx, node]
                go = torch.where(xb.gather(1, f) <= self.thr[t_idx, node], self.left[t_idx, node], self.right[t_idx, node])
                node = torch.where(self.leaf[t_idx, node], node, go)
            out[s : s + rows] = self.val[t_idx, node].sum(1)
        return out


# ------------------------------------------------------------------------------------------ index
class Store:
    """The Faiss lists on the GPU in storage order, plus maps id -> storage row."""

    def __init__(self, index: Any, metric: str, device: Any) -> None:
        import torch

        inv, d, nlist = index.invlists, index.d, index.nlist
        self.sizes = np.array([inv.list_size(c) for c in range(nlist)], dtype=np.int64)
        self.off = np.concatenate([[0], np.cumsum(self.sizes)[:-1]]).astype(np.int64)
        n = int(self.sizes.sum())
        x = np.empty((n, d), dtype=np.float32)
        ids = np.empty(n, dtype=np.int64)
        owner = np.empty(n, dtype=np.int64)
        for c in range(nlist):
            a, b = self.off[c], self.off[c] + self.sizes[c]
            x[a:b] = codes_view(inv, c, d)
            ids[a:b] = ids_view(inv, c)
            owner[a:b] = c
        row_of = np.full(int(ids.max()) + 1, -1, dtype=np.int64)
        row_of[ids] = np.arange(n)
        self.n, self.d, self.nlist, self.metric = n, d, nlist, metric
        self.x = torch.as_tensor(x, device=device)
        self.x2 = (self.x * self.x).sum(1)
        self.row_of = torch.as_tensor(row_of, device=device)
        self.owner = torch.as_tensor(owner, device=device)
        self.sizes_t = torch.as_tensor(self.sizes, device=device)
        self.off_t = torch.as_tensor(self.off, device=device)
        cent = index.quantizer.reconstruct_n(0, nlist).astype(np.float32)
        self.cent = torch.as_tensor(cent, device=device)
        self.c2 = (self.cent * self.cent).sum(1)
        self.cc = self.cent @ self.cent.T
        self.device = device


def scan_block(st: Store, q: np.ndarray, order: np.ndarray, truth: np.ndarray, pcap: int, keep_feats: bool) -> dict[str, Any]:
    """Exact Faiss-order scan of the first pcap lists for a block of queries.

    Returns truth positions in the scan sequence, per-query scan length, the running 10th score after
    every list (for Quake), and the 11 DARTH features at every 10th distance."""
    import torch

    dev = st.device
    B = len(q)
    qt = torch.as_tensor(q, device=dev)
    S = qt @ st.x.T  # (B, n) in storage order
    if st.metric == "l2":
        q2 = (qt * qt).sum(1, keepdim=True)
        S.mul_(2.0).sub_(q2).sub_(st.x2[None, :])  # score = -|q - x|^2
    ordt = torch.as_tensor(order[:, :pcap].astype(np.int64), device=dev)
    sz = st.sizes_t[ordt]
    cum = sz.cumsum(1)
    starts = cum - sz
    base = st.off_t[ordt]
    lq = cum[:, -1]
    # first centroid distance (Faiss coarse_dis[0]): squared L2 or inner product
    c0 = ordt[:, 0]
    qc0 = (qt * st.cent[c0]).sum(1)
    first = (q2[:, 0] + st.c2[c0] - 2 * qc0) if st.metric == "l2" else qc0
    # truth positions
    rankpos = torch.full((B, st.nlist), pcap, dtype=torch.int64, device=dev)
    rankpos.scatter_(1, ordt, torch.arange(pcap, device=dev)[None, :].expand(B, pcap).contiguous())
    rows = st.row_of[torch.as_tensor(truth.astype(np.int64), device=dev)]
    lst = st.owner[rows]
    rk = rankpos.gather(1, lst)
    big = torch.iinfo(torch.int64).max // 4
    pos = torch.where(rk < pcap, starts.gather(1, rk.clamp(max=pcap - 1)) + rows - st.off_t[lst], torch.full_like(rk, big))

    lmax = int(lq.max())
    G = (lmax + LOG_INT - 1) // LOG_INT
    feats = torch.empty((B, G, 11), dtype=torch.float32, device=dev) if keep_feats else None
    kth_list = torch.full((B, pcap), float("nan"), dtype=torch.float32, device=dev)
    run = torch.full((B, K), float("-inf"), dtype=torch.float32, device=dev)
    ins = torch.zeros(B, dtype=torch.int64, device=dev)
    c = CHUNK
    ar = torch.arange(c, device=dev)
    mask = torch.ones((c, K + c), dtype=torch.bool, device=dev)
    mask[:, K:] = ar[None, :] <= ar[:, None]
    neg = torch.tensor(float("-inf"), device=dev)
    rows_b = torch.arange(B, device=dev)[:, None].expand(B, c)
    for s in range(0, lmax, c):
        tt = (s + ar)[None, :].expand(B, c)
        valid = tt < lq[:, None]
        r = torch.searchsorted(cum, tt.contiguous(), right=True).clamp(max=pcap - 1)
        vid = (base.gather(1, r) + tt - starts.gather(1, r)).clamp(0, st.n - 1)
        sc = torch.where(valid, S.gather(1, vid), neg)
        comb = torch.cat([run, sc], 1)
        top = torch.where(mask[None], comb[:, None, :], neg).topk(K, dim=2).values  # (B, c, K) desc
        kth_after = top[:, :, K - 1]
        kth_before = torch.cat([run[:, K - 1 : K], kth_after[:, :-1]], 1)
        inserted = (sc > kth_before) & valid
        ins_cum = ins[:, None] + inserted.cumsum(1)
        is_end = valid & (tt == cum.gather(1, r) - 1)
        if bool(is_end.any()):
            kth_list[rows_b[is_end], r[is_end]] = kth_after[is_end]
        if keep_feats:
            g0 = s // LOG_INT
            sel = slice(LOG_INT - 1, c, LOG_INT)
            tp = top[:, sel, :]
            v = -tp if st.metric == "l2" else tp
            vs = v.sort(dim=2).values
            mean = v.mean(2)
            var = (v * v).mean(2) - mean * mean
            ng = min(c // LOG_INT, G - g0)
            f = torch.stack(
                [
                    r[:, sel].float(),
                    tt[:, sel].float() + 1.0,
                    ins_cum[:, sel].float(),
                    first[:, None].expand(B, c // LOG_INT),
                    vs[:, :, 0], vs[:, :, K - 1], mean, var, vs[:, :, 2], vs[:, :, 4], vs[:, :, 6],
                ],
                2,
            )
            feats[:, g0 : g0 + ng] = f[:, :ng]
        run = top[:, -1, :]
        ins = ins_cum[:, -1]
    del S
    return {"pos": pos, "lq": lq, "cum": cum, "kth_list": kth_list, "feats": feats, "ord": ordt, "q": qt}


def recall_at(pos: Any, ndis: Any) -> Any:
    """(B, T) recall@10 after ndis distances, from truth positions (B, K)."""
    return (pos[:, None, :] < ndis[:, :, None]).sum(2).float() / K


# ------------------------------------------------------------------------------------------ DARTH
def darth_intervals(train_pos: np.ndarray, taus: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ipi, mpi per declared target from the training queries (darth_pipeline.cpp intervals())."""
    sp = np.sort(train_pos, axis=1)
    ipi, mpi, dists = [], [], []
    for tau in taus:
        j = int(np.ceil(round(tau * K, 6))) - 1  # recall >= tau needs j+1 true neighbours
        p = sp[:, j]
        ok = p < np.iinfo(np.int64).max // 8
        first = np.ceil((p[ok] + 1) / LOG_INT) * LOG_INT  # first logged observation with recall >= tau
        avg = float(first.mean())
        rnd = lambda v: max(1, int(LOG_INT * np.rint(np.rint(v) / LOG_INT)))  # noqa: E731
        ipi.append(rnd(avg / IPI_DIV))
        mpi.append(rnd(avg / MPI_DIV))
        dists.append(avg)
    return np.array(ipi), np.array(mpi), np.array(dists)


def darth_schedule(feats: Any, gb: TorchGBDT, lq: Any, taus: Any, ipi: Any, mpi: Any) -> tuple[Any, int]:
    """Stop ndis (B, T) of the adaptive-interval DARTH search for every declared target in taus.

    The predictor is evaluated only where some target's schedule calls it (deduplicated across
    targets), from the features at that 10th distance. Returns stops and the number of model calls."""
    import torch

    B, G, _ = feats.shape
    T = len(taus)
    dev = feats.device
    t = ipi[None, :].expand(B, T).clone()
    stop = torch.full((B, T), -1, dtype=torch.int64, device=dev)
    active = torch.ones((B, T), dtype=torch.bool, device=dev)
    lqe = lq[:, None].expand(B, T)
    calls = 0
    while True:
        over = active & (t > lqe)
        stop = torch.where(over, lqe, stop)
        active &= ~over
        idx = active.nonzero()
        if len(idx) == 0:
            break
        qi, ti = idx[:, 0], idx[:, 1]
        g = (t[qi, ti] // LOG_INT - 1).clamp(0, G - 1)
        key, inv = torch.unique(qi * G + g, return_inverse=True)
        pu = gb.predict(feats[key // G, key % G]).to(torch.float32).clamp(0.0, 1.0)
        calls += len(key)
        pred = pu[inv]
        tau = taus[ti]
        hit = pred >= tau
        stop[qi[hit], ti[hit]] = t[qi[hit], ti[hit]]
        active[qi[hit], ti[hit]] = False
        miss = ~hit
        diff = (tau[miss] - pred[miss]).clamp(min=0.0)
        iv = torch.floor(mpi[ti[miss]] + (ipi - mpi)[ti[miss]] * diff).to(torch.int64)
        iv = (((iv + LOG_INT - 1) // LOG_INT) * LOG_INT).clamp(min=LOG_INT)
        t[qi[miss], ti[miss]] += iv
    return stop, calls


# ------------------------------------------------------------------------------------------ Quake
def beta_tables(d: int) -> tuple[np.ndarray, np.ndarray]:
    from scipy.special import betainc

    x_l2 = np.linspace(0.0, 1.0, 1001)
    x_ip = np.linspace(0.0, 1.0, 100_001)
    return betainc((d + 1.0) / 2.0, 0.5, x_l2), betainc((d - 1.0) / 2.0, 0.5, x_ip)


def table_lookup(tab: Any, x: Any) -> Any:
    import torch

    n = tab.shape[0]
    xs = x.clamp(0.0, 1.0) * (n - 1)
    i = torch.floor(xs).to(torch.int64).clamp(0, n - 2)
    f = xs - i.to(xs.dtype)
    return tab[i] + f * (tab[i + 1] - tab[i])


def quake_profile(h: Any, radius: Any, sizes: Any, metric: str, tab_l2: Any, tab_ip: Any) -> Any:
    """compute_recall_profile (geometry.h) for rows of boundary distances h (R, M), with size scaling."""
    import torch

    eps = 1e-9
    M = h.shape[1]
    if metric == "l2":
        rr = radius[:, None]
        x = torch.sqrt((1.0 - (h / rr) ** 2).clamp(0.0, 1.0))
        vol = (0.5 * table_lookup(tab_l2, x)).clamp(0.0, 0.5)
        vol = torch.where(h.clamp(min=0.0) >= rr, torch.zeros_like(vol), vol)
        rad = radius
    else:
        rad = torch.acos(radius.clamp(-1.0, 1.0))
        th = rad[:, None]
        tt = (torch.tan(h) / torch.tan(th)).clamp(0.0, 1.0)
        al = torch.acos(tt)
        vol = 0.5 * table_lookup(tab_ip, torch.sin(al) ** 2)
        vol = torch.where(th >= (np.pi / 2) - h, torch.ones_like(vol), vol)
        vol = torch.where(h >= th, torch.zeros_like(vol), vol)
    vol[:, 0] = 0.0
    s1 = vol[:, 1:].sum(1, keepdim=True)
    norm = torch.where(s1 > eps, vol / s1.clamp(min=eps), torch.zeros_like(vol))
    norm[:, 0] = 0.0
    p0 = torch.prod(1.0 - norm[:, 1:], dim=1).clamp(0.0, 1.0)
    target = (1.0 - p0).clamp(0.0, 1.0)
    psum = norm[:, 1:].sum(1)
    ok = (target > eps) & (psum > eps)
    probs = torch.where(ok[:, None], norm * (target / psum.clamp(min=eps))[:, None], torch.zeros_like(norm))
    cs = probs[:, 1:].sum(1)
    fin = torch.where(cs > eps, target / cs.clamp(min=eps), torch.ones_like(cs))
    probs = torch.where(ok[:, None], probs * fin[:, None], probs)
    probs[:, 0] = p0
    probs = probs * torch.where(sizes > 0, sizes, torch.ones_like(sizes))
    S = probs.sum(1, keepdim=True)
    probs = torch.where(S > eps, probs / S.clamp(min=eps), torch.zeros_like(probs))
    zero_r = rad <= eps  # query exactly at the origin: all mass in P0
    if bool(zero_r.any()):
        probs[zero_r] = 0.0
        probs[zero_r, 0] = 1.0
    return probs


def quake_estimates(st: Store, blk: dict[str, Any], M: int, tab_l2: Any, tab_ip: Any) -> Any:
    """Recall estimate after each of the first M scanned lists (B, M); -inf where APS is skipped."""
    import torch

    q, ordt = blk["q"], blk["ord"]
    B = len(q)
    cand = ordt[:, :M]
    c0 = cand[:, :1]
    qc = (q[:, None, :] * st.cent[cand]).sum(2)  # (B, M)
    vnorm = torch.sqrt((st.c2[cand] + st.c2[c0] - 2 * st.cc[c0.expand(B, M), cand]).clamp(min=0.0))
    if st.metric == "l2":
        b = 0.5 * (st.c2[cand] - st.c2[c0])
        h = torch.abs(qc - qc[:, :1] - b) / (vnorm + 1e-12)
    else:
        s = (torch.abs(qc - qc[:, :1]) / torch.where(vnorm > 0, vnorm, torch.ones_like(vnorm))).clamp(0.0, 1.0)
        h = torch.asin(s)
    h[:, 0] = 0.0
    sizes = st.sizes_t[cand].to(torch.float32)
    kth = blk["kth_list"][:, :M]
    radius = torch.sqrt((-kth).clamp(min=0.0)) if st.metric == "l2" else kth
    prev = torch.full((B,), -1e6 if st.metric == "ip" else 1e6, dtype=torch.float32, device=q.device)
    probs = torch.zeros((B, M), dtype=torch.float32, device=q.device)
    est = torch.full((B, M), float("-inf"), dtype=torch.float32, device=q.device)
    for p in range(M):
        cur = radius[:, p]
        live = cur != 0
        pc = torch.abs(cur - prev) / cur
        rec = live & ((p == 0) | (pc > RECOMPUTE))
        if bool(rec.any()):
            idx = rec.nonzero()[:, 0]
            probs[idx] = quake_profile(h[idx], cur[idx], sizes[idx], st.metric, tab_l2, tab_ip)
            prev = torch.where(rec, cur, prev)
        e = probs[:, : p + 1].sum(1)
        est[:, p] = torch.where(live, e, torch.full_like(e, float("-inf")))
    return est


def first_reach(est: Any, taus: Any) -> Any:
    """Index of the first list whose estimate reaches tau, else the last candidate. (B, T)."""
    import torch

    reach = est[:, None, :] >= taus[None, :, None]
    M = est.shape[1]
    any_r = reach.any(2)
    return torch.where(any_r, reach.to(torch.int8).argmax(2), torch.full_like(any_r, M - 1, dtype=torch.int64))


# ------------------------------------------------------------------------------------------ job
def run_seed(name: str, seed: int) -> dict[str, Any]:
    import resource

    import faiss
    import lightgbm as lgb
    import torch

    import ivf_tune
    from ivf_tune.api import _split

    faiss.omp_set_num_threads(THREADS)
    torch.set_num_threads(THREADS)
    dev = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    fit_q, test, metric = load_queries(name)
    index = faiss.read_index(str(CACHE / f"{tag(name, seed)}.index"))
    backend = ivf_tune.as_backend(index)
    part = backend.partition
    tuning = ivf_tune.Tuning.load(CACHE / f"{tag(name, seed)}.tuning.npz")
    truth = np.load(CACHE / f"{name}.truth.npz")
    _, chk, fit_rows = _split(len(fit_q), FIT_HOLDOUT, FIT_MAX, seed)
    chk, fit_rows = np.sort(chk), np.sort(fit_rows)
    assert len(chk) == tuning.report.check_queries and len(fit_rows) == tuning.report.fit_queries
    rng = np.random.default_rng(seed)
    train_rows = np.sort(rng.choice(fit_rows, min(N_TRAIN, len(fit_rows)), replace=False))
    sweep = np.load(CACHE / f"{tag(name, seed)}.sweep.npz")
    hits_c, work_c = sweep["hits_centroids"], sweep["work_centroids"]
    test_truth = truth["test"]
    if SMOKE:
        train_rows, chk = train_rows[:SMOKE], chk[:SMOKE]
        test, test_truth, hits_c = test[:SMOKE], test_truth[:SMOKE], hits_c[:SMOKE]
    rec_c = sweep["hits_centroids"].mean(0) / K
    nprobe99 = int(np.nonzero(rec_c >= 0.99)[0][0]) + 1
    pcap = min(NLIST, nprobe99 + EXTRA_PROBES)
    st = Store(index, metric, dev)
    assert np.array_equal(st.sizes, part.sizes.astype(np.int64))
    tab_l2, tab_ip = (torch.as_tensor(t, dtype=torch.float32, device=dev) for t in beta_tables(st.d))
    budget_bytes = 3.0e9
    gmax = (int(np.sort(st.sizes)[::-1][:pcap].sum()) + LOG_INT - 1) // LOG_INT
    B = int(max(64, min(1024, budget_bytes // (4 * (st.n + 11 * gmax)))))
    timings: dict[str, float] = {}

    # ---- training observations (DARTH) ------------------------------------------------------
    t1 = time.perf_counter()
    xs = np.ascontiguousarray(fit_q[train_rows])
    order = order_from_scores(part.scores(xs))
    tr_truth = truth["fit"][train_rows]
    X_tr, y_tr, pos_tr = [], [], []
    for s in range(0, len(xs), B):
        e = min(len(xs), s + B)
        blk = scan_block(st, xs[s:e], order[s:e], tr_truth[s:e], pcap, keep_feats=True)
        gq = (blk["lq"] // LOG_INT).clamp(min=1)
        u = torch.rand((e - s, OBS_PER_QUERY), generator=torch.Generator(device=dev).manual_seed(seed * 1000 + s), device=dev)
        g = (u * gq[:, None]).to(torch.int64).clamp(max=blk["feats"].shape[1] - 1)
        f = blk["feats"].gather(1, g[:, :, None].expand(-1, -1, 11))
        nd = (g + 1) * LOG_INT
        y = recall_at(blk["pos"], nd)
        X_tr.append(f.reshape(-1, 11).cpu().numpy())
        y_tr.append(y.reshape(-1).cpu().numpy())
        pos_tr.append(blk["pos"].cpu().numpy())
        del blk
    X_tr = np.round(np.concatenate(X_tr).astype(np.float64), 6)
    y_tr = np.concatenate(y_tr).astype(np.float64)
    pos_tr = np.concatenate(pos_tr)
    timings["train_scan_s"] = time.perf_counter() - t1
    t1 = time.perf_counter()
    booster = lgb.train(LGB_PARAMS, lgb.Dataset(X_tr, label=y_tr), num_boost_round=N_ROUNDS)
    timings["train_fit_s"] = time.perf_counter() - t1
    train_r2 = float(1 - np.mean((booster.predict(X_tr, num_threads=THREADS) - y_tr) ** 2) / np.var(y_tr))
    gb = TorchGBDT(booster, dev)
    samp = X_tr[rng.choice(len(X_tr), 20_000, replace=False)]
    gpu_vs_lgb = float(np.abs(gb.predict(torch.as_tensor(samp, device=dev)).cpu().numpy() - booster.predict(samp)).max())
    assert gpu_vs_lgb < 1e-6, gpu_vs_lgb
    ipi, mpi, dists_rt = darth_intervals(pos_tr, DARTH_TAUS)
    del X_tr, y_tr

    # ---- check and test: DARTH stops for every declared tau, Quake estimates for every f_M ------
    taus_d = torch.as_tensor(DARTH_TAUS, dtype=torch.float32, device=dev)
    taus_q = torch.as_tensor(QUAKE_TAUS, dtype=torch.float32, device=dev)
    ipi_t = torch.as_tensor(ipi, device=dev)
    mpi_t = torch.as_tensor(mpi, device=dev)
    Ms = {fm: max(int(NLIST * fm), 1) for fm in QUAKE_FM}
    Ms["cap"] = pcap  # every list the scan covers: lets the tuned rule reach 0.99
    assert max(Ms.values()) <= pcap
    fms = list(Ms)
    out: dict[str, dict[str, np.ndarray]] = {}
    r2_rows: dict[str, list[np.ndarray]] = {}
    model_calls: dict[str, int] = {}
    for split, x, tr in (("check", np.ascontiguousarray(fit_q[chk]), truth["fit"][chk]), ("test", test, test_truth)):
        t1 = time.perf_counter()
        order = order_from_scores(part.scores(x))
        acc: dict[str, list[np.ndarray]] = {}
        for s in range(0, len(x), B):
            e = min(len(x), s + B)
            blk = scan_block(st, x[s:e], order[s:e], tr[s:e], pcap, keep_feats=True)
            Bb, G, _ = blk["feats"].shape
            gq = (blk["lq"] // LOG_INT).clamp(min=1)
            g = (torch.rand((Bb, 50), device=dev) * gq[:, None]).to(torch.int64)
            yy = recall_at(blk["pos"], (g + 1) * LOG_INT)
            pp = gb.predict(blk["feats"][torch.arange(Bb, device=dev)[:, None].expand(Bb, 50), g].reshape(-1, 11)).clamp(0, 1)
            r2_rows.setdefault(split, []).append(torch.stack([pp.reshape(-1).float(), yy.reshape(-1)], 1).cpu().numpy())
            stop, ncalls = darth_schedule(blk["feats"], gb, blk["lq"], taus_d, ipi_t, mpi_t)
            model_calls[split] = model_calls.get(split, 0) + ncalls
            acc.setdefault("darth_ndis", []).append(stop.cpu().numpy().astype(np.int32))
            acc.setdefault("darth_recall", []).append((recall_at(blk["pos"], stop) * K).round().to(torch.uint8).cpu().numpy())
            # list-end recall from positions (checked against the cached sweep on test)
            cum = blk["cum"]
            hl = recall_at(blk["pos"], cum) * K
            for fm, M in Ms.items():
                est = quake_estimates(st, blk, M, tab_l2, tab_ip)
                p = first_reach(est, taus_q)
                acc.setdefault(f"quake{fm}_lists", []).append((p + 1).to(torch.int16).cpu().numpy())
                acc.setdefault(f"quake{fm}_recall", []).append(hl.gather(1, p).round().to(torch.uint8).cpu().numpy())
                acc.setdefault(f"quake{fm}_ndis", []).append(cum.gather(1, p).to(torch.int32).cpu().numpy())
            if split == "test":
                acc.setdefault("listend_hits", []).append(hl[:, :pcap].round().to(torch.uint8).cpu().numpy())
            del blk
        out[split] = {k: np.concatenate(v) for k, v in acc.items()}
        timings[f"{split}_s"] = time.perf_counter() - t1
    # sanity: positions reproduce the cached sweep's hits at every list end below pcap
    sweep_check = int(np.abs(out["test"].pop("listend_hits").astype(np.int16) - hits_c[:, :pcap].astype(np.int16)).max())
    assert sweep_check == 0, f"scan order differs from the sweep: {sweep_check}"
    r2 = {}
    for sp, v in r2_rows.items():
        a = np.concatenate(v)
        r2[sp] = float(1 - np.mean((a[:, 0] - a[:, 1]) ** 2) / np.var(a[:, 1]))

    # ---- selection (check) and test per-query work / recall --------------------------------------
    nl = NLIST
    sel: dict[str, Any] = {}
    per_q: dict[str, np.ndarray] = {}

    def pick(work_m: np.ndarray, rec_m: np.ndarray, t: float) -> int | None:
        ok = np.nonzero(rec_m >= t)[0]
        return int(ok[np.argmin(work_m[ok])]) if len(ok) else None

    ch, te = out["check"], out["test"]
    d_work_c = (nl + ch["darth_ndis"]).mean(0)
    d_rec_c = ch["darth_recall"].mean(0) / K
    for t in TARGETS:
        key = f"{t:.2f}"
        j_decl = int(np.argmin(np.abs(DARTH_TAUS - t)))
        j_tune = pick(d_work_c, d_rec_c, t)
        for meth, j in (("darth_declared", j_decl), ("darth_tuned", j_tune)):
            if j is None:
                continue
            per_q[f"{key}.{meth}.work"] = (nl + te["darth_ndis"][:, j]).astype(np.float64)
            per_q[f"{key}.{meth}.recall"] = te["darth_recall"][:, j].astype(np.float64) / K
            sel[f"{key}.{meth}"] = {"tau": float(DARTH_TAUS[j]), "ipi": int(ipi[j]), "mpi": int(mpi[j]),
                                    "check_recall": float(d_rec_c[j]), "check_work": float(d_work_c[j])}
        best = None
        for fm in fms:
            w = (nl + ch[f"quake{fm}_ndis"]).mean(0)
            r = ch[f"quake{fm}_recall"].mean(0) / K
            j = pick(w, r, t)
            if j is not None and (best is None or w[j] < best[2]):
                best = (fm, j, float(w[j]), float(r[j]))
        jq = int(np.argmin(np.abs(QUAKE_TAUS - t)))
        fm0 = QUAKE_DEFAULT_FM
        wq0, rq0 = (nl + ch[f"quake{fm0}_ndis"]).mean(0), ch[f"quake{fm0}_recall"].mean(0) / K
        for meth, choice in (("quake_declared", (fm0, jq, float(wq0[jq]), float(rq0[jq]))), ("quake_tuned", best)):
            if choice is None:
                continue
            fm, j, cw, cr = choice
            per_q[f"{key}.{meth}.work"] = (nl + te[f"quake{fm}_ndis"][:, j]).astype(np.float64)
            per_q[f"{key}.{meth}.recall"] = te[f"quake{fm}_recall"][:, j].astype(np.float64) / K
            sel[f"{key}.{meth}"] = {"tau": float(QUAKE_TAUS[j]), "f_M": fm, "candidates": Ms[fm],
                                    "check_recall": cr, "check_work": cw,
                                    "mean_lists": float(te[f"quake{fm}_lists"][:, j].mean())}
    # recall reachable by Quake's candidate set (scan all candidates), test
    quake_ceiling = {str(fm): float(te[f"quake{fm}_recall"][:, -1].mean() / K) for fm in fms}
    np.savez_compressed(out_dir() / f"v{VERSION}.{tag(name, seed)}.npz", **per_q)
    res = {
        "dataset": name, "index_seed": seed, "pcap_lists": pcap, "block": B,
        "selection": sel,
        "darth": {"train_queries": int(len(train_rows)), "train_rows": int(len(train_rows) * OBS_PER_QUERY),
                  "train_r2_recall": train_r2, "check_r2_recall_sampled": r2["check"], "test_r2_recall_sampled": r2["test"],
                  "model_calls": model_calls, "gpu_vs_lightgbm_maxabs": gpu_vs_lgb,
                  "trees": gb.ntrees, "max_depth": gb.depth,
                  "dists_rt": {f"{t:.4f}": float(v) for t, v in zip(DARTH_TAUS, dists_rt)}},
        "quake_recall_ceiling_test": quake_ceiling,
        "curves_test": {
            "darth": {"tau": DARTH_TAUS.tolist(), "recall": (te["darth_recall"].mean(0) / K).tolist(), "work": (nl + te["darth_ndis"].mean(0)).tolist()},
            **{f"quake{fm}": {"tau": QUAKE_TAUS.tolist(), "recall": (te[f"quake{fm}_recall"].mean(0) / K).tolist(),
                               "work": (nl + te[f"quake{fm}_ndis"].mean(0)).tolist()} for fm in fms},
        },
        "sweep_check_maxdiff": sweep_check,
        "timings_s": timings,
        "seconds": time.perf_counter() - t0,
        "peak_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
        "peak_vram_mb": torch.cuda.max_memory_allocated() / 2**20,
        "code_hash": code_hash(SOURCES),
        "versions": {"torch": torch.__version__, "lightgbm": lgb.__version__},
    }
    (out_dir() / f"v{VERSION}.{tag(name, seed)}.json").write_text(json.dumps(rounded(res), indent=1))
    return res


def load(name: str, seed: int) -> tuple[dict[str, Any], Any] | None:
    f = out_dir() / f"v{VERSION}.{tag(name, seed)}.json"
    if not (f.exists() and f.with_suffix(".npz").exists()):
        return None
    return json.loads(f.read_text()), np.load(f.with_suffix(".npz"))


# ------------------------------------------------------------------------------------------ summary
def interp_rows_to(recall: np.ndarray, value: np.ndarray, target: np.ndarray) -> np.ndarray:
    from learned_stop import interp_rows_to as f

    return f(recall, value, target)


def summarize(datasets: list[str], t0: float, load0: Any) -> None:
    from reanalyse import load_stop

    deployable = json.loads((RESULTS / "deployable-at-achieved.json").read_text())["mean"]
    learned = json.loads((RESULTS / "learned-stop-nlist1024.json").read_text())["results"]
    from learned_stop import load as load_learned

    NEW = ("darth_declared", "darth_tuned", "quake_declared", "quake_tuned")
    data: dict[str, Any] = {}
    for name in datasets:
        runs = {s: load(name, s) for s in INDEX_SEEDS}
        stops = {s: load_stop(name, s) for s in INDEX_SEEDS}
        lruns = {s: load_learned(name, s) for s in INDEX_SEEDS}
        has_bias = "laet_gbdt_ivf_tune" in lruns[INDEX_SEEDS[0]][0]["targets"]["0.95"]
        curves = {}
        for s in INDEX_SEEDS:
            sw = np.load(CACHE / f"{tag(name, s)}.sweep.npz")
            h, w = sw["hits_centroids"], sw["work_centroids"]
            counts = boot_counts(len(h))
            curves[s] = (h.mean(0) / K, w.mean(0), counts @ h.astype(np.float32) / (len(h) * K), counts @ w / len(h), counts)
        for t in TARGETS:
            key = f"{t:.2f}"
            row: dict[str, Any] = {}
            # oracle (stopping.py, test truth: a ceiling)
            o = [stops[s][0]["targets"][key]["oracle_centroids"]["change"] for s in INDEX_SEEDS]
            c = two_level_ci({s: stops[s][1][key]["oracle_centroids"] for s in INDEX_SEEDS})["ci95_two_level"]
            row["oracle"] = {"change": float(np.mean(o)), "ci95": c, "recall": t, "seeds": o}
            for m, src in (("patience", "patience_centroids_tuned"), ("patience_bias", "patience_ivf_tune_tuned")):
                if m == "patience_bias" and not has_bias:
                    row[m] = None
                    continue
                dep = deployable[name][key][src]
                row[m] = {"change": dep["vs_fixed_centroids_at_achieved"], "ci95": dep["ci95_vs_c"], "recall": dep["recall"],
                          "seeds": dep["seeds_vs_c"], "note": "recall held at full-sample r in its CI (reanalyse.py deployable)"}
            for m, src in (("laet", "laet_gbdt_centroids_tuned"), ("laet_bias", "laet_gbdt_ivf_tune_tuned")):
                if src not in learned[name][key]:
                    row[m] = None
                    continue
                e = learned[name][key][src]
                rr = np.mean([lruns[s][0]["targets"][key][src]["recall"] for s in INDEX_SEEDS])
                row[m] = {"change": e["change"], "ci95": e["ci95_two_level"], "recall": float(rr), "seeds": e["seeds"]}
            for m in NEW:
                if f"{key}.{m}.work" not in runs[INDEX_SEEDS[0]][1].files:
                    row[m] = None
                    continue
                pts, bt, recs, sel = [], {}, [], []
                for s in INDEX_SEEDS:
                    z = runs[s][1]
                    w, r = z[f"{key}.{m}.work"], z[f"{key}.{m}.recall"]
                    rc, wc, brc, bwc, counts = curves[s]
                    fc = interp_at(rc, wc, float(r.mean()))
                    pts.append(float(w.mean()) / fc - 1 if fc else float("nan"))
                    rb = counts @ r / len(r)
                    bt[s] = (counts @ w) / len(w) / interp_rows_to(brc, bwc, rb) - 1
                    recs.append(float(r.mean()))
                    sel.append(runs[s][0]["selection"][f"{key}.{m}"])
                row[m] = {"change": float(np.mean(pts)), "ci95": two_level_ci(bt)["ci95_two_level"], "recall": float(np.mean(recs)),
                          "seeds": pts, "selection": sel}
            oc = row["oracle"]["change"]
            for m, e in row.items():
                if e is not None and m != "oracle":
                    e["oracle_headroom_share"] = e["change"] / oc if oc else None
            data.setdefault(name, {})[key] = row

    def cell(e: dict[str, Any] | None, share: bool = True) -> str:
        if e is None:
            return "-"
        s = f"{fmt_pct(e['change'])} [{fmt_pct(e['ci95'][0])}, {fmt_pct(e['ci95'][1])}] ({e['recall']:.3f})"
        if share and e.get("oracle_headroom_share") is not None:
            s += f" {100 * e['oracle_headroom_share']:.0f}%"
        return s

    md = [
        "# DARTH-style and Quake-APS-style stopping vs patience, LAET-style and the oracle (1,024 lists)",
        "",
        "Work change vs fixed nprobe (centroid order) at the test recall each rule actually reached (in parentheses), "
        "mean of index seeds 0-2, 95% two-level (seed x query) bootstrap interval, then the share of the oracle's "
        "saving the rule recovers. Oracle: per-query budget chosen with the test truth at exactly the target (a "
        "ceiling, = 100%). Tuned rules are tuned on ivf-tune's check slice; *declared* rows run the published rule "
        "with its threshold set to the target and no tuning. DARTH-style and Quake-APS-style are reimplementations "
        "on our fixed index (see darth_quake.py); patience+bias is patience in ivf-tune's biased order (no biases "
        "were kept on NYTimes). No test query is used for training or tuning.",
        "",
        "| Dataset | Target | Patience | Patience+bias | LAET-style | DARTH-style (declared) | DARTH-style (tuned) | Quake-APS-style (declared) | Quake-APS-style (tuned) | Oracle |",
        "|---|---:|---|---|---|---|---|---|---|---|",
    ]
    for name in datasets:
        for t in TARGETS:
            key = f"{t:.2f}"
            r = data[name][key]
            o = r["oracle"]
            md.append(
                f"| {name} | {key} | {cell(r['patience'])} | {cell(r['patience_bias'])} | {cell(r['laet'])} | "
                f"{cell(r['darth_declared'])} | {cell(r['darth_tuned'])} | {cell(r['quake_declared'])} | "
                f"{cell(r['quake_tuned'])} | {fmt_pct(o['change'])} [{fmt_pct(o['ci95'][0])}, {fmt_pct(o['ci95'][1])}] |"
            )
    md += ["", "## Settings chosen (mean over seeds) and model fit", "",
           "| Dataset | Target | DARTH tuned Rt | Quake tuned (f_M, threshold) | Quake declared mean lists | Quake ceiling f_M=0.10 |",
           "|---|---:|---:|---|---:|---:|"]
    for name in datasets:
        runs = {s: load(name, s)[0] for s in INDEX_SEEDS}
        for t in TARGETS:
            key = f"{t:.2f}"
            dt = [runs[s]["selection"].get(f"{key}.darth_tuned", {}).get("tau") for s in INDEX_SEEDS]
            qt = [(runs[s]["selection"].get(f"{key}.quake_tuned", {}).get("f_M"), runs[s]["selection"].get(f"{key}.quake_tuned", {}).get("tau")) for s in INDEX_SEEDS]
            ql = np.mean([runs[s]["selection"][f"{key}.quake_declared"]["mean_lists"] for s in INDEX_SEEDS])
            ceil = np.mean([runs[s]["quake_recall_ceiling_test"]["0.1"] for s in INDEX_SEEDS])
            md.append(f"| {name} | {key} | {dt} | {qt} | {ql:.1f} | {ceil:.3f} |")
    md += ["", "| Dataset | DARTH train R^2 (recall) | DARTH check / test R^2 (sampled) | seconds per seed |", "|---|---:|---:|---:|"]
    for name in datasets:
        runs = {s: load(name, s)[0] for s in INDEX_SEEDS}
        md.append(
            f"| {name} | {np.mean([runs[s]['darth']['train_r2_recall'] for s in INDEX_SEEDS]):.3f} | "
            f"{np.mean([runs[s]['darth']['check_r2_recall_sampled'] for s in INDEX_SEEDS]):.3f} / "
            f"{np.mean([runs[s]['darth']['test_r2_recall_sampled'] for s in INDEX_SEEDS]):.3f} | "
            f"{np.mean([runs[s]['seconds'] for s in INDEX_SEEDS]):.0f} |"
        )
    payload = {
        "config": {"nlist": NLIST, "version": VERSION, "n_train": N_TRAIN, "obs_per_query": OBS_PER_QUERY, "log_interval": LOG_INT,
                   "ipi_div": IPI_DIV, "mpi_div": MPI_DIV, "lgb_params": LGB_PARAMS, "n_rounds": N_ROUNDS,
                   "darth_taus": [float(DARTH_TAUS[0]), float(DARTH_TAUS[-1]), len(DARTH_TAUS)],
                   "quake_fm": list(QUAKE_FM), "quake_taus": [float(QUAKE_TAUS[0]), float(QUAKE_TAUS[-1]), len(QUAKE_TAUS)],
                   "recompute_threshold": RECOMPUTE,
                   "sources": {"darth": "github.com/MChatzakis/DARTH (MIT)", "quake": "github.com/marius-team/quake (MIT)"},
                   "implementation": "reimplementation in this harness (not the authors' binaries)"},
        "results": data,
        "per_seed": {f"{n}.seed{s}": {k: v for k, v in load(n, s)[0].items() if k != "curves_test"} for n in datasets for s in INDEX_SEEDS},
        "provenance": provenance(t0, {"code_hash": code_hash(SOURCES)}, load0),
    }
    (RESULTS / "darth-quake.json").write_text(json.dumps(rounded(payload), indent=1) + "\n")
    (RESULTS / "darth-quake.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="*", default=list(DEFAULT_DATASETS))
    ap.add_argument("--seeds", default=",".join(map(str, INDEX_SEEDS)))
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()
    out_dir().mkdir(parents=True, exist_ok=True)
    t0, load0 = time.perf_counter(), os.getloadavg()
    seeds = [int(s) for s in args.seeds.split(",")]
    if not args.summarize_only:
        for n in args.datasets:
            for s in seeds:
                if load(n, s) is not None:
                    print(f"  {n} seed{s}: cached", flush=True)
                    continue
                r = run_seed(n, s)
                print(f"  {n} seed{s}: {r['seconds']:.0f}s {r['timings_s']}, peak RSS {r['peak_rss_gb']:.1f} GB, "
                      f"VRAM {r['peak_vram_mb']:.0f} MB, block {r['block']}", flush=True)
    if not SMOKE and all(load(n, s) is not None for n in args.datasets for s in INDEX_SEEDS):
        summarize(args.datasets, t0, load0)


if __name__ == "__main__":
    main()
