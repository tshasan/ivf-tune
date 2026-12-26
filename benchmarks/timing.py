"""Time Faiss centroid routing against ivf_tune on the indexes prepare.py saved. Run alone: side-by-side
jobs share L3 and memory bandwidth, and the tuned arm scans less, so contention would bias the comparison.

Arms, all at the probe counts that bracket each recall target:
  faiss      index.search
  zero_bias  ivf_tune's code path with every bias at zero: the same lists as `faiss`, so it measures
             the code-path overhead and leaves `ivf_tune` vs `zero_bias` as the routing effect
  ivf_tune   ivf_tune.search with the fitted tuning

v2 (results/raw/timing-{t}t-v2/): before each index the run waits for an idle machine (1-min load
< 0.5 and other processes under FOREIGN_LIMIT of all CPUs, else exit 3). Each repeat records the CPU
seconds other processes used during it (/proc/stat minus this process); a repeat above
FOREIGN_LIMIT is discarded and redone, at most MAX_TRIES times, then kept and flagged.
"""

from __future__ import annotations

import argparse
import os
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--threads", type=int, default=1)
ap.add_argument("--cpus", default="", help="comma-separated CPU ids to pin to")
ap.add_argument("--repeats", type=int, default=7)
ap.add_argument("--seeds", default="", help="comma-separated index seeds (default: all)")
ap.add_argument("--out-suffix", default="-v2", help="results/raw/timing-{threads}t{suffix}/")
ap.add_argument("datasets", nargs="*")
ARGS = ap.parse_args()
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = str(ARGS.threads)  # before numpy and faiss start their thread pools

import gc  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import faiss  # noqa: E402
import numpy as np  # noqa: E402

import ivf_tune  # noqa: E402
from ivf_tune._eval import per_query_recall  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    CACHE,
    DATASETS,
    INDEX_SEEDS,
    NPROBES,
    RESULTS,
    TARGETS,
    ForeignCPU,
    K,
    bracket,
    idle_guard,
    load,
    provenance,
    tag,
)

ARMS = ("faiss", "zero_bias", "ivf_tune")
CALL_SECONDS, MIN_QUERIES = 0.6, 1000  # costly calls use a random subset of at least MIN_QUERIES
FOREIGN_LIMIT, MAX_TRIES, RETRY_WAIT = 0.04, 5, 30.0  # share of all CPUs other processes may use during one repeat


def rss_bytes() -> int:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("no VmRSS")


def read(path: str) -> str:
    try:
        return Path(path).read_text().strip()
    except OSError:
        return ""


def environment() -> dict[str, Any]:
    cpuinfo = read("/proc/cpuinfo").splitlines()
    return {
        "cpu": next((x.split(":", 1)[1].strip() for x in cpuinfo if "model name" in x), ""),
        "logical_cpus": os.cpu_count(),
        "kernel": platform.release(),
        "governor": read("/sys/devices/system/cpu/cpufreq/policy0/scaling_governor"),
        "boost": read("/sys/devices/system/cpu/cpufreq/boost"),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "faiss": faiss.__version__,
        "ivf_tune": ivf_tune.__version__,
        "threads": ARGS.threads,
        "pinned_cpus": ARGS.cpus,
    }


def time_index(name: str, seed: int) -> dict[str, Any]:
    t = tag(name, seed)
    sweep = np.load(CACHE / f"{t}.sweep.npz")
    hits = {"centroids": sweep["hits_centroids"], "ivf_tune": sweep["hits_ivf_tune"]}
    picks = {j for target in TARGETS for h in hits.values() for j in bracket(h.mean(0) / K, target) or ()}
    nprobes = [NPROBES[j] for j in sorted(picks)]

    _, _, test_all, _ = load(name)
    truth_all = np.load(CACHE / f"{name}.truth.npz")["test"]
    index = faiss.read_index(str(CACHE / f"{t}.index"))
    tuning = ivf_tune.Tuning.load(CACHE / f"{t}.tuning.npz")
    backend = ivf_tune.as_backend(index)
    part = backend.partition
    zero = part.zero_bias()

    def call(arm: str, p: int, x: Any) -> Any:
        if arm == "faiss":
            params = faiss.SearchParametersIVF()
            params.nprobe = p
            return index.search(x, K, params=params)[1]
        if arm == "zero_bias":
            lists, coarse = part.route(x, p, zero)
            return backend.search_lists(x, lists, coarse, K)[1]
        return ivf_tune.search(index, tuning, x, K, nprobe=p)[1]

    index.search(test_all[:200], K)  # load the index before measuring the tuning's memory
    rss0 = rss_bytes()
    ivf_tune.search(index, tuning, test_all[:200], K)
    extra_rss = rss_bytes() - rss0

    calls = [(arm, p) for arm in ARMS for p in nprobes]
    per_query = 0.0
    for arm, p in calls:
        w0 = time.perf_counter()
        call(arm, p, test_all[:200])
        per_query = max(per_query, (time.perf_counter() - w0) / 200)
    m = int(np.clip(CALL_SECONDS / max(per_query, 1e-9), MIN_QUERIES, len(test_all)))
    rows = np.sort(np.random.default_rng(seed).choice(len(test_all), m, replace=False))
    test, truth = np.ascontiguousarray(test_all[rows]), truth_all[rows]

    # Discarded warmup; also checks every arm returns the recall prepare.py recorded for these rows.
    recall: dict[str, float] = {}
    for arm, p in calls:
        r = float(per_query_recall(call(arm, p, test), truth).mean())
        expect = float(hits["ivf_tune" if arm == "ivf_tune" else "centroids"][rows, p - 1].mean() / K)
        if abs(r - expect) > 1e-3:
            raise RuntimeError(f"{t} {arm} nprobe {p}: recall {r:.4f}, prepare.py recorded {expect:.4f}")
        recall[f"{arm}@{p}"] = r

    rng = np.random.default_rng(1000 + seed)
    cpu: dict[str, list[float]] = {f"{a}@{p}": [] for a, p in calls}
    wall: dict[str, list[float]] = {f"{a}@{p}": [] for a, p in calls}
    guard = idle_guard(load_limit=0.5, foreign_limit=FOREIGN_LIMIT)
    load_before = read("/proc/loadavg")
    t_start = time.perf_counter()
    repeats: list[dict[str, Any]] = []
    gc.disable()
    try:
        for _ in range(ARGS.repeats):
            for attempt in range(1, MAX_TRIES + 1):
                fc = ForeignCPU()
                fc.start()
                c_rep: dict[str, float] = {}
                w_rep: dict[str, float] = {}
                for i in rng.permutation(len(calls)):  # fresh order each repeat (and each retry)
                    arm, p = calls[i]
                    c0, w0 = time.process_time(), time.perf_counter()
                    call(arm, p, test)
                    w1, c1 = time.perf_counter(), time.process_time()
                    c_rep[f"{arm}@{p}"] = c1 - c0
                    w_rep[f"{arm}@{p}"] = w1 - w0
                f = fc.stop()
                ok = f["foreign_share"] <= FOREIGN_LIMIT
                if ok or attempt == MAX_TRIES:
                    break
                repeats.append({**f, "attempt": attempt, "kept": False, "loadavg": list(os.getloadavg())})
                time.sleep(RETRY_WAIT)  # let the other process's burst pass
            repeats.append({**f, "attempt": attempt, "kept": True, "flagged": not ok, "loadavg": list(os.getloadavg())})
            for key in c_rep:
                cpu[key].append(c_rep[key])
                wall[key].append(w_rep[key])
    finally:
        gc.enable()
    return {
        "dataset": name,
        "index_seed": seed,
        "routing": tuning.report.routing.value if tuning.report else None,
        "test_queries": len(test),
        "test_rows_seed": seed,
        "nprobes": nprobes,
        "recall": recall,
        "repeats": ARGS.repeats,
        "cpu_seconds": cpu,
        "wall_seconds": wall,
        "tuning_extra_rss_bytes": int(extra_rss),
        "tuning_file_bytes": int(tuning.bias.nbytes),
        "loadavg_before": load_before,
        "loadavg_after": read("/proc/loadavg"),
        "seconds": time.perf_counter() - t_start,
        "idle_guard": guard,
        "repeat_foreign_cpu": repeats,
        "flagged_repeats": sum(1 for r in repeats if r.get("flagged")),
        "provenance": provenance(t_start, {"threads": ARGS.threads, "pinned_cpus": ARGS.cpus}),
    }


def main() -> None:
    if ARGS.cpus:
        os.sched_setaffinity(0, {int(c) for c in ARGS.cpus.split(",")})
    faiss.omp_set_num_threads(ARGS.threads)
    out_dir = RESULTS / "raw" / f"timing-{ARGS.threads}t{ARGS.out_suffix}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "environment.json").write_text(json.dumps(environment(), indent=1) + "\n")
    seeds = [int(x) for x in ARGS.seeds.split(",")] if ARGS.seeds else INDEX_SEEDS
    for name in ARGS.datasets or DATASETS:
        for seed in seeds:
            out = out_dir / f"{tag(name, seed)}.json"
            if out.exists():
                print(f"{out.name}: cached", flush=True)
                continue
            r = time_index(name, seed)
            out.write_text(json.dumps(r, indent=1) + "\n")
            print(
                f"{out.name}: {len(r['nprobes'])} nprobes x 3 arms x {r['repeats']} in {r['seconds']:.0f}s, "
                f"guard waited {r['idle_guard']['waited_s']:.0f}s, flagged repeats {r['flagged_repeats']}",
                flush=True,
            )


if __name__ == "__main__":
    main()
