# Benchmarks

Faiss IVF-Flat routed by its centroids vs the same index routed by ivf-tune, compared at equal recall@10 on test queries the fit never sees. Results are in [`results/`](results/); the main table is in the [README](../README.md#results).

```sh
benchmarks/download.sh                       # about 3.2 GB into benchmarks/data/
uv run --group bench python benchmarks/run.py
```

About an hour on a 12-thread desktop. Each step is resumable. Leave the machine idle during `timing.py`; the idle guard records its mode and any flagged repeats.

## Data

| Dataset | Stored vectors | Fit queries | Test queries |
|---|---|---|---|
| Text-to-Image-1M | first 1M image vectors | 50,000 text training queries | first 10,000 public text queries |
| DEEP-1M | first 1M | 50,000 training queries, minus 2 that duplicate a test query | 10,000 public queries |
| MS Turing-1M | first 1M | 50,000 from `query100K` | `testQuery10K` |
| MS SpaceV-1M | first 1M (int8) | the other 18,945 public queries, minus 371 duplicates of test queries | 10,000 random public queries |
| SIFT, GloVe-100, NYTimes-256 | ann-benchmarks base, minus 50,000 random rows | those 50,000 rows | official test queries |

Fit and test queries never overlap. [`common.py`](common.py) loads every dataset. Across the seven benchmarks the stored-vector counts run from 240,000 (NYTimes-256) to 1,133,514 (GloVe-100); SIFT-1M has 950,000 after the 50,000-row fit holdout, and the other four have 1,000,000.

## Method

Indexes are IVF-Flat with 1,024 lists, built with k-means seeds 0, 1 and 2; the ablation also uses nlist 4,096. Each is fitted with `ivf_tune.fit` at default settings and target 0.95 recall@10, on the fit queries only.

Work is centroid scores plus vectors scanned per query. It is reported at exactly 0.90, 0.95 and 0.99 recall, interpolated along a sweep of every probe count from 1 to nlist.

Recall at p probes is the share of a query's true top 10 whose lists are among its first p. For IVF-Flat this is search recall. Real searches check it on every index at 1, 2, 4, …, 64 probes and at the chosen probe counts; the largest gap is 1e-5, or 0.004 on NYTimes, whose differing results, where checked, all tie the 10th neighbor's distance.

Intervals are 95% two-level paired bootstraps (2,000 resamples): each resample draws the three index seeds with replacement and one resample of the test queries, shared by both routers and all methods. The older query-only interval (seeds averaged first) is kept beside it in the JSON. With three seeds the seed level is coarse; the per-seed values are listed too.

Every timed stage waits for the idle-machine guard: 1-minute load below 0.5 and other processes under 3-4% of all CPUs over 15 s, or, after 5 minutes, load below 1.0 with other processes under 2% over 30 s (the load average also counts the run's own just-finished work and short desktop bursts). It refuses after 20 minutes. Each timed repeat records the CPU seconds other processes used during it (`/proc/stat` minus the run's own); a repeat above 4% is redone after 30 s, up to 5 times, then kept and flagged. The guard mode, per-repeat foreign CPU and load are in each raw timing file and in the impact reports.

Timing runs alone, after all other work. It runs on one thread pinned to core 5 with its SMT sibling idle and BLAS at one thread, then on every thread. Each call searches one batch. Calls run in a fresh random order for each of 7 repeats, after a discarded warmup, with garbage collection off. A third arm runs ivf-tune's code path with zero biases, which separates the routing effect from code-path overhead.

## Files

| File | Does |
|---|---|
| `prepare.py` | Ground truth, indexes, fits, per-query sweeps (parallel) |
| `ablations.py` | Size-penalty baseline, fit-sample size, query shift; `grid`: 28 pre-registered arms → `results/arm-grid.{json,md}` |
| `timing.py` | CPU and wall time → `results/raw/timing-{1,12}t-v2/` (the first run, under load, stays in `timing-{1,12}t/`) |
| `summarize.py` | Statistics → `results/<dataset>.json`, `results/summary.md` |
| `plot.py` | `results/work-{light,dark}.svg` |
| `stopping.py` | Per-query stopping rules on the cached indexes → `results/stopping.{json,md}` |
| `learned_stop.py` | LAET-style GBDT and QASP-LITE-style Lasso-poly budgets, trained on the fit rows → `results/learned-stop-nlist1024.{json,md}` (needs `--with scikit-learn`) |
| `reanalyse.py` | Cache-only: two-level CIs (`ci`), deployable rules at achieved recall (`deployable`), arm spread (`arms`), legacy provenance (`adopt`) |
| `hard_instances.py` | The paper's constructed instances in real Faiss IndexIVFFlat → `results/hard-instances.{json,md}` |
| `impact.py` | 10M Text-to-Image, IVF16384 SQ8 and 4-bit PQ: build, fit, real searches, idle-machine timing → `results/impact-t2i-10M-*.{json,md}` |

## Per-query stopping

`stopping.py` compares a fixed probe count with an oracle per-query budget, exact safe stops, and three tuned rules (patience, a relaxed radius, a score gap) on the cached indexes above. Tuned rules are read at exactly the target recall along their own parameter, like fixed nprobe, and tuned separately on ivf-tune's check slice as a deployable check. Patience is simulated exactly from cached per-list scores, so it counts work but is not timed. About 7 minutes on 12 threads.

## 10M, timed

`impact.py` runs the real patience search (`ivf_tune.stopping.search_patience`) and times it. Its stages are cached; run the heavy ones alone:

```sh
benchmarks/data/t2i-base-10M.fbin   # first 10M rows of T2I base.1B.fbin (8 GB, HTTP range request)
IMPACT_CONFIG=sq8 uv run --group bench python benchmarks/impact.py --stages truth,build,fit,sweep
for s in 1 2 3; do IMPACT_CONFIG=sq8 uv run --group bench python benchmarks/impact.py --stages time --session $s; done
IMPACT_CONFIG=sq8 IMPACT_THREADS=1 IMPACT_CPUS=5 uv run --group bench python benchmarks/impact.py --stages latency
IMPACT_CONFIG=sq8 uv run --group bench python benchmarks/impact.py --stages report
IMPACT_CONFIG=pq4 uv run --group bench python benchmarks/impact.py --stages time,report --session 1
```

About 35 minutes for truth, build, fit and one sweep; each timing session is 7 repeats of 33 interleaved calls (about 10 minutes plus the idle wait), latency is 1,000 single queries per call on one pinned core. Patience opens 8 lists per step and counts patience in steps (`patience_chunk = 8`); the simulation in `stopping.py` stops per list. The report takes the median over all sessions and repeats and lists each session's range. `zero_bias` is timed at Faiss's own bracketing nprobes, so it gives a row at each target. The pipeline caches the biased router per bias (ivf-tune 0.2.0 copies it on every biased call, about 0.5 ms at 16,384 lists, which would otherwise dominate batch-1 latency).

## Provenance

Every new result file has a `provenance` block (`common.provenance`): git commit and dirty flag, argv, Python, NumPy, Faiss, ivf-tune and scikit-learn versions, CPU, kernel, governor of every policy, boost, SMT, affinity, load before and after, wall-clock, and peak RSS of the process and its children (peak VRAM is null: no stage has a GPU path). Results made before this existed are described in `results/provenance/legacy.json` (commit 7b6d369, ivf-tune 0.2.0), with copies of the cached metadata (`meta/`, `stopping/`, `t2i-10M/`) and the run logs (`logs/`, machine paths removed).
