# Benchmarks

Faiss IVF-Flat routed by its centroids vs the same index routed by ivf-tune, compared at equal recall@10 on test queries the fit never sees. Results are in [`results/`](results/); the main table is in the [README](../README.md#results).

```sh
benchmarks/download.sh                       # about 3.2 GB into benchmarks/data/
uv run --group bench python benchmarks/run.py
```

About an hour on a 12-thread desktop. Each step is resumable. Leave the machine idle during `timing.py`.

## Data

| Dataset | Stored vectors | Fit queries | Test queries |
|---|---|---|---|
| Text-to-Image-1M | first 1M image vectors | 50,000 text training queries | first 10,000 public text queries |
| DEEP-1M | first 1M | 50,000 training queries, minus 2 that duplicate a test query | 10,000 public queries |
| MS Turing-1M | first 1M | 50,000 from `query100K` | `testQuery10K` |
| MS SpaceV-1M | first 1M (int8) | the other 18,945 public queries, minus 371 duplicates of test queries | 10,000 random public queries |
| SIFT, GloVe-100, NYTimes-256 | ann-benchmarks base, minus 50,000 random rows | those 50,000 rows | official test queries |

Fit and test queries never overlap. [`common.py`](common.py) loads every dataset.

## Method

- **Indexes.** IVF-Flat with 1,024 lists, k-means seeds 0, 1 and 2. nlist 4,096 for the ablation.
- **Fit.** `ivf_tune.fit` with default settings and target 0.95 recall@10, on the fit queries only.
- **Work** is centroid scores plus vectors scanned per query. It is reported at exactly 0.90, 0.95 and 0.99 recall, interpolated along a sweep of every probe count from 1 to nlist.
- **Recall** at p probes is the share of a query's true top 10 whose lists are among its first p. For IVF-Flat this is search recall. Real searches check it on every index at 1, 2, 4, …, 64 probes and at the chosen probe counts; the largest gap is 1e-5, or 0.004 on NYTimes, whose differing results, where checked, all tie the 10th neighbor's distance.
- **Intervals** are 95% paired bootstraps over test queries (2,000 resamples), shared by both routers and all seeds.
- **Timing** runs alone, after all other work. It runs on one thread pinned to core 5 with its SMT sibling idle and BLAS at one thread, then on every thread. Each call searches one batch. Calls run in a fresh random order for each of 7 repeats, after a discarded warmup, with garbage collection off. A third arm runs ivf-tune's code path with zero biases, which separates the routing effect from code-path overhead.

## Files

| File | Does |
|---|---|
| `prepare.py` | Ground truth, indexes, fits, per-query sweeps (parallel) |
| `ablations.py` | Size-penalty baseline, fit-sample size, query shift |
| `timing.py` | CPU and wall time |
| `summarize.py` | Statistics → `results/<dataset>.json`, `results/summary.md` |
| `plot.py` | `results/work-{light,dark}.svg` |
| `stopping.py` | Per-query stopping rules on the cached 1M indexes → `results/stopping.{json,md}` |
| `impact.py` | 10M Text-to-Image, IVF16384 SQ8 and 4-bit PQ: build, fit, real searches, idle-machine timing → `results/impact-t2i-10M-*.{json,md}` |

## Per-query stopping

`stopping.py` compares a fixed probe count with an oracle per-query budget, exact safe stops, and three tuned rules (patience, a relaxed radius, a score gap) on the 1M indexes above. Tuned rules are read at exactly the target recall along their own parameter, like fixed nprobe, and tuned separately on ivf-tune's check slice as a deployable check. Patience is simulated exactly from cached per-list scores, so it counts work but is not timed. About 7 minutes on 12 threads.

## 10M, timed

`impact.py` runs the real patience search (`ivf_tune.stopping.search_patience`) and times it. Its stages are cached; run the heavy ones alone:

```sh
benchmarks/data/t2i-base-10M.fbin   # first 10M rows of T2I base.1B.fbin (8 GB, HTTP range request)
IMPACT_CONFIG=sq8 uv run --group bench python benchmarks/impact.py --stages truth,build,fit,sweep
IMPACT_CONFIG=sq8 uv run --group bench python benchmarks/impact.py --stages time,report   # idle machine
```

About 35 minutes for truth, build, fit and one sweep, and 8 minutes of timing.
