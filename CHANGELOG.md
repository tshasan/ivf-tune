# Changelog

All notable changes to ivf-tune. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses [semantic versioning](https://semver.org/) (before 1.0, a minor release may change the API, with a deprecation first).

## [Unreleased] - 0.3.0

### Added
- `ivf_tune.apply(index, tuning)`: bakes a tuning into a plain `faiss.IndexIVFFlat` (L2 or inner product) that routes by the biases with ordinary `index.search`. It shares the original inverted lists, survives `faiss.write_index` / `read_index`, and needs no ivf-tune at query time. Compressed indexes (SQ, PQ, fast-scan) raise `ValueError` and keep using `ivf_tune.search`.
- `ivf_tune.Patience` and `search(..., stop=Patience(...), return_probes=True)`: per-query early stopping through the main search function, with the same fingerprint check as fixed-nprobe search. `Tuning.stopping` stores a stopping rule that `search` applies by default; `Tuning.with_stopping` sets it.
- `fit(verbose=True)` prints progress; progress also goes to `logging.getLogger("ivf_tune")` at INFO level.
- `Tuning.ntotal`: the index size at fit time. `Tuning.check` (and so `search`, `route`, `apply`) warns when the index has grown or shrunk by more than 20% since.
- `ivf_tune.recall_at_k(found, truth)`: per-query recall, the helper the examples and benchmarks need.
- `ivf_tune.UnsupportedIndexError` (a `TypeError` and a `ValueError`), with a hint for wrapped indexes (`faiss.extract_index_ivf`) and GPU indexes (`faiss.index_gpu_to_cpu`).
- CLI: `--shift-truth`, `--seed`, `--holdout`, `--quiet`.
- `examples/`: quick start, compressed index, native export, early stopping, another engine. Each runs in under a minute on synthetic data.
- Tuning file format 3: adds `version`, `ntotal` and `stopping`. Format 2 files (ivf-tune 0.2) still load.
- `CITATION.cff`, this changelog.

### Changed
- `fit` is silent by default. In 0.2 it printed progress unless `log=None` was passed.
- `fit` fits at most 4 arms at once by default (was one thread per CPU). Each arm's numpy and BLAS work is multithreaded already, so more threads oversubscribed the cores. Results do not depend on `workers`.
- Minimum versions: numpy 1.26 (2.1 on Python 3.13) and faiss-cpu 1.9.0.post1, the first releases with wheels for every supported Python.
- The version is defined once, in `ivf_tune.__version__`.

### Deprecated
- `fit(log=...)`: use `verbose=True` or the `ivf_tune` logger. Still works, with a `DeprecationWarning`.
- `ivf_tune.stopping.search_patience`: use `ivf_tune.search(..., stop=Patience(...), return_probes=True)`. It still works, warns, and now also accepts `tuning=` (checked against the index) instead of a raw `bias=`.

### Fixed
- Early stopping took a raw bias array checked only for its length, so a bias from another index with the same number of lists was applied silently. The new path checks the tuning's fingerprint and metric.
- Concurrent `ivf_tune.search` calls on one Faiss index could leave `index.parallel_mode` changed: each call set mode 3 and restored its own saved value. The mode is now switched once while any ivf_tune search on that index runs and restored after the last one.
- The cached Faiss backend went stale after `replace_invlists`, or after in-place edits that keep `ntotal` (for example `remove_ids` and then `add_with_ids`), so `fit` could count work with old list sizes and map truth ids to the wrong lists. The cache now also tracks the inverted-lists object, and `fit` and `exact_neighbors` compare every list size.
- Speed: biased routing no longer copies the whole (nlist, d + 1) router on every call; the biased router is kept for the last bias used. This mattered most for batch-1 latency and for early stopping, which routes once per block. `ivf_tune.apply` reuses the cached backend of the index it is given.
- Memory: fitting no longer builds an (n, candidates, k) boolean array (1 GB at 50,000 queries and k = 100); per-query recall no longer builds an (n, k, k) one; early stopping routes queries in blocks instead of holding (n, max_probes) buffers for the whole batch.
- The patience docstrings now say the rule is a variant of Busolin et al. (CIKM 2024): any change of the top-`stop_k` resets the count, which moves in steps of `chunk` lists.
- The CLI reports unsupported indexes as an error message instead of a traceback.

### Removed
- `FaissIVF.flat_quantizer`, which was computed and never read.

Fits and searches on existing configurations give the same results as 0.2.0; `tests/test_regression.py` checks this against outputs saved by 0.2.0.

## [0.2.0] - 2026-12-22

First release on PyPI.

- `ivf_tune.fit`: learns one bias per list and a probe count for a recall@k target on held-out queries, and keeps the plain centroids unless the biases pass three checks.
- `ivf_tune.search` (same `(D, I)` as `index.search`) and `ivf_tune.route` (lists to scan, for other engines).
- Faiss backend for every `IndexIVF` code type, inner product and L2; `ArrayBackend` for engines given as centroids and list assignments.
- Experimental per-query early stopping, `ivf_tune.stopping.search_patience`.
- `ivf-tune` command line (`fit`, `show`); tuning files as pickle-free `.npz` (format 2).

[Unreleased]: https://github.com/tshasan/ivf-tune/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/tshasan/ivf-tune/releases/tag/v0.2.0
