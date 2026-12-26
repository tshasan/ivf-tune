# Reference

ivf-tune 0.3. For step-by-step use, see the [how-to guides](how-to.md); for changes between releases, the [changelog](../CHANGELOG.md).

`index` arguments accept a Faiss `IndexIVF*` or any object implementing [`Backend`](#backends). `IndexPreTransform`, `IndexIDMap` and `IndexRefine` are not unwrapped: other objects raise `ivf_tune.UnsupportedIndexError` (a `TypeError` and a `ValueError`), whose message suggests `faiss.extract_index_ivf` for wrapped indexes and `faiss.index_gpu_to_cpu` for GPU ones.

## Functions

### `ivf_tune.fit`

```python
fit(index, queries, truth=None, *, k=10, target=0.95, base=None, base_ids=None,
    shift_queries=None, shift_truth=None, arms=DEFAULT_ARMS, max_fit=50_000,
    holdout=6000, min_gain=0.01, steps=400, seed=0, workers=None, verbose=False) -> Tuning
```

Learns per-list biases and a probe count for `target` recall@`k`.

| Parameter | Meaning |
|---|---|
| `queries` | `(n, d)` float32 sample of real queries. 20,000 or more; with fewer the fit tends to keep the centroids. |
| `truth` | `(n, k)` int64 exact top-k stored ids. Computed if omitted (IVF-Flat, `base=`, or a backend with exact search). |
| `k` | Neighbors per query. Between 1 and the number of stored vectors. |
| `target` | Recall@k target in (0, 1]. |
| `base`, `base_ids` | Original vectors (and their stored ids) for exact truth on compressed indexes. Row i is stored id i unless `base_ids` is given. Faiss indexes only; pass vectors to a custom backend directly. |
| `shift_queries`, `shift_truth` | Queries from another distribution. The biases are rejected if they add work on these. |
| `arms` | Hyperparameter settings fitted in parallel. See [`Arm`](#arm). |
| `max_fit` | Most queries used for fitting. |
| `holdout` | Queries held out for selection and checking. |
| `min_gain` | Smallest relative work saving on select queries for the biases to be kept. |
| `steps` | Optimizer steps per arm. |
| `seed` | Seed for the fit/select/check split. |
| `workers` | Arms fitted at once. Default 4 (each arm is multithreaded already), at most one per arm. Results do not depend on it. |
| `verbose` | Print progress. Progress always goes to `logging.getLogger("ivf_tune")` at INFO level. |
| `log` | Deprecated since 0.3: a progress callback, or `None`. Warns; use `verbose` or the logger. |

Raises `ValueError` on bad inputs or an unreachable target.

### `ivf_tune.search`

```python
search(index, tuning, x, k, nprobe=None, *, stop=None, return_probes=False) -> (D, I) or (D, I, probes)
```

Searches with the tuned routing and returns `(D, I)` exactly like `index.search`. `nprobe` defaults to `tuning.nprobe`; values above nlist are clamped. With an all-zero bias on a Faiss index it calls `index.search` directly. Raises `TypeError` if the backend cannot search, `ValueError` if `tuning` was fitted on a different index.

| Parameter | Meaning |
|---|---|
| `stop` | A [`Patience`](#patience) rule for per-query early stopping (experimental). Default: `tuning.stopping`, which is `None` unless set with `Tuning.with_stopping`. With stopping, `nprobe` if given replaces `stop.max_probes`. |
| `return_probes` | Also return `probes`, the number of lists each query opened, as `(D, I, probes)`. |

While any ivf-tune search on a Faiss index runs, `index.parallel_mode` is set to 3 (the scheduling `index.search` uses), and it is restored after the last one. Concurrent ivf-tune searches on one index are safe; a plain `index.search` running at the same time also sees mode 3.

### `ivf_tune.apply`

```python
apply(index, tuning) -> faiss.IndexIVFFlat
```

A new `IndexIVFFlat` whose plain `search` gives exactly the results of `ivf_tune.search(index, tuning, ...)` at fixed nprobe, with `nprobe` preset. Its quantizer is an `IndexPreTransform` (an affine map to `[x - mu, 1]`) over an `IndexFlatIP` holding the biased router rows, so `faiss.write_index` writes an ordinary Faiss file. It shares the inverted lists of `index` and keeps it alive. Add vectors to the original index and call `apply` again: adding through the result would assign them by the biased routing. Raises `ValueError` for other index types (residual and compressed codes need the true coarse distances; use `search`) or a tuning fitted on a different index. `tuning.stopping` is not part of the result.

### `ivf_tune.route`

```python
route(index, tuning, x, nprobe=None) -> (lists, coarse)
```

`(n, nprobe)` int64 list ids to scan per query, best first, and their plain centroid distances. `index` may also be a [`Partition`](#partition). The integration point for engines without a search backend.

### `ivf_tune.exact_neighbors`

```python
exact_neighbors(index, x, k, base=None, base_ids=None) -> I
```

`(n, k)` int64 exact top-k stored ids, through the backend's exact search.

### `ivf_tune.as_backend`

```python
as_backend(index, base=None, base_ids=None) -> Backend
```

`index` itself if it is a `Backend`, else a Faiss backend over the `IndexIVF`. Without `base`, the Faiss backend is cached per index object and rebuilt when the index is retrained, grown or given new inverted lists; `fit` and `exact_neighbors` also compare every list size.

### `ivf_tune.recall_at_k`

```python
recall_at_k(found, truth) -> recall
```

Per-query recall as float64 `(n,)`: the share of each row of `truth` present in the same row of `found`. Ids of −1 never count. Take `.mean()` for recall@k.

### `ivf_tune.stopping.search_patience`

```python
search_patience(index, x, k, patience, *, max_probes, chunk=8, bias=None, stop_k=None, tuning=None)
```

Deprecated since 0.3 (warns): use `search(index, tuning, x, k, stop=Patience(patience, chunk, max_probes, stop_k), return_probes=True)`. `tuning=` is checked against the index; a raw `bias=` array is checked only for its length.

## Classes

### `Patience`

`Patience(patience, chunk=8, max_probes=512, stop_k=None)`, a frozen dataclass: per-query early stopping, a variant of the patience rule of [Busolin et al. (CIKM 2024)](https://arxiv.org/abs/2408.04981). Lists are opened in routing order, `chunk` at a time; a query stops once `patience` consecutive steps leave its running top-`stop_k` unchanged, or after `max_probes` lists. Any change of the top-`stop_k` resets the count (the original rule allows a partial-overlap threshold).

| Field | Meaning |
|---|---|
| `patience` | Steps without a change in the running top-`stop_k` before a query stops. |
| `chunk` | Lists opened per step. Every query opens at least (`patience` + 1) × `chunk` lists, capped at `max_probes`: 40 with `patience=4` and the default `chunk=8`. |
| `max_probes` | Most lists any query opens. |
| `stop_k` | Answer size patience watches. Default `k`. Set it to the final answer size when `k` is a larger rerank pool. |

### `Tuning`

Frozen dataclass: per-list biases and a probe count for one index.

| Field | Type | Meaning |
|---|---|---|
| `bias` | float32 `(nlist,)` | Added to each list's score. All zero when the centroids were kept. |
| `nprobe` | int | Probe count for `target` recall. |
| `metric` | `"ip"` or `"l2"` | |
| `fingerprint` | str | Identifies the centroids the tuning was fitted on. |
| `report` | `Report` or `None` | Every candidate and the decision. |
| `ntotal` | int or `None` | Vectors in the index at fit time (`None` for 0.2 files). |
| `stopping` | `Patience` or `None` | Early stopping that `search` applies by default. |

| Member | |
|---|---|
| `Tuning.centroids(partition, nprobe)` | Plain nearest-centroid routing as a tuning. |
| `uses_bias` | `True` if any bias is non-zero. |
| `check(partition)` | `ValueError` unless fitted on these centroids and metric; `UserWarning` if the index size moved more than 20% from `ntotal`. |
| `with_stopping(patience)` | A copy with `stopping` set (or cleared with `None`). |
| `save(path)` | Writes `.npz` (suffix added if missing); returns the path. |
| `Tuning.load(path)` | Reads a saved tuning, format 3 or 2. |

### `Report`

Frozen dataclass recorded by `fit`.

| Field | Meaning |
|---|---|
| `metric`, `nlist`, `k`, `target` | The fit's setting. |
| `fit_queries`, `select_queries`, `check_queries` | Sizes of the three query splits. |
| `measure` | `"search"` (real search) or `"coverage"` (list coverage, for backends that cannot search). |
| `centroids_select_work_interp` | Centroid work on select queries, interpolated at `target`. |
| `arms` | One `ArmResult(arm, select_work_interp)` per arm. |
| `chosen_arm` | Best arm, or `None`. |
| `routing` | `Routing.BIASES` or `Routing.CENTROIDS`. |
| `reason` | Why that routing was chosen. |
| `shift` | `ShiftResult(queries, centroids_work_interp, biases_work_interp)` or `None`. |
| `centroids`, `tuned` | `ProbeSummary(nprobe, select_work, check_recall, check_work)` for each routing. |
| `work_change` | Relative work change on check queries, tuned vs centroids. Negative is a saving. |

### `Arm`

`Arm(tau_frac, gamma, lam=1e-4)`: softmax temperature as a fraction of the score spread, list-size weight, ridge. `DEFAULT_ARMS` is the eight combinations of `tau_frac` in (0.1, 0.2, 0.3, 0.5) and `gamma` in (0.5, 1.0).

### `Partition`

Centroids, list sizes and metric of an IVF-style index. Routing score of list c for query x, higher is better:

```
ip:  <x, c> + b_c
l2:  2<x', c'> - |c'|^2 + b_c      (x' = x - mu, c' = c - mu, mu = mean centroid)
```

With b = 0, the L2 score ranks lists exactly like nearest centroid.

### Backends

| Protocol | Methods | Needed for |
|---|---|---|
| `Backend` | `partition` (property), `owners(ids) -> list of each id` | Everything |
| `ExactSearch` | `exact_neighbors(x, k) -> ids` | Computing `truth` when it is not given |
| `Searchable` | `search_lists(x, lists, coarse, k) -> (D, I)` | `search` (with or without stopping), and recall by real search in `fit` |

`ArrayBackend(centroids, assignments, metric, ids=None, base=None)` implements `Backend` and `ExactSearch` (with `base`) from arrays: `(nlist, d)` centroids, `(ntotal,)` list of each stored vector, optional `(ntotal,)` stored ids (default 0..ntotal−1, no duplicates) and `(ntotal, d)` vectors row-aligned with `ids`. It cannot search, so `fit` picks the probe count by list coverage, which equals recall for flat lists.

## Command line

```
ivf-tune fit INDEX QUERIES -o OUTPUT [--truth T] [--base B] [--base-ids IDS] [--shift S [--shift-truth ST]]
             [--k 10] [--target 0.95] [--max-fit 50000] [--holdout 6000] [--seed 0] [--threads N] [--quiet]
ivf-tune show TUNING
```

| Option | Meaning |
|---|---|
| `INDEX` | Faiss `IndexIVF` file. |
| `QUERIES` | `.npy` float32 `(n, d)` sample of real queries. |
| `-o`, `--output` | Tuning file to write. |
| `--truth` | `.npy` int64 `(n, k)` exact top-k ids. |
| `--base`, `--base-ids` | `.npy` base vectors and their stored ids, for compressed indexes. |
| `--shift`, `--shift-truth` | `.npy` queries from a different distribution to guard against, and their exact top-k ids (needed on compressed indexes without `--base`). |
| `--k`, `--target`, `--max-fit`, `--holdout`, `--seed` | As in `fit`. |
| `--threads` | Faiss OpenMP threads. |
| `-q`, `--quiet` | Print only the path written. |

`show` prints a tuning's report as JSON.

## Tuning file

A `.npz` written by `Tuning.save`, readable with `numpy.load(allow_pickle=False)`:

| Key | Content |
|---|---|
| `format` | File format version: 3 (0.3). `Tuning.load` also reads 2 (0.2), which lacks `version`, `ntotal` and `stopping`. |
| `version` | ivf-tune version that wrote the file. |
| `bias` | float32 `(nlist,)`. |
| `nprobe` | int. |
| `metric` | `"ip"` or `"l2"`. |
| `fingerprint` | Centroid fingerprint. |
| `ntotal` | Vectors in the index at fit time, or −1 if unknown. |
| `stopping` | The `Patience` as JSON, or `null`. |
| `report` | The `Report` as JSON, or `null`. |
