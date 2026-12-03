# Reference

ivf-tune 0.2.0. For step-by-step use, see the [how-to guides](how-to.md).

`index` arguments accept a Faiss `IndexIVF*` or any object implementing [`Backend`](#backends). `IndexPreTransform` and `IndexIDMap` are not unwrapped.

## Functions

### `ivf_tune.fit`

```python
fit(index, queries, truth=None, *, k=10, target=0.95, base=None, base_ids=None,
    shift_queries=None, shift_truth=None, arms=DEFAULT_ARMS, max_fit=50_000,
    holdout=6000, min_gain=0.01, steps=400, seed=0, workers=None, log=print) -> Tuning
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
| `workers` | Threads for fitting arms. Default: one per CPU, at most one per arm. |
| `log` | Progress callback, or `None` for silence. |

Raises `ValueError` on bad inputs or an unreachable target.

### `ivf_tune.search`

```python
search(index, tuning, x, k, nprobe=None) -> (D, I)
```

Searches with the tuned routing and returns `(D, I)` exactly like `index.search`. `nprobe` defaults to `tuning.nprobe`; values above nlist are clamped. With an all-zero bias on a Faiss index it calls `index.search` directly. Raises `TypeError` if the backend cannot search, `ValueError` if `tuning` was fitted on a different index.

Sets `index.parallel_mode` for the duration of the call; don't change it from another thread meanwhile.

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

`index` itself if it is a `Backend`, else a Faiss backend over the `IndexIVF`. Without `base`, the Faiss backend is cached per index object and rebuilt when the index is retrained or grown.

### `ivf_tune.stopping.search_patience`

```python
search_patience(index, x, k, patience, *, max_probes, chunk=8, bias=None, stop_k=None) -> (D, I, probes)
```

Experimental. Top-k like `index.search`, plus the number of lists each query opened.

| Parameter | Meaning |
|---|---|
| `patience` | Steps without a change in the running top-`stop_k` before a query stops. |
| `max_probes` | Most lists any query opens. |
| `chunk` | Lists opened per step. Every query opens at least (`patience` + 1) × `chunk` lists, capped at `max_probes`: 40 with `patience=4` and the default `chunk=8`. |
| `bias` | Per-list biases, such as `tuning.bias`, or `None` for centroid order. |
| `stop_k` | Answer size patience watches. Default `k`. Set it to the final answer size when `k` is a larger rerank pool. |

## Classes

### `Tuning`

Frozen dataclass: per-list biases and a probe count for one index.

| Field | Type | Meaning |
|---|---|---|
| `bias` | float32 `(nlist,)` | Added to each list's score. All zero when the centroids were kept. |
| `nprobe` | int | Probe count for `target` recall. |
| `metric` | `"ip"` or `"l2"` | |
| `fingerprint` | str | Identifies the centroids the tuning was fitted on. |
| `report` | `Report` or `None` | Every candidate and the decision. |

| Member | |
|---|---|
| `Tuning.centroids(partition, nprobe)` | Plain nearest-centroid routing as a tuning. |
| `uses_bias` | `True` if any bias is non-zero. |
| `check(partition)` | `ValueError` unless fitted on these centroids and metric. |
| `save(path)` | Writes `.npz` (suffix added if missing); returns the path. |
| `Tuning.load(path)` | Reads a saved tuning. |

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
| `Searchable` | `search_lists(x, lists, coarse, k) -> (D, I)` | `search`, `search_patience`, and recall by real search in `fit` |

`ArrayBackend(centroids, assignments, metric, ids=None, base=None)` implements `Backend` and `ExactSearch` (with `base`) from arrays: `(nlist, d)` centroids, `(ntotal,)` list of each stored vector, optional `(ntotal,)` stored ids (default 0..ntotal−1, no duplicates) and `(ntotal, d)` vectors row-aligned with `ids`. It cannot search, so `fit` picks the probe count by list coverage, which equals recall for flat lists.

## Command line

```
ivf-tune fit INDEX QUERIES -o OUTPUT [--truth T] [--base B] [--base-ids IDS] [--shift S]
             [--k 10] [--target 0.95] [--max-fit 50000] [--threads N]
ivf-tune show TUNING
```

| Option | Meaning |
|---|---|
| `INDEX` | Faiss `IndexIVF` file. |
| `QUERIES` | `.npy` float32 `(n, d)` sample of real queries. |
| `-o`, `--output` | Tuning file to write. |
| `--truth` | `.npy` int64 `(n, k)` exact top-k ids. |
| `--base`, `--base-ids` | `.npy` base vectors and their stored ids, for compressed indexes. |
| `--shift` | `.npy` queries from a different distribution to guard against. |
| `--k`, `--target`, `--max-fit` | As in `fit`. |
| `--threads` | Faiss OpenMP threads. |

`show` prints a tuning's report as JSON.

## Tuning file

A `.npz` written by `Tuning.save`, readable with `numpy.load(allow_pickle=False)`:

| Key | Content |
|---|---|
| `format` | File format version. |
| `bias` | float32 `(nlist,)`. |
| `nprobe` | int. |
| `metric` | `"ip"` or `"l2"`. |
| `fingerprint` | Centroid fingerprint. |
| `report` | The `Report` as JSON, or `null`. |
