# How-to guides

Each guide reaches one goal. For what every option does, see the [reference](reference.md); for why it works this way, see [About ivf-tune](explanation.md).

## Tune an existing Faiss index

```python
import faiss, ivf_tune

index = faiss.read_index("my_index.faiss")
tuning = ivf_tune.fit(index, sample_queries)  # 20,000 or more real queries
tuning.save("tuning.npz")
```

Then, wherever you search:

```python
tuning = ivf_tune.Tuning.load("tuning.npz")
D, I = ivf_tune.search(index, tuning, queries, k=10)
```

`search` scans through Faiss's own `search_preassigned`, so its per-query cost matches `index.search`. A plain `index.search` still uses the centroids. `fit` is silent; pass `verbose=True` to see its progress.

## Serve a tuned IVF-Flat index with plain Faiss

```python
native = ivf_tune.apply(index, tuning)
faiss.write_index(native, "tuned.faiss")
```

`tuned.faiss` is an ordinary Faiss index: load it with `faiss.read_index` (or `faiss::read_index` in C++) and call `search`; `nprobe` is preset. Results equal `ivf_tune.search`. This works for `IndexIVFFlat` only; compressed indexes raise `ValueError` and keep using `ivf_tune.search`. After adding vectors to the original index, call `apply` again.

## Tune a compressed index (PQ, SQ)

Exact neighbors can't be read from compressed codes. Pass the original vectors, or exact neighbors you already have:

```python
tuning = ivf_tune.fit(index, sample_queries, base=vectors)  # row i is stored id i
tuning = ivf_tune.fit(index, sample_queries, base=vectors, base_ids=ids)
tuning = ivf_tune.fit(index, sample_queries, truth=top10_ids)  # (n, k) int64
```

## Tune from the command line

```sh
ivf-tune fit my_index.faiss sample_queries.npy -o tuning.npz
ivf-tune fit my_index.faiss sample_queries.npy -o tuning.npz --base base.npy   # compressed index
ivf-tune show tuning.npz                                                        # print the report
```

## Use another engine (LanceDB, pgvector, cuVS, ScaNN, …)

Give the engine's centroids and the list each stored vector is in:

```python
backend = ivf_tune.ArrayBackend(centroids, assignments, metric="l2", ids=ids, base=vectors)
tuning = ivf_tune.fit(backend, sample_queries)  # or truth= instead of base=

lists, coarse = ivf_tune.route(backend, tuning, queries)  # lists to scan, best first
```

Scan `lists` with the engine's own code, or add `tuning.bias` to the engine's list scores. To plug an engine in fully, implement the `Backend` protocol and optionally `ExactSearch` and `Searchable` ([reference](reference.md#backends)).

## Stop each query early

```python
stop = ivf_tune.Patience(4, chunk=8, max_probes=512)
D, I, probes = ivf_tune.search(index, tuning, queries, k=10, stop=stop, return_probes=True)
tuning = tuning.with_stopping(stop)  # optional: saved with the tuning and used by search by default
```

Pick `patience` on held-out queries, not the ones you report: raise it until recall meets your target ([example](../examples/early_stopping.py)). Every query opens at least (`patience` + 1) × `chunk` lists, so on an index with few lists, lower `chunk` first; with `patience=4` and the default `chunk=8` that floor is 40 lists. When `k` is a larger candidate pool for reranking, set `stop_k` to the final answer size. This is experimental and may change; see [About ivf-tune](explanation.md#early-stopping) for when it pays off.

## Refit when things change

Refit when traffic shifts or the index is retrained. A tuning refuses to run on an index with different centroids, and warns when the index holds more than 20% more or fewer vectors than when it was fitted. To guard against a known shift, pass queries from it:

```python
tuning = ivf_tune.fit(index, sample_queries, shift_queries=other_queries)
```

## Run the tests

```sh
uv sync
uv run pytest        # about 20 s on synthetic indexes
uv run mypy && uv run ruff check && uv run ruff format --check
```
