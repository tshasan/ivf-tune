# ivf-tune

[![PyPI](https://img.shields.io/pypi/v/ivf-tune)](https://pypi.org/project/ivf-tune/)
[![CI](https://github.com/tshasan/ivf-tune/actions/workflows/ci.yml/badge.svg)](https://github.com/tshasan/ivf-tune/actions/workflows/ci.yml)
[![Python](https://img.shields.io/pypi/pyversions/ivf-tune)](https://pypi.org/project/ivf-tune/)
[![License](https://img.shields.io/pypi/l/ivf-tune)](LICENSE)
<!-- DOI badge: add once the Zenodo archive of a release exists. -->

Tune an existing Faiss IVF index so it does less work at the same recall, without rebuilding it. On 10M Text-to-Image vectors (Faiss `IVF16384,SQ8`, 12 threads), per-list biases plus the prior-art patience rule cut batched search time by 13.1% at 95% recall@10 (batched throughput; biases alone −6.0%, patience alone −9.0%; median of three timing sessions × seven repeats, one index seed, read at exactly 0.95). One query at a time on one core it is slower than plain Faiss. On seven public benchmarks spanning 240k–1.13M base vectors, the biases alone cut distance computations by 6–12% on 3 of 7 datasets and change nothing on the other 4.

## What it does

`fit` learns one bias per list (4 bytes each) from a sample of real queries, so that a query reaches the lists holding its neighbors sooner. Tuned and checked on held-out queries, the biases saved 6–12% of the work at 95% recall@10 on Text-to-Image, DEEP and MS Turing.

If the biases do not help, `fit` keeps the plain centroids. The biases are kept only if they pass three checks on queries the fit never saw. On SIFT, GloVe, NYTimes and MS SpaceV they did not, and `search` then calls `index.search` unchanged.

Optional per-query early stopping (a variant of the patience rule of [Busolin et al., CIKM 2024](https://arxiv.org/abs/2408.04981)) stops a query once its top-k stops changing. With parameters tuned on held-out queries, patience alone saved 6–26% of the work at 95% recall@10 on all seven public benchmarks (240k–1.13M base vectors), and 18–21% together with the biases where they are kept, compared with Faiss at the recall each one reached. Most of the stopping gain comes from the patience rule itself rather than from ivf-tune. A learned per-query budget (LAET-style, not part of ivf-tune) saved more on six of the seven datasets but can do more work than plain Faiss (MS Turing at 99%: +7.1%); patience never did.

## Quick start

Check your own index first. `fit` does not modify the index; it reports the saving it measured on queries it held out, at the recall target you set:

```py
import ivf_tune

tuning = ivf_tune.fit(index, my_queries, target=0.95)  # your Faiss IVF index and 20,000+ real queries
r = tuning.report  # measured on held-out check queries
print(
    f"{r.work_change:+.1%} work at recall@{r.k} {r.tuned.check_recall:.3f}"
    if r.routing is ivf_tune.Routing.BIASES
    else f"no gain, index left unchanged: {r.reason}"
)
```

For IVF-Flat, `fit` computes the exact neighbors itself; for compressed indexes pass `base=` vectors or `truth=` ids (see [Supported indexes](#supported-indexes)). If it reports a saving, save the tuning and search with it:

```py
tuning.save("tuning.npz")
D, I = ivf_tune.search(index, tuning, new_queries, k=10)  # same (D, I) as index.search
```

### Try it on synthetic data

```python
import faiss
import numpy as np

import ivf_tune

# Clusters of very different sizes, where the biases tend to help.
rng = np.random.default_rng(0)
centers = 1.5 * rng.normal(size=(64, 32))
weights = rng.pareto(0.8, 64) + 0.05
xb = (
    centers[rng.choice(64, size=100_000, p=weights / weights.sum())] + rng.normal(size=(100_000, 32))
).astype("float32")
xq = (centers[rng.integers(0, 64, 25_000)] + rng.normal(size=(25_000, 32))).astype("float32")
index = faiss.index_factory(32, "IVF256,Flat")
index.train(xb)
index.add(xb)

tuning = ivf_tune.fit(index, xq[:20_000])
print(tuning.report.routing.value, tuning.nprobe, f"{tuning.report.work_change:+.1%} work")
D, I = ivf_tune.search(index, tuning, xq[20_000:], k=10)
```

On i.i.d. data with even list sizes, `fit` usually keeps the plain centroids. That is the intended fallback, and `tuning.report.reason` gives the reason. [`examples/`](examples/) covers compressed indexes, exporting a plain Faiss index, early stopping, and engines other than Faiss.

### Serve with plain Faiss (IVF-Flat)

```python
native = ivf_tune.apply(index, tuning)  # an ordinary faiss.IndexIVFFlat, nprobe preset
faiss.write_index(native, "tuned.faiss")  # load it from C++, Python or any Faiss binding
```

`apply` gives exactly the results of `ivf_tune.search`, with no ivf-tune at query time. It shares the original index's lists, so after adding vectors to the original, call `apply` again.

## Supported indexes

| Index | `fit` | `search` | `apply` (plain Faiss file) | Early stopping |
|---|---|---|---|---|
| `IndexIVFFlat`, L2 or inner product | yes | yes | yes | yes |
| `IndexIVFScalarQuantizer`, `IndexIVFPQ`, `IndexIVFPQFastScan` | yes, with `base=` vectors or `truth=` ids | yes | no: use `search` | yes |
| IVF with a non-flat coarse quantizer (e.g. HNSW) | yes | yes; routing scans all centroids | flat lists only | yes |
| Wrapped (`IndexIDMap`, `IndexPreTransform`, `IndexRefine`) | pass `faiss.extract_index_ivf(index)` and apply the wrapper yourself | | | |
| GPU indexes | move to CPU with `faiss.index_gpu_to_cpu` | | | |
| Other engines (LanceDB, pgvector, cuVS, ScaNN, ...) via `ArrayBackend` | yes, recall by list coverage | `route()` gives the lists to scan | | |

## Install

```sh
pip install "ivf-tune[faiss]"     # with faiss-cpu
pip install ivf-tune              # numpy only: bring your own Faiss build (conda, GPU), or fit for other engines
```

Python 3.10 to 3.13; numpy 1.26 or newer (2.1 on Python 3.13); faiss-cpu 1.9.0.post1 or newer.

## When it helps

The biases pay off when list sizes are uneven and queries do not come from the same distribution as the stored vectors: text queries against image vectors (Text-to-Image), web queries against passages (MS Turing). When queries look like the data and lists are balanced (SIFT, GloVe), the fit finds nothing and declines. Refit when the index has grown or shrunk by more than 20% (a tuning stores the index size it was fitted at and warns), when traffic shifts, and when the index is retrained (a tuning refuses an index with different centroids).

## Early stopping (experimental)

```python
stop = ivf_tune.Patience(4, chunk=8, max_probes=512)  # tune patience on held-out queries
D, I, probes = ivf_tune.search(index, tuning, xq[20_000:], k=10, stop=stop, return_probes=True)
tuning = tuning.with_stopping(stop)  # saved with the tuning, used by search by default
```

It runs as several Faiss `search_preassigned` calls per batch, so it saves time only when scanning lists dominates. At 90% recall on the 10M index above it was 6.0% slower than plain Faiss, and one query at a time it is slower at every target (p99 latency +135% at 95%). With 4-bit fast-scan PQ (`IVF16384,PQ100x4fs`, 1,000 reranked candidates) it was about 6.4 times slower at 95% even though it scanned 15.5% fewer vectors. A stop inside Faiss's scan loop would remove that overhead.

The stop has no recall guarantee, by design: [centroid-gap](https://github.com/tshasan/centroid-gap) proves that no exact stopping rule built on IVF list summaries is cheap on every index. Every deterministic exact rule, even one that knows each list's mean, exact radius and Voronoi membership, can be forced to scan every list. On seven public benchmarks (240k–1.13M base vectors), exact summary-based stops reached recall 1.0 but scanned 46–100% of the stored vectors; against a recall-1.0 full scan, five of the seven saved essentially no work (DEEP saved about one sixth and SIFT about one half). A fixed probe count at 95% recall is not a recall-1.0 baseline. Probabilistic guarantees (DARTH+, PQR-Search) and richer per-list metadata are outside that result; ivf-tune uses neither. Check recall on held-out queries instead, as `fit` does for the biases.

## Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/tshasan/ivf-tune/main/benchmarks/results/work-dark.svg">
  <img alt="Work vs recall@10 on seven datasets. ivf-tune is below Faiss on Text-to-Image, DEEP and MS Turing, and identical elsewhere." src="https://raw.githubusercontent.com/tshasan/ivf-tune/main/benchmarks/results/work-light.svg">
</picture>

**Work** (distance computations per query: nlist centroid scores plus the vectors in the opened lists) at 95% recall@10, vs Faiss's own routing. IVF-Flat, 1,024 lists, 10,000 test queries, 3 k-means seeds. Deployable means the probe count and stopping parameters were chosen on held-out queries and then run once on the test queries.

| Dataset | Biases kept | Biases, deployable (per seed) | Patience, deployable | Patience + biases, deployable |
|---|---|---|---|---|
| MS Turing-1M | 3/3 | −10.8%, −12.3%, −11.4% | −6.1% | −17.8% |
| Text-to-Image-1M | 3/3 | −8.2%, −9.6%, −9.9% | −14.2% | −19.8% |
| DEEP-1M | 3/3 | −6.2%, −6.6%, −6.5% | −16.6% | −20.8% |
| MS SpaceV-1M | 0/3 | 0 | −14.3% | (biases declined) |
| SIFT-1M | 0/3 | 0 | −11.3% | (biases declined) |
| GloVe-100 | 0/3 | 0 | −25.5% | (biases declined) |
| NYTimes-256 | 0/3 | 0 | −25.5% | (biases declined) |

Patience columns are compared with Faiss at the test recall each rule actually reached ([deployable-at-achieved.md](https://github.com/tshasan/ivf-tune/blob/main/benchmarks/results/deployable-at-achieved.md)). Read that way, deployable patience did less work than Faiss on every dataset at 90%, 95% and 99% recall@10; the smallest saving is MS Turing at 99%, −3.2%. (An earlier comparison against Faiss at the target recall showed SIFT at 90% as +1.3%; that was patience overshooting to recall 0.914, and at equal recall it is −8.8%.) Read at exactly the target recall by interpolating between probe counts on the test queries, the bias savings at 95% are 11.7% (Turing), 7.1% (Text-to-Image) and 6.8% (DEEP); those interpolated figures are in [summary.md](https://github.com/tshasan/ivf-tune/blob/main/benchmarks/results/summary.md) and [stopping.md](https://github.com/tshasan/ivf-tune/blob/main/benchmarks/results/stopping.md), with two-level (index seed × query) 95% intervals in [ci-two-level.md](https://github.com/tshasan/ivf-tune/blob/main/benchmarks/results/ci-two-level.md). On the 1M-scale indexes the bias's time saving follows its work saving: under the idle-machine guard (one 12-thread session used its foreign-CPU fallback; no kept repeat was flagged), −10.0% (Text-to-Image), −5.7% (DEEP) and 0.0% (SIFT) with 1 thread, and −8.6% and −5.3% with 12 threads.

**Time**, measured on 10M Text-to-Image vectors (`IVF16384,SQ8`, inner product, exact rerank of 20 candidates, 12 threads on a Ryzen 5 7600X, batches of 10,000 queries, median of 3 sessions × 7 repeats under the idle-machine guard (session 2 accepted via the foreign-CPU fallback; no repeats flagged), one index seed, interpolated to the exact target recall):

| Target recall@10 | Biases | Patience | Both |
|---|---|---|---|
| 0.90 | −7.0% | +6.0% | −0.1% |
| 0.95 | −6.0% | −9.0% | −13.1% |
| 0.99 | −2.3% | −14.9% | −16.5% |

This is batched throughput. Searched one query at a time on one pinned core, every arm is slower than plain Faiss: at 95%, p50/p99 latency is 0.70/0.92 ms for Faiss, 0.85/0.97 ms with biases, 1.07/2.17 ms with patience and 1.30/2.92 ms with both. With 4-bit fast-scan PQ every arm is slower too: at 95% the biases add 21.3% and patience makes search about 6.4 times slower ([impact-t2i-10M-pq4.md](https://github.com/tshasan/ivf-tune/blob/main/benchmarks/results/impact-t2i-10M-pq4.md); its single timing session had 3 of 7 repeats flagged for foreign CPU).

Details: [impact-t2i-10M-sq8.md](https://github.com/tshasan/ivf-tune/blob/main/benchmarks/results/impact-t2i-10M-sq8.md). Method and reproduction: [benchmarks/](https://github.com/tshasan/ivf-tune/blob/main/benchmarks/).

## Documentation

| | |
|---|---|
| [How-to guides](https://github.com/tshasan/ivf-tune/blob/main/docs/how-to.md) | Tune a Faiss index, a compressed index or another engine; export to plain Faiss; add early stopping; use the CLI; refit |
| [Reference](https://github.com/tshasan/ivf-tune/blob/main/docs/reference.md) | Every public function, class, CLI option and the tuning file format |
| [About ivf-tune](https://github.com/tshasan/ivf-tune/blob/main/docs/explanation.md) | How the fit works, why it sometimes declines, what the ablations show, and its limits |
| [Changelog](CHANGELOG.md) | What changed in each release |
| [centroid-gap](https://github.com/tshasan/centroid-gap) | The paper and Lean proofs behind it: why exact early stopping on IVF list summaries can cost a full scan, and why a centroid can hide its list's nearest point |

## Help

Questions and bug reports: [GitHub issues](https://github.com/tshasan/ivf-tune/issues).

## Citing

If you use ivf-tune, please cite it with the metadata in [CITATION.cff](CITATION.cff) (GitHub's "Cite this repository" button). If you use early stopping, please also cite Busolin et al., "Early Exit Strategies for Approximate k-NN Search in Dense Retrieval", CIKM 2024.

## Development

```sh
uv sync
uv run pytest        # about 20 s on small synthetic indexes
uv run mypy && uv run ruff check && uv run ruff format --check
```

## License

Apache-2.0
