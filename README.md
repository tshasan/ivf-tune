# ivf-tune

Make an existing Faiss IVF index faster without rebuilding it. On 10 million Text-to-Image vectors, its two changes together cut search time by 12% at 95% recall@10 and by 16% at 99%. The first one alone cut 6%.

```python
tuning = ivf_tune.fit(index, sample_queries)
D, I = ivf_tune.search(index, tuning, queries, k=10)
```

It does two things:

- **Fits one number per list** (4 bytes each), so a query finds the lists holding its neighbors sooner. At the same recall, that took 7–12% less work on three of seven public benchmarks. On the other four it finds nothing to gain and leaves Faiss exactly as it was, so trying it is free.
- **Stops each query early** once its top 10 stops changing ([experimental](https://github.com/tshasan/ivf-tune/blob/main/docs/how-to.md#stop-each-query-early)). This is the patience rule of [Busolin et al. (CIKM 2024)](https://arxiv.org/abs/2408.04981). It took 6–26% less work on all seven.

Why this works: an IVF index picks lists by their centroids, and a centroid is an average that can hide the list's nearest point. [centroid-gap](https://github.com/tshasan/centroid-gap) proves how much that can cost.

## Install

```sh
pip install "ivf-tune[faiss]"     # with faiss-cpu; or bring your own Faiss build (GPU, conda)
pip install ivf-tune              # numpy only: fit biases for any engine from arrays
```

## Quick start

```python
import faiss, ivf_tune

index = faiss.read_index("my_index.faiss")  # any IndexIVF*, inner product or L2
tuning = ivf_tune.fit(index, sample_queries)  # 20,000 or more real queries
tuning.save("tuning.npz")

D, I = ivf_tune.search(index, tuning, queries, k=10)  # same (D, I) as index.search
```

If the biases don't help on your data, `fit` keeps the plain centroids and `search` calls `index.search` unchanged.

## Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/tshasan/ivf-tune/main/benchmarks/results/work-dark.svg">
  <img alt="Work vs recall@10 on seven datasets. ivf-tune is below Faiss on Text-to-Image, DEEP and MS Turing, and identical elsewhere." src="https://raw.githubusercontent.com/tshasan/ivf-tune/main/benchmarks/results/work-light.svg">
</picture>

Work per query at equal recall@10 vs Faiss's own routing. IVF-Flat, 1,024 lists, held-out test queries, mean of 3 k-means seeds, 95% intervals:

| Dataset | Biases kept | @0.90 | @0.95 | @0.99 | CPU @0.95 |
|---|---|---|---|---|---|
| MS Turing-1M (Bing queries) | 3/3 | −11.8% [−12.8, −10.9] | **−11.7%** [−12.6, −10.7] | −8.3% [−9.4, −7.4] | |
| Text-to-Image-1M (text → image) | 3/3 | −10.1% [−11.1, −9.1] | **−7.1%** [−8.4, −5.7] | −2.6% [−5.1, −0.3] | −9.8% |
| DEEP-1M | 3/3 | −5.0% [−5.6, −4.5] | **−6.8%** [−7.6, −6.1] | −6.5% [−8.0, −5.3] | −5.2% |
| MS SpaceV-1M, SIFT-1M, GloVe-100, NYTimes-256 | 0/3 each | 0 | 0 | 0 | +0.2% (SIFT) |

CPU is one thread on a Ryzen 5 7600X; with all 12 threads, −8.8% (Text-to-Image) and −6.4% (DEEP). Where the fit declines, `search` calls `index.search` unchanged.

At 10M vectors (Text-to-Image, IVF16384 with 8-bit scalar codes, one index seed, 12 threads, idle machine), the biases cut search time by 6.1% at 95% recall@10. With per-query stopping as well, time fell 11.8% at 95% and 16.4% at 99% ([details](https://github.com/tshasan/ivf-tune/blob/main/benchmarks/results/impact-t2i-10M-sq8.md)). Method and reproduction: [benchmarks/](https://github.com/tshasan/ivf-tune/blob/main/benchmarks/).

## Documentation

| | |
|---|---|
| [How-to guides](https://github.com/tshasan/ivf-tune/blob/main/docs/how-to.md) | Tune a Faiss index, a compressed index or another engine; add early stopping; use the CLI; refit |
| [Reference](https://github.com/tshasan/ivf-tune/blob/main/docs/reference.md) | Every public function, class, CLI option and the tuning file format |
| [About ivf-tune](https://github.com/tshasan/ivf-tune/blob/main/docs/explanation.md) | How the fit works, why it sometimes declines, what the ablations show, and its limits |
| [Benchmarks](https://github.com/tshasan/ivf-tune/blob/main/benchmarks/README.md) | Datasets, method and how to rerun every number above |
| [centroid-gap](https://github.com/tshasan/centroid-gap) | The paper and Lean proofs behind it |

## License

Apache-2.0
