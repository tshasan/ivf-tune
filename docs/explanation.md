# About ivf-tune

## The problem

An IVF index scores each list by its centroid and scans the best few. A centroid is the average of its list, and an average can hide the list's nearest point: the query's true neighbor sits near the edge of a list whose middle is far away. [centroid-gap](https://github.com/tshasan/centroid-gap) proves how much work this can cost and measures where it goes on real data.

## The fix: one number per list

ivf-tune adds a fitted bias `b_c` to each list's score:

```
inner product:  score_c = <q, c> + b_c
L2:             score_c = 2<q, c> - |c|^2 + b_c      (b = 0 is nearest centroid)
```

The fit, step by step:

1. Finds the exact top-k of each sample query: brute force through Faiss's C++ kernels, or a full scan for IVF-Flat. Pass `truth=` or `base=` for compressed indexes.
2. Fits the biases with a softmax loss that charges each list its size, over the top 96 candidate lists per query. Eight temperature/size-weight settings are fitted in parallel threads and compared on held-out queries.
3. Picks the smallest probe count whose one-sided 95% lower confidence bound on recall clears the target. The plain centroids get the same treatment.
4. Keeps plain centroids (zero bias) if the biases save less than 1% on held-out queries, raise work on `shift_queries`, or save nothing at whole probe counts.

`tuning.report` records every candidate and the decision.

One bias per list is the natural scalar extension of centroids: scores of this form are exactly the cells of a power diagram, which is what least-squares assignments with fixed list sizes produce. It costs 4 bytes per list and no extra vector work.

## Related work and scope

ivf-tune's correction is a learned, query-independent scalar per list. Learned list routing is prior art: [Vecchiato et al. (SIGIR 2024)](https://arxiv.org/abs/2404.11731) learn linear list routing for clustering-based ANN search; optimistic per-shard routing corrections are related to [Bruch et al.](https://arxiv.org/abs/2405.12207); and the patience rule is [Busolin et al. (CIKM 2024)](https://arxiv.org/abs/2408.04981). The power-diagram form is classical ([Aurenhammer, 1987](https://doi.org/10.1137/0216006)).

This release claims a narrower contribution: a 4-byte-per-list retrofit for an existing IVF index, a held-out decline gate, native export for supported IVF-Flat indexes, and conditional/negative measurements. It is not an exhaustive novelty claim.

## Why it sometimes declines

On four of the seven public benchmarks the fit keeps the plain centroids. A bias set is kept only if it passes three checks on queries the fit never saw: it saves at least 1% of the work, it doesn't add work on `shift_queries`, and it still saves at whole probe counts. Elsewhere the biases fail one of them, so applying them would only add risk. That is the intended behavior: trying ivf-tune on an index it can't help costs nothing at search time.

## What the ablations show

| Ablation | Result |
|---|---|
| One size penalty, `b = −λ·log(size)` with λ tuned the same way, instead of per-list biases | Saves nothing on any dataset |
| 4,096 lists | −7.8% on Text-to-Image, −5.5% on DEEP |
| Fit sample size | 2,000 queries: the fit declined on all 6 subsets tried; 5,000: 0–4% saved; 20,000: 5–7% saved |
| Query shift | Biases fitted on Text-to-Image text queries save 3.0% on its image queries |

Details are in [ablations.md](../benchmarks/results/ablations.md).

## Early stopping

A fixed probe count spends the same work on every query, and most of the waste in IVF search comes from that fixed count rather than from the routing: an oracle that knew each query's best probe count would do 52–77% less work at 95% recall@10. ivf-tune's early stopping is a variant of the patience rule of [Busolin et al. (CIKM 2024)](https://arxiv.org/abs/2408.04981): it recovers part of that saving by stopping once the top-k stops changing (here any change resets the count, which moves in steps of `chunk` lists). It runs as several Faiss calls per batch, so it pays off when scanning dominates; on 4-bit fast-scan PQ, where scanning is very cheap, it was slower than plain Faiss <!-- EXP-PENDING: no committed result file for the fast-scan PQ run -->. Moving the stop inside Faiss's scan loop would fix that.

## Limits

- Bias savings are 0–12%; four of seven benchmarks gain nothing.
- The probe count is chosen on sample queries, so live recall can land just under the target (0.948 once, for 0.95).
- Sample queries must look like live traffic. Refit when traffic or the index changes; a tuning is refused on an index with different centroids.
- Measured on IVF-Flat. For compressed codes the fit optimizes list coverage, an upper bound on recall.
- Routing scores every centroid. With an HNSW coarse quantizer that can cost more than the quantizer's own search.
- `IndexPreTransform` and `IndexIDMap` are not unwrapped; transform queries yourself.
- `ivf_tune.search` briefly sets `index.parallel_mode` during a call; don't change it from another thread meanwhile.
