# The constructed instances on real Faiss

IndexIVFFlat with a fixed quantizer (the router's representatives) and the theorem's lists added verbatim (add_core); float32 search, top-1. Probes = smallest nprobe from which Faiss returns the true nearest neighbour. Work = k + vectors scanned.

## Cosine gap, k queries in R^2k (inner product)

| k | N | Mean router: probes (all queries) | Tip router: probes | Work ratio Faiss | Theorem |
|---:|---:|---|---|---:|---:|
| 4 | 16 | [4] | [1] | 2.50 | 2.50 |
| 8 | 64 | [8] | [1] | 4.50 | 4.50 |
| 16 | 256 | [16] | [1] | 8.50 | 8.50 |

## Cosine gap, one query in R^(k^2+k+1)

| k | dim | Mean router probes | Tip router probes | Work mean / tip | Theorem ratio |
|---:|---:|---:|---:|---|---:|
| 4 | 21 | 4 | 1 | 20 / 8 | 2.50 |
| 8 | 73 | 8 | 1 | 72 / 16 | 4.50 |
| 16 | 273 | 16 | 1 | 272 / 32 | 8.50 |

## Planar gap (L2), coordinates rounded once to float32

| k | N | Queries | Faiss mean router at theorem's s+1 | Faiss rerouted at 1 probe | Faiss correct at full probe | float64 mean-router rank = s+1 |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 16 | 2 | 2 | 2 | 2 | 2 |
| 8 | 64 | 4 | 1 | 1 | 1 | 4 |
| 16 | 256 | 8 | 0 | 1 | 1 | 8 |
| 64 | 4096 | 32 | 0 | 1 | 1 | 32 |

## Price of certainty at q = 0 (L2)

| k | N | Oracle: probes, work | Exact ball stop on Faiss results: lists, work | Theorem oracle / exact work | Twins: metadata unchanged and answer only in list j |
|---:|---:|---|---|---|---|
| 3 | 9 | 1, 6 | 3, 12 | 6 / 12 | all 2 |
| 4 | 16 | 1, 8 | 4, 20 | 8 / 20 | all 3 |
| 8 | 64 | 1, 16 | 8, 72 | 16 / 72 | all 7 |
| 16 | 256 | 1, 32 | 16, 272 | 32 / 272 | all 15 |
