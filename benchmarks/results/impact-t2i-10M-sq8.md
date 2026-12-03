# T2I-10M, IVF16384,SQ8 (inner product) + exact float rerank

10,000 held-out text queries, recall@10 after reranking 20 candidates (k_factor 2, chosen for plain Faiss on held-out fit queries). 12 threads, median of 5 timed batches of 10,000 queries, idle machine. Every arm is read at exactly the target recall by interpolating between the two settings that bracket it.

| Target | Arm | QPS | Time vs Faiss | Work vs Faiss | $ per 1B queries |
|---:|---|---:|---:|---:|---:|
| 0.90 | faiss | 10,098 | +0.0% | +0.0% | 14.72 |
| 0.95 | faiss | 4,786 | +0.0% | +0.0% | 31.07 |
| 0.99 | faiss | 1,240 | +0.0% | +0.0% | 119.94 |
| 0.90 | bias | 10,690 | -5.5% | -8.1% | 13.91 |
| 0.95 | bias | 5,096 | -6.1% | -8.5% | 29.17 |
| 0.99 | bias | 1,268 | -2.2% | -5.7% | 117.25 |
| 0.90 | patience | 9,335 | +8.2% | -7.5% | 15.93 |
| 0.95 | patience | 5,296 | -9.6% | -15.1% | 28.07 |
| 0.99 | patience | 1,447 | -14.4% | -17.6% | 102.71 |
| 0.90 | both | 9,864 | +2.4% | -14.0% | 15.07 |
| 0.95 | both | 5,426 | -11.8% | -21.3% | 27.40 |
| 0.99 | both | 1,483 | -16.4% | -22.8% | 100.25 |

Cost assumes $0.0446/vCPU-hour (AWS c7i on-demand, us-east-1, Dec 2026: $0.714/h
for 16 vCPUs; 1-year reserved $0.031, spot about $0.025) and the measured 12-thread throughput
(Ryzen 5 7600X, 6 cores x 2 threads). The percentage change carries over between machines; the
dollar figure is indicative and scales linearly in the price. It counts search CPU only: memory,
storage and the rest of a serving stack are not included, and the saving does not reduce RAM.

Zero-bias code-path overhead vs index.search at the same nprobe: 64: +1.9%, 256: +0.9%
