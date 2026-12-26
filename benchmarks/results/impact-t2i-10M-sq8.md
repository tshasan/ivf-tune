# T2I-10M, IVF16384,SQ8 (inner product) + exact float rerank

10,000 held-out text queries, recall@10 after reranking 20 candidates (k_factor 2, chosen for plain Faiss on held-out fit queries). Patience opens 8 lists per step and counts patience in steps (patience_chunk = 8), up to 1024 lists. Throughput: 12 threads, batches of 10,000 queries, median over 3 session(s) x 7 repeats (21 batches per setting), idle-machine guard per session. Every arm is read at exactly the target recall by interpolating between the two settings that bracket it. zero_bias is ivf-tune's code path with zero biases at Faiss's own nprobe (same lists, same recall).

Latency: batch 1, 1,000 fixed test queries searched one at a time, 1 thread pinned to CPU 5; p50/p99 interpolated between the bracketing settings like the other columns (a quantile of a mixture is not exactly this, so read them as indicative).

| Target | Arm | QPS | Time vs Faiss | Session range | Work vs Faiss | p50 ms | p99 ms | p99 vs Faiss | $ per 1B queries |
|---:|---|---:|---:|---|---:|---:|---:|---:|---:|
| 0.90 | faiss | 10,220 | +0.0% | +0.0% to +0.0% | +0.0% | 0.41 | 0.52 | +0.0% | 14.55 |
| 0.95 | faiss | 4,867 | +0.0% | +0.0% to +0.0% | +0.0% | 0.70 | 0.92 | +0.0% | 30.55 |
| 0.99 | faiss | 1,255 | +0.0% | +0.0% to +0.0% | +0.0% | 2.29 | 3.06 | +0.0% | 118.45 |
| 0.90 | zero_bias | 10,027 | +1.9% | +1.6% to +2.0% | +0.0% | 0.41 | 0.51 | -2.8% | 14.83 |
| 0.95 | zero_bias | 4,818 | +1.0% | +0.9% to +1.1% | +0.0% | 0.71 | 0.94 | +1.5% | 30.85 |
| 0.99 | zero_bias | 1,251 | +0.3% | -0.1% to +0.4% | +0.0% | 2.31 | 3.14 | +2.4% | 118.83 |
| 0.90 | bias | 10,994 | -7.0% | -7.4% to -6.8% | -8.1% | 0.47 | 0.54 | +2.9% | 13.52 |
| 0.95 | bias | 5,176 | -6.0% | -6.3% to -5.6% | -8.5% | 0.85 | 0.97 | +5.1% | 28.72 |
| 0.99 | bias | 1,285 | -2.3% | -3.0% to -2.2% | -5.7% | 3.01 | 3.80 | +24.0% | 115.69 |
| 0.90 | patience | 9,641 | +6.0% | +5.9% to +6.4% | -7.5% | 0.75 | 1.29 | +146.7% | 15.42 |
| 0.95 | patience | 5,351 | -9.0% | -9.1% to -8.9% | -15.1% | 1.07 | 2.17 | +135.0% | 27.79 |
| 0.99 | patience | 1,474 | -14.9% | -15.3% to -14.8% | -17.6% | 3.00 | 6.70 | +118.6% | 100.83 |
| 0.90 | both | 10,231 | -0.1% | -0.2% to +0.1% | -14.0% | 0.82 | 1.41 | +169.7% | 14.53 |
| 0.95 | both | 5,598 | -13.1% | -13.2% to -12.9% | -21.3% | 1.30 | 2.92 | +216.5% | 26.56 |
| 0.99 | both | 1,503 | -16.5% | -16.9% to -15.5% | -22.8% | 3.52 | 7.23 | +135.8% | 98.90 |

| Session | Finished | Guard mode | Repeats | Load before | Load after | Max foreign CPU per repeat | Flagged repeats |
|---|---|---|---:|---|---|---:|---:|
| 1 | 2026-12-25T19:49:08-0800 | load+foreign | 7 | [0.33, 1.88, 2.71] | [12.5, 11.87, 8.33] | 1.6% | 0 |
| 2 | 2026-12-25T20:07:46-0800 | foreign-cpu fallback | 7 | [0.69, 4.3, 6.0] | [12.59, 11.97, 9.73] | 1.5% | 0 |
| 3 | 2026-12-25T20:29:37-0800 | load+foreign | 7 | [0.4, 5.39, 7.53] | [12.07, 11.88, 10.72] | 2.7% | 0 |

Cost assumes $0.0446/vCPU-hour (AWS c7i on-demand, us-east-1, Dec 2026: $0.714/h
for 16 vCPUs; 1-year reserved $0.031, spot about $0.025) and the measured 12-thread throughput
(Ryzen 5 7600X, 6 cores x 2 threads). The percentage change carries over between machines; the
dollar figure is indicative and scales linearly in the price. It counts search CPU only: memory,
storage and the rest of a serving stack are not included, and the saving does not reduce RAM.

Zero-bias code-path overhead vs index.search at the same nprobe: 48: +1.9%, 51: +2.0%, 64: +1.6%, 108: +1.1%, 115: +0.9%, 256: +0.5%, 435: +0.3%, 460: +0.3%
