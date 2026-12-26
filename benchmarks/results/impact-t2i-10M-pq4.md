# T2I-10M, IVF16384,PQ100x4fs (inner product) + exact float rerank

10,000 held-out text queries, recall@10 after reranking 1000 candidates (k_factor 100, chosen for plain Faiss on held-out fit queries). Patience opens 8 lists per step and counts patience in steps (patience_chunk = 8), up to 768 lists. Throughput: 12 threads, batches of 10,000 queries, median over 1 session(s) x 7 repeats (7 batches per setting), idle-machine guard per session. Every arm is read at exactly the target recall by interpolating between the two settings that bracket it. zero_bias is ivf-tune's code path with zero biases at Faiss's own nprobe (same lists, same recall).

| Target | Arm | QPS | Time vs Faiss | Session range | Work vs Faiss | p50 ms | p99 ms | p99 vs Faiss | $ per 1B queries |
|---:|---|---:|---:|---|---:|---:|---:|---:|---:|
| 0.90 | faiss | 16,425 | +0.0% | +0.0% to +0.0% | +0.0% | n/a | n/a | n/a | 9.05 |
| 0.95 | faiss | 11,872 | +0.0% | +0.0% to +0.0% | +0.0% | n/a | n/a | n/a | 12.52 |
| 0.90 | zero_bias | 15,425 | +6.5% | +6.5% to +6.5% | +0.0% | n/a | n/a | n/a | 9.64 |
| 0.95 | zero_bias | 10,713 | +10.8% | +10.8% to +10.8% | +0.0% | n/a | n/a | n/a | 13.88 |
| 0.90 | bias | 15,440 | +6.4% | +6.4% to +6.4% | -9.3% | n/a | n/a | n/a | 9.63 |
| 0.95 | bias | 9,784 | +21.3% | +21.3% to +21.3% | -8.9% | n/a | n/a | n/a | 15.19 |
| 0.90 | patience | 5,619 | +192.3% | +192.3% to +192.3% | -8.2% | n/a | n/a | n/a | 26.46 |
| 0.95 | patience | 1,854 | +540.4% | +540.4% to +540.4% | -15.5% | n/a | n/a | n/a | 80.20 |
| 0.90 | both | 6,132 | +167.9% | +167.9% to +167.9% | -15.2% | n/a | n/a | n/a | 24.24 |
| 0.95 | both | 2,035 | +483.2% | +483.2% to +483.2% | -21.8% | n/a | n/a | n/a | 73.04 |

| Session | Finished | Guard mode | Repeats | Load before | Load after | Max foreign CPU per repeat | Flagged repeats |
|---|---|---|---:|---|---|---:|---:|
| 1 | 2026-12-25T21:06:50-0800 | load+foreign | 7 | [0.33, 1.59, 5.23] | [10.04, 8.89, 8.03] | 7.0% | 3 |

Cost assumes $0.0446/vCPU-hour (AWS c7i on-demand, us-east-1, Dec 2026: $0.714/h
for 16 vCPUs; 1-year reserved $0.031, spot about $0.025) and the measured 12-thread throughput
(Ryzen 5 7600X, 6 cores x 2 threads). The percentage change carries over between machines; the
dollar figure is indicative and scales linearly in the price. It counts search CPU only: memory,
storage and the rest of a serving stack are not included, and the saving does not reduce RAM.

Zero-bias code-path overhead vs index.search at the same nprobe: 64: +5.2%, 70: +8.7%, 256: +5.7%, 281: +7.7%, 307: +18.8%
