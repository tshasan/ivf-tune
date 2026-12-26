"""Fit a tuning for a Faiss IVF-Flat index, save it, and search with it. Runs in well under a minute.

python examples/quickstart.py
"""

import faiss
from _data import skewed

import ivf_tune

xb, xq = skewed()
index = faiss.index_factory(xb.shape[1], "IVF256,Flat")
index.train(xb)
index.add(xb)

sample, queries = xq[:20_000], xq[20_000:]  # fit on a sample of real queries, serve the rest
tuning = ivf_tune.fit(index, sample, k=10, target=0.95, verbose=True)
tuning.save("tuning.npz")

r = tuning.report
print(f"routing: {r.routing.value} ({r.reason}); nprobe {r.centroids.nprobe} -> {tuning.nprobe}")
print(f"work on held-out check queries: {r.work_change:+.1%} at recall@10 {r.tuned.check_recall:.3f}")

D, I = ivf_tune.search(index, tuning, queries, k=10)  # same (D, I) as index.search
truth = ivf_tune.exact_neighbors(index, queries, 10)
print(f"served recall@10 on {len(queries):,} new queries: {ivf_tune.recall_at_k(I, truth).mean():.3f}")
