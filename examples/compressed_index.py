"""Tune a compressed index (IVF + 8-bit scalar codes): exact neighbors come from the original vectors.

python examples/compressed_index.py
"""

import faiss
from _data import skewed

import ivf_tune

xb, xq = skewed()
index = faiss.index_factory(xb.shape[1], "IVF256,SQ8")
index.train(xb)
index.add(xb)

# Row i of xb is stored id i. With add_with_ids, also pass base_ids=; or pass truth= (n, k) instead.
tuning = ivf_tune.fit(index, xq[:20_000], base=xb, target=0.9)
r = tuning.report
print(f"{r.routing.value}: nprobe {r.centroids.nprobe} -> {tuning.nprobe}, work {r.work_change:+.1%}")

D, I = ivf_tune.search(index, tuning, xq[20_000:], k=10)
truth = ivf_tune.exact_neighbors(index, xq[20_000:], 10, base=xb)
print(f"served recall@10: {ivf_tune.recall_at_k(I, truth).mean():.3f}")
