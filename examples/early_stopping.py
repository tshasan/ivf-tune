"""Per-query early stopping (experimental): stop a query once its top 10 stops changing.

python examples/early_stopping.py
"""

import faiss
from _data import skewed

import ivf_tune

xb, xq = skewed()
index = faiss.index_factory(xb.shape[1], "IVF256,Flat")
index.train(xb)
index.add(xb)
tuning = ivf_tune.fit(index, xq[:20_000], target=0.95)

queries = xq[20_000:]
truth = ivf_tune.exact_neighbors(index, queries, 10)
_, I = ivf_tune.search(index, tuning, queries, k=10)
print(f"fixed nprobe {tuning.nprobe}: recall@10 {ivf_tune.recall_at_k(I, truth).mean():.3f}")

# Pick patience on held-out queries, not on the ones you report. Every query opens at least
# (patience + 1) x chunk lists, so with few lists keep chunk small.
for patience in (1, 2, 4, 8):
    stop = ivf_tune.Patience(patience, chunk=2, max_probes=128)
    _, I, probes = ivf_tune.search(index, tuning, queries, k=10, stop=stop, return_probes=True)
    recall = ivf_tune.recall_at_k(I, truth).mean()
    print(f"patience {patience}: recall@10 {recall:.3f}, mean lists opened {probes.mean():.1f}")

tuning = tuning.with_stopping(ivf_tune.Patience(4, chunk=2, max_probes=128))  # saved with the tuning
