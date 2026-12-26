"""Fit biases for an engine other than Faiss, from its centroids and list assignments alone.

python examples/other_engine.py
"""

import numpy as np
from _data import skewed

import ivf_tune

xb, xq = skewed()
# Stand-ins for what the engine exposes: its list centroids and the list of each stored vector.
rng = np.random.default_rng(1)
centroids = xb[rng.choice(len(xb), 256, replace=False)]
assignments = ((xb[:, None, :] - centroids[None]) ** 2).sum(axis=2).argmin(axis=1)

backend = ivf_tune.ArrayBackend(centroids, assignments, metric="l2", base=xb)  # or truth= in fit
tuning = ivf_tune.fit(backend, xq[:20_000], target=0.9)  # recall measured as list coverage
print(f"{tuning.report.routing.value}: nprobe {tuning.nprobe}, work {tuning.report.work_change:+.1%}")

lists, coarse = ivf_tune.route(backend, tuning, xq[20_000:])  # scan these with the engine's own code
print(f"lists to scan for the first query, best first: {lists[0].tolist()}")
# Or add tuning.bias to the engine's own list scores (higher is better; for L2, score = -distance).
