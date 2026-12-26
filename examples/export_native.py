"""Bake a tuning into a plain Faiss index file (IVF-Flat): serve it with no ivf_tune installed.

python examples/export_native.py
"""

import faiss
import numpy as np
from _data import skewed

import ivf_tune

xb, xq = skewed()
index = faiss.index_factory(xb.shape[1], "IVF256,Flat")
index.train(xb)
index.add(xb)
tuning = ivf_tune.fit(index, xq[:20_000])

native = ivf_tune.apply(index, tuning)  # shares the lists with `index`; nprobe preset
faiss.write_index(native, "tuned.faiss")

served = faiss.read_index("tuned.faiss")  # e.g. in a C++ service: faiss::read_index("tuned.faiss")
D, I = served.search(xq[20_000:], 10)
D0, I0 = ivf_tune.search(index, tuning, xq[20_000:], k=10)
print(f"same results as ivf_tune.search: {np.array_equal(I, I0)}; nprobe {served.nprobe}")
