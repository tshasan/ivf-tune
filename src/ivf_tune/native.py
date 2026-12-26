"""Bake a tuning into a plain Faiss index, so serving needs no ivf_tune at all.

For IVF-Flat, the biased routing is itself a nearest-neighbor search: the routing score of list c is
the inner product of the augmented query [x - mu, 1] with the augmented router row of c (see
Partition). A quantizer that applies that affine map (a LinearTransform) and then searches the router
rows by inner product (an IndexFlatIP) therefore ranks lists exactly as ivf_tune.search does. Flat
lists store raw vectors and ignore the coarse distances, so the scan and the results are unchanged.

Residual codes (SQ with by_residual, PQ, fast-scan) need the real centroid of each list and its
coarse distance at scan time, which this quantizer cannot give: for them use ivf_tune.search.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._types import F32
from .tuning import Tuning


def apply(index: Any, tuning: Tuning) -> Any:
    """A new faiss.IndexIVFFlat that routes by `tuning` with plain index.search, nprobe preset.

    The result shares the inverted lists of `index` (no vectors are copied) and keeps `index` alive.
    It is a snapshot of the routing: add vectors to the original index and call apply again, since
    adding through the result would assign new vectors by the biased routing. faiss.write_index writes
    it as an ordinary Faiss file that faiss.read_index (C++, Python or any binding) loads on its own.

    ValueError for indexes other than IndexIVFFlat (compressed codes need ivf_tune.search), or a
    tuning fitted on a different index. Early stopping (tuning.stopping) is not part of the result.
    """
    from .api import as_backend
    from .backends.faiss_ivf import as_ivf, faiss  # ImportError with an install hint if faiss is missing

    ivf = as_ivf(index)
    if type(ivf) is not faiss.IndexIVFFlat:
        raise ValueError(
            f"apply() needs an IndexIVFFlat; {type(ivf).__name__} stores residual or compressed codes "
            "that need the real centroids at scan time. Use ivf_tune.search(index, tuning, x, k)"
        )
    part = as_backend(index).partition  # the caller's object, so the cached backend is reused
    tuning.check(part)
    d, nlist = part.dim, part.nlist

    transform = faiss.LinearTransform(d, d + 1, True)
    A: F32 = np.zeros((d + 1, d), dtype=np.float32)
    A[:d] = np.eye(d, dtype=np.float32)
    b: F32 = np.concatenate([-part.mu, np.ones(1, dtype=np.float32)]).astype(np.float32)
    faiss.copy_array_to_vector(A.ravel(), transform.A)
    faiss.copy_array_to_vector(b, transform.b)
    transform.is_trained = True
    rows = faiss.IndexFlatIP(d + 1)
    rows.add(np.ascontiguousarray(part.router(tuning.bias)))
    quantizer = faiss.IndexPreTransform(transform, rows)

    out: Any = faiss.IndexIVFFlat(quantizer, d, nlist, ivf.metric_type)
    out.replace_invlists(ivf.invlists, False)
    out.ntotal = ivf.ntotal
    out.is_trained = True
    out.nprobe = min(int(tuning.nprobe), nlist)
    # Python owns the quantizer chain and the original index; keep them alive as long as `out`.
    out.referenced_objects = [quantizer, transform, rows, ivf, index]
    return out
