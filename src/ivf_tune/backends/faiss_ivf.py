"""Faiss backend: reads an IndexIVF through its C++ API and scans lists with search_preassigned."""

from __future__ import annotations

from functools import cached_property
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from .._kernels import topk
from .._types import F32, I32, I64, Metric, as_queries
from ..partition import Partition
from .arrays import owners_from_sorted

try:
    import faiss
except ImportError as error:  # pragma: no cover
    raise ImportError("the Faiss backend needs faiss: pip install 'ivf-tune[faiss]'") from error

CHUNK = 8192
"""Queries per search_preassigned call: bounds the routing buffers, keeps OpenMP batches large."""


def as_ivf(index: Any) -> Any:
    """`index` downcast to its IndexIVF class, or ValueError."""
    ivf = faiss.downcast_index(index) if isinstance(index, faiss.Index) else index
    if not isinstance(ivf, faiss.IndexIVF):
        raise ValueError(
            "ivf_tune needs a faiss.IndexIVF (IndexIVFFlat, IndexIVFPQ, ...); unwrap "
            "IndexPreTransform / IndexIDMap and transform queries yourself"
        )
    if ivf.metric_type not in (faiss.METRIC_INNER_PRODUCT, faiss.METRIC_L2):
        raise ValueError("only inner-product and L2 IVF indexes are supported")
    if not ivf.is_trained:
        raise ValueError("index is not trained")
    return ivf


def _ivf_params(nprobe: int) -> Any:
    params = faiss.SearchParametersIVF()
    params.nprobe = int(nprobe)
    return params


def _stamp(ivf: Any) -> tuple[int, int, bytes]:
    """Cheap state of an index: changes when it is retrained (sampled centroids) or grown (ntotal)."""
    rows = np.unique(np.linspace(0, ivf.nlist - 1, num=min(8, ivf.nlist)).astype(np.int64))
    sample = np.stack([ivf.quantizer.reconstruct(int(r)) for r in rows])
    return int(ivf.nlist), int(ivf.ntotal), sample.astype(np.float32).tobytes()


class FaissIVF:
    """A Faiss IndexIVF of any code type, inner product or L2.

    base / base_ids: stored vectors (row-aligned with the ids passed to add_with_ids, or row i = id i)
    for exact ground truth on compressed indexes. IVF-Flat computes ground truth from its own lists.
    """

    def __init__(self, index: Any, base: ArrayLike | None = None, base_ids: ArrayLike | None = None) -> None:
        ivf = as_ivf(index)
        self.index = ivf
        self.stamp = _stamp(ivf)
        nlist = int(ivf.nlist)
        invlists = ivf.invlists
        sizes = np.fromiter((invlists.list_size(c) for c in range(nlist)), dtype=np.int64, count=nlist)
        metric: Metric = "ip" if ivf.metric_type == faiss.METRIC_INNER_PRODUCT else "l2"
        self._partition = Partition(ivf.quantizer.reconstruct_n(0, nlist), sizes, metric)
        self.flat_quantizer = isinstance(faiss.downcast_index(ivf.quantizer), faiss.IndexFlat)
        self._base = None if base is None else as_queries(base, ivf.d, "base")
        self._base_ids = None if base_ids is None else np.ascontiguousarray(base_ids, dtype=np.int64)
        if self._base is not None and len(self._base) != ivf.ntotal:
            raise ValueError(f"base has {len(self._base):,} rows but the index stores {ivf.ntotal:,} vectors")
        if self._base_ids is not None and (self._base is None or self._base_ids.shape != (len(self._base),)):
            raise ValueError("base_ids needs base, and one id per row of base")

    @property
    def partition(self) -> Partition:
        return self._partition

    def is_current(self) -> bool:
        """True while the index has the centroids and contents this backend was read from."""
        return _stamp(self.index) == self.stamp

    @cached_property
    def _sorted_ids(self) -> tuple[I64, I32]:
        """Stored ids sorted, and the list holding each: one memcpy per list out of the C++ invlists."""
        invlists = self.index.invlists
        sizes = self._partition.sizes
        ids = np.empty(int(sizes.sum()), dtype=np.int64)
        owners = np.repeat(np.arange(len(sizes), dtype=np.int32), sizes)
        at = 0
        for c, n in enumerate(sizes.tolist()):
            if n == 0:
                continue
            ptr = invlists.get_ids(c)
            try:
                ids[at : at + n] = faiss.rev_swig_ptr(ptr, n)
            finally:
                invlists.release_ids(c, ptr)
            at += n
        order = np.argsort(ids, kind="stable")
        ids, owners = ids[order], owners[order]
        if np.any(ids[1:] == ids[:-1]):
            raise ValueError("index stores some id more than once")
        return ids, owners

    def owners(self, ids: I64) -> I32:
        return owners_from_sorted(ids, *self._sorted_ids)

    def exact_neighbors(self, x: F32, k: int) -> I64:
        """Exact top-k ids: brute force over `base` in Faiss's C++ kernels, else a full scan of IVF-Flat."""
        if self._base is None:
            if not isinstance(self.index, faiss.IndexIVFFlat):
                raise ValueError(
                    "compressed index: pass the base vectors (base=) or exact truth ids (truth=)"
                )
            return self._full_search(x, k)
        _, rows = topk(x, self._base, k, self._partition.metric)
        if self._base_ids is not None:
            truth = self._base_ids[rows]
        else:
            ids, _ = self._sorted_ids
            if not np.array_equal(ids, np.arange(len(ids))):
                raise ValueError(
                    "the index uses custom ids (add_with_ids): pass base_ids, the id of each "
                    "row of base, or pass exact truth ids instead"
                )
            truth = rows
        self._check_alignment(x, truth, k)
        return truth

    def _full_search(self, x: F32, k: int) -> I64:
        _, I = self.index.search(x, k, params=_ivf_params(self.index.nlist))
        return np.asarray(I, dtype=np.int64)

    def _check_alignment(self, x: F32, truth: I64, k: int, sample: int = 64, floor: float = 0.1) -> None:
        """Catch base rows that do not line up with stored ids (e.g. add_with_ids with a permutation).

        A full-probe search finds the true neighbors (IVF-Flat) or a good share of them (compressed
        codes). If it shares almost none of them with the brute-force ids, the ids are wrong."""
        m = min(sample, len(x))
        if m == 0:
            return
        got = self._full_search(x[:m], k)
        overlap = float((got[:, :, None] == truth[:m, None, :]).any(axis=1).mean())
        if overlap < floor:
            raise ValueError(
                f"exact neighbors from base= share only {100 * overlap:.1f}% of ids with a full "
                "search of the index: row i of base is probably not stored id i. Pass base_ids "
                "(the id of each row), or exact truth ids"
            )

    def search_native(self, x: F32, k: int, nprobe: int) -> tuple[F32, I64]:
        """Plain index.search with per-call nprobe; the caller's index.nprobe is left alone."""
        D, I = self.index.search(x, k, params=_ivf_params(min(int(nprobe), int(self.index.nlist))))
        return D, I

    def search_lists(self, x: F32, lists: I64, coarse: F32, k: int) -> tuple[F32, I64]:
        """IndexIVF::search_preassigned on the given lists, straight into preallocated outputs.

        Calls the C++ entry point with per-call SearchParametersIVF, so the caller's index.nprobe is never
        touched. search_preassigned schedules threads worse than search() in parallel_mode 0 (about 40%
        slower on 1M IVF-Flat, 6 threads); mode 3 matches search(), so it is set for the call and restored.
        Not safe to call concurrently with other code that changes index.parallel_mode."""
        ivf = self.index
        n, nprobe = lists.shape
        D = np.empty((n, k), dtype=np.float32)
        I = np.empty((n, k), dtype=np.int64)
        params = _ivf_params(nprobe)
        saved = ivf.parallel_mode
        if saved & 0xFF == 0:
            ivf.parallel_mode = (saved & ~0xFF) | 3
        try:
            for s in range(0, n, CHUNK):
                e = min(n, s + CHUNK)
                xs = np.ascontiguousarray(x[s:e])
                ls = np.ascontiguousarray(lists[s:e])
                ds = np.ascontiguousarray(coarse[s:e], dtype=np.float32)
                ivf.search_preassigned_c(
                    e - s,
                    faiss.swig_ptr(xs),
                    k,
                    faiss.swig_ptr(ls),
                    faiss.swig_ptr(ds),
                    faiss.swig_ptr(D[s:e]),
                    faiss.swig_ptr(I[s:e]),
                    False,
                    params,
                )
        finally:
            ivf.parallel_mode = saved
        return D, I
