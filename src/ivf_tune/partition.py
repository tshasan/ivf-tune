"""The geometry routing needs: centroids, list sizes and metric, independent of any vector library."""

from __future__ import annotations

import hashlib

import numpy as np
from numpy.typing import ArrayLike

from ._kernels import rows_per_chunk, topk
from ._types import F32, F64, I64, METRICS, Metric


class Partition:
    """Centroids, list sizes and metric of an IVF-style index.

    Routing score of list c for query x (higher is better), with b_c the per-list bias:

        ip:  <x, c> + b_c
        l2:  2<x', c'> - |c'|^2 + b_c      (x' = x - mu, c' = c - mu, mu = mean centroid)

    The L2 form equals |x'|^2 - |x' - c'|^2 + b_c: a power diagram, ranked exactly like nearest centroid
    when b = 0. Centring at mu keeps float32 precision when the data sit far from the origin.

    Every score is one inner product of the augmented query [x', 1] with a row of the augmented router
    [c or 2c', b - 0 or b - |c'|^2], so routing is a single top-k inner-product search.
    """

    __slots__ = ("_biased", "_router", "centroids", "fingerprint", "metric", "mu", "nlist", "sizes")

    def __init__(self, centroids: ArrayLike, sizes: ArrayLike, metric: Metric) -> None:
        if metric not in METRICS:
            raise ValueError(f"metric must be one of {METRICS}; got {metric!r}")
        c = np.ascontiguousarray(centroids, dtype=np.float32)
        if c.ndim != 2 or len(c) == 0:
            raise ValueError(f"centroids must have shape (nlist, d) with nlist >= 1; got {c.shape}")
        s = np.ascontiguousarray(sizes, dtype=np.int64)
        if s.shape != (len(c),) or (s < 0).any():
            raise ValueError(f"sizes must be {len(c)} non-negative counts; got shape {s.shape}")
        raw: F64 = c.astype(np.float64)
        self.metric: Metric = metric
        self.nlist = len(c)
        self.centroids: F32 = c
        self.sizes: I64 = s
        self.mu: F32 = (raw.mean(axis=0) if metric == "l2" else np.zeros(c.shape[1])).astype(np.float32)
        centred = raw - self.mu
        if metric == "ip":
            router = np.hstack([centred, np.zeros((self.nlist, 1))])
        else:
            router = np.hstack([2 * centred, -(centred**2).sum(axis=1, keepdims=True)])
        self._router: F32 = np.ascontiguousarray(router, dtype=np.float32)
        self._biased: tuple[F32, F32] | None = None
        digest = hashlib.sha256(metric.encode() + c.tobytes()).hexdigest()
        self.fingerprint = f"{self.nlist}:{c.shape[1]}:{digest[:32]}"

    @property
    def dim(self) -> int:
        return int(self.centroids.shape[1])

    @property
    def ntotal(self) -> int:
        return int(self.sizes.sum())

    def zero_bias(self) -> F32:
        return np.zeros(self.nlist, dtype=np.float32)

    def check_bias(self, bias: ArrayLike) -> F32:
        b = np.ascontiguousarray(bias, dtype=np.float32)
        if b.shape != (self.nlist,):
            raise ValueError(f"bias must have shape ({self.nlist},); got {b.shape}")
        if not np.isfinite(b).all():
            raise ValueError("bias contains NaN or infinite values")
        return b

    def augment(self, x: F32) -> F32:
        """[x - mu, 1] as float32 C-contiguous (n, d + 1)."""
        out: F32 = np.empty((len(x), self.dim + 1), dtype=np.float32)
        np.subtract(x, self.mu, out=out[:, :-1])
        out[:, -1] = 1.0
        return out

    def router(self, bias: F32 | None = None) -> F32:
        """Augmented router rows; inner product with augment(x) is the routing score."""
        if bias is None or not bias.any():
            return self._router
        # One-entry memo: a search reuses the same bias for every block and step, and copying the
        # (nlist, d + 1) router each time dominated small-batch latency.
        memo = self._biased
        if memo is not None and (memo[0] is bias or np.array_equal(memo[0], bias)):
            return memo[1]
        r: F32 = self._router.copy()
        r[:, -1] += bias
        self._biased = (bias.copy(), r)
        return r

    def scores(self, x: F32, bias: F32 | None = None) -> F32:
        """Dense (n, nlist) routing scores. For L2 they omit the per-query constant |x'|^2."""
        s: F32 = self.augment(x) @ self.router(bias).T
        return s

    def label_scores(self, x: F32, lists: I64) -> F32:
        """Unbiased routing score of the given lists, (n, w), without the dense (n, nlist) matrix."""
        return self._gathered(self.augment(x), lists)

    def _gathered(self, xa: F32, lists: I64) -> F32:
        """Inner product of each augmented query with the unbiased router rows it names, one column at a
        time so memory stays at (n, d) rather than (n, w, d)."""
        out: F32 = np.empty(lists.shape, dtype=np.float32)
        for j in range(lists.shape[1]):
            out[:, j] = np.einsum("nd,nd->n", xa, self._router[lists[:, j]])
        return out

    def route(self, x: F32, nprobe: int, bias: F32 | None = None) -> tuple[I64, F32]:
        """The nprobe best lists per query, best first, and the coarse distances an IVF scan expects.

        Coarse distances are the plain centroid distances (the bias only reorders lists), recomputed for
        the chosen lists rather than recovered as score - bias, so they stay exact for any bias size.
        A library's own scan code then computes the same residuals and distances as without a bias."""
        nprobe = max(1, min(int(nprobe), self.nlist))
        xa = self.augment(x)
        score, lists = topk(xa, self.router(bias), nprobe, "ip")
        biased = bias is not None and bool(bias.any())
        return lists, self.coarse(xa, lists, None if biased else score)

    def coarse(self, xa: F32, lists: I64, plain: F32 | None = None) -> F32:
        """Plain centroid distances of `lists` (n, w) for augmented queries `xa`, as an IVF scan expects:
        inner products, or squared L2 distances. `plain`: the unbiased routing scores of those lists,
        if already known (they are the top-k scores when the bias is zero)."""
        if plain is None:
            plain = self._gathered(xa, lists)
        if self.metric == "ip":
            return plain
        x2 = np.einsum("nd,nd->n", xa[:, :-1], xa[:, :-1])
        out: F32 = np.subtract(x2[:, None], plain, dtype=np.float32)
        return out

    def chunk_rows(self, depth: int = 1) -> int:
        """Queries per chunk so an (rows, nlist, depth) block stays under the dense-cell budget."""
        return rows_per_chunk(self.nlist, depth)

    def __repr__(self) -> str:
        return f"Partition(nlist={self.nlist}, dim={self.dim}, metric={self.metric!r}, ntotal={self.ntotal})"
