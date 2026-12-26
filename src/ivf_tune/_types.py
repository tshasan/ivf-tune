"""Array and metric aliases shared by every module."""

from __future__ import annotations

from typing import Literal, TypeAlias

import numpy as np
from numpy.typing import NDArray

Metric: TypeAlias = Literal["ip", "l2"]
"""Inner product (higher is closer) or squared Euclidean distance (lower is closer)."""

F32: TypeAlias = NDArray[np.float32]
F64: TypeAlias = NDArray[np.float64]
I32: TypeAlias = NDArray[np.int32]
I64: TypeAlias = NDArray[np.int64]
Bool: TypeAlias = NDArray[np.bool_]

METRICS: tuple[Metric, ...] = ("ip", "l2")


class UnsupportedIndexError(TypeError, ValueError):
    """The object is not an index ivf_tune can read (not an IVF index, wrapped, on the GPU, ...).

    A TypeError, and also a ValueError so that code written for 0.2 (which raised ValueError for some of
    these cases) keeps working."""


def as_queries(x: object, dim: int, name: str = "queries") -> F32:
    """float32 C-contiguous (n, dim) view or copy of `x`; ValueError if it cannot be queries."""
    a = np.ascontiguousarray(x, dtype=np.float32)
    if a.ndim != 2 or a.shape[1] != dim:
        raise ValueError(f"{name} must have shape (n, {dim}); got {a.shape}")
    if not np.isfinite(a).all():
        raise ValueError(f"{name} contain NaN or infinite values")
    return a
