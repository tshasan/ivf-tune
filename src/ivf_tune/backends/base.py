"""What ivf_tune needs from a vector library, as three small protocols.

Fitting needs only a `Backend`: the partition and which list holds each stored id. Exact ground
truth and real search are optional extras a backend may add. Without `Searchable`, the probe count
is chosen from list coverage, which equals recall@k for uncompressed lists.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from .._types import F32, I32, I64
from ..partition import Partition


@runtime_checkable
class Backend(Protocol):
    @property
    def partition(self) -> Partition: ...

    def owners(self, ids: I64) -> I32:
        """List holding each stored id, same shape as `ids`. ValueError if an id is not stored."""
        ...


@runtime_checkable
class ExactSearch(Protocol):
    def exact_neighbors(self, x: F32, k: int) -> I64:
        """Exact top-k stored ids of each query (n, k)."""
        ...


@runtime_checkable
class NativeSearch(Protocol):
    def search_native(self, x: F32, k: int, nprobe: int) -> tuple[F32, I64]:
        """The library's own nearest-centroid search at `nprobe`: used when a tuning has no bias."""
        ...


@runtime_checkable
class Searchable(Protocol):
    def search_lists(self, x: F32, lists: I64, coarse: F32, k: int) -> tuple[F32, I64]:
        """Scan exactly the given lists per query (n, nprobe), best first, and return (D, I) like the
        library's own search would. `coarse` holds the plain centroid distances of those lists."""
        ...
