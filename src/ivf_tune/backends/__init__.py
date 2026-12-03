"""Backends adapt a vector library to ivf_tune. `FaissIVF` imports faiss lazily."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .arrays import ArrayBackend
from .base import Backend, ExactSearch, NativeSearch, Searchable

if TYPE_CHECKING:
    from .faiss_ivf import FaissIVF

__all__ = ["ArrayBackend", "Backend", "ExactSearch", "FaissIVF", "NativeSearch", "Searchable"]


def __getattr__(name: str) -> Any:
    if name == "FaissIVF":
        from .faiss_ivf import FaissIVF

        return FaissIVF
    raise AttributeError(name)
