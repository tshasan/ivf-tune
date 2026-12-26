"""ivf_tune: make an existing IVF vector index reach the same recall with less work.

    import ivf_tune
    tuning = ivf_tune.fit(index, sample_queries)        # 4 bytes per list + a probe count
    tuning.save("tuning.npz")
    D, I = ivf_tune.search(index, tuning, queries, k=10)
    native = ivf_tune.apply(index, tuning)              # IVF-Flat: a plain Faiss index, no ivf_tune

`index` is a Faiss IndexIVF, or any engine wrapped as a Backend (see ivf_tune.ArrayBackend).
"""

from ._fit import DEFAULT_ARMS, Arm
from ._types import UnsupportedIndexError
from .api import as_backend, exact_neighbors, fit, recall_at_k, route, search
from .backends import ArrayBackend, Backend, ExactSearch, Searchable
from .native import apply
from .partition import Partition
from .tuning import ArmResult, Patience, ProbeSummary, Report, Routing, ShiftResult, Tuning

__all__ = [
    "DEFAULT_ARMS",
    "Arm",
    "ArmResult",
    "ArrayBackend",
    "Backend",
    "ExactSearch",
    "Partition",
    "Patience",
    "ProbeSummary",
    "Report",
    "Routing",
    "Searchable",
    "ShiftResult",
    "Tuning",
    "UnsupportedIndexError",
    "__version__",
    "apply",
    "as_backend",
    "exact_neighbors",
    "fit",
    "recall_at_k",
    "route",
    "search",
]
__version__ = "0.3.0.dev0"
