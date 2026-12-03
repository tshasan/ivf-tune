"""ivf_tune: make an existing IVF vector index reach the same recall with less work.

    import ivf_tune
    tuning = ivf_tune.fit(index, sample_queries)        # 4 bytes per list + a probe count
    tuning.save("tuning.npz")
    D, I = ivf_tune.search(index, tuning, queries, k=10)

`index` is a Faiss IndexIVF, or any engine wrapped as a Backend (see ivf_tune.ArrayBackend).
"""

from ._fit import DEFAULT_ARMS, Arm
from .api import as_backend, exact_neighbors, fit, route, search
from .backends import ArrayBackend, Backend, ExactSearch, Searchable
from .partition import Partition
from .tuning import ArmResult, ProbeSummary, Report, Routing, ShiftResult, Tuning

__all__ = [
    "DEFAULT_ARMS",
    "Arm",
    "ArmResult",
    "ArrayBackend",
    "Backend",
    "ExactSearch",
    "Partition",
    "ProbeSummary",
    "Report",
    "Routing",
    "Searchable",
    "ShiftResult",
    "Tuning",
    "as_backend",
    "exact_neighbors",
    "fit",
    "route",
    "search",
]
__version__ = "0.2.0"
