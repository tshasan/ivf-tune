"""A fitted tuning (biases + probe count) and its report, saved as a plain .npz."""

from __future__ import annotations

import json
import warnings
from dataclasses import asdict, dataclass, replace
from enum import Enum
from os import PathLike
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np

from ._fit import Arm
from ._types import F32, METRICS, Metric
from .partition import Partition

FORMAT = 3
"""Tuning file format written by save(). load() also reads format 2 (ivf-tune 0.2)."""
READABLE_FORMATS = (2, 3)
NTOTAL_DRIFT = 0.2
"""Tuning.check warns when the index holds this much more or fewer vectors than at fit time."""


class Routing(str, Enum):
    """What a tuning routes by."""

    BIASES = "biases"
    """Centroid score plus the learned per-list bias."""
    CENTROIDS = "centroids"
    """Plain centroid score (all-zero bias): the biases did not pass the checks."""


@dataclass(frozen=True)
class Patience:
    """Per-query early stopping (the patience rule of Busolin et al., CIKM 2024, in a variant).

    Lists are opened in routing order, `chunk` at a time. A query stops once `patience` consecutive
    steps leave its running top-`stop_k` unchanged, or after `max_probes` lists. Unlike the original
    rule, any change of the top-`stop_k` resets the count (overlap threshold 1), and the count moves in
    steps of `chunk` lists, so every query opens at least (patience + 1) x chunk lists (or max_probes).
    """

    patience: int
    chunk: int = 8
    max_probes: int = 512
    stop_k: int | None = None
    """A step counts as a change only if it alters the running top-stop_k (default: all k). Set it to
    the final answer size when k is a larger candidate pool for reranking."""

    def __post_init__(self) -> None:
        if min(self.patience, self.chunk, self.max_probes) < 1:
            raise ValueError("patience, chunk and max_probes must be at least 1")
        if self.stop_k is not None and self.stop_k < 1:
            raise ValueError(f"stop_k must be at least 1; got {self.stop_k}")


@dataclass(frozen=True)
class ArmResult:
    arm: Arm
    select_work_interp: float


@dataclass(frozen=True)
class ProbeSummary:
    """A routing at a whole probe count: chosen on select queries, reported on check queries."""

    nprobe: int
    select_work: float
    check_recall: float
    check_work: float


@dataclass(frozen=True)
class ShiftResult:
    queries: int
    centroids_work_interp: float
    biases_work_interp: float


@dataclass(frozen=True)
class Report:
    metric: Metric
    nlist: int
    k: int
    target: float
    fit_queries: int
    select_queries: int
    check_queries: int
    measure: Literal["search", "coverage"]
    """How recall was measured when choosing probe counts: real search, or list coverage."""
    centroids_select_work_interp: float
    arms: tuple[ArmResult, ...]
    chosen_arm: Arm | None
    routing: Routing
    reason: str
    shift: ShiftResult | None
    centroids: ProbeSummary
    tuned: ProbeSummary

    @property
    def work_change(self) -> float:
        """Relative change in work on the check queries, tuned vs centroids (negative is a saving)."""
        return self.tuned.check_work / self.centroids.check_work - 1

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["routing"] = self.routing.value
        d["work_change"] = self.work_change
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Report:
        def arm(a: dict[str, Any] | None) -> Arm | None:
            return None if a is None else Arm(**a)

        return cls(
            metric=d["metric"],
            nlist=d["nlist"],
            k=d["k"],
            target=d["target"],
            fit_queries=d["fit_queries"],
            select_queries=d["select_queries"],
            check_queries=d["check_queries"],
            measure=d["measure"],
            centroids_select_work_interp=d["centroids_select_work_interp"],
            arms=tuple(ArmResult(cast(Arm, arm(a["arm"])), a["select_work_interp"]) for a in d["arms"]),
            chosen_arm=arm(d["chosen_arm"]),
            routing=Routing(d["routing"]),
            reason=d["reason"],
            shift=None if d["shift"] is None else ShiftResult(**d["shift"]),
            centroids=ProbeSummary(**d["centroids"]),
            tuned=ProbeSummary(**d["tuned"]),
        )


@dataclass(frozen=True, eq=False)
class Tuning:
    """Per-list biases and a probe count for one index, identified by its centroid fingerprint.

    ntotal: vectors in the index at fit time (None for tunings from ivf-tune 0.2); check() warns when
    the index has grown or shrunk a lot since, because the right biases depend on list sizes.
    stopping: optional per-query early stopping that ivf_tune.search applies by default.
    """

    bias: F32
    nprobe: int
    metric: Metric
    fingerprint: str
    report: Report | None = None
    ntotal: int | None = None
    stopping: Patience | None = None

    @classmethod
    def centroids(cls, partition: Partition, nprobe: int) -> Tuning:
        """The plain nearest-centroid routing at `nprobe`, as a tuning."""
        return cls(
            partition.zero_bias(),
            int(nprobe),
            partition.metric,
            partition.fingerprint,
            ntotal=partition.ntotal,
        )

    @property
    def uses_bias(self) -> bool:
        return bool(np.any(self.bias != 0))

    def with_stopping(self, stopping: Patience | None) -> Tuning:
        """A copy of this tuning that ivf_tune.search runs with `stopping` (None: fixed nprobe)."""
        return replace(self, stopping=stopping)

    def check(self, partition: Partition) -> None:
        """ValueError unless this tuning was fitted on an index with `partition`'s centroids.

        UserWarning if the index now holds more than 20% more or fewer vectors than at fit time."""
        if self.fingerprint != partition.fingerprint or self.metric != partition.metric:
            raise ValueError("this tuning was fitted on a different index (centroids or metric differ)")
        partition.check_bias(self.bias)
        if self.ntotal and abs(partition.ntotal / self.ntotal - 1) > NTOTAL_DRIFT:
            warnings.warn(
                f"the index holds {partition.ntotal:,} vectors but this tuning was fitted at "
                f"{self.ntotal:,}; list sizes have changed, so refit the tuning",
                UserWarning,
                stacklevel=3,
            )

    def save(self, path: str | PathLike[str]) -> Path:
        """Write the tuning as .npz (suffix added if missing) and return the path written."""
        from . import __version__

        p = Path(path)
        if p.suffix != ".npz":
            p = p.with_name(p.name + ".npz")
        report = "null" if self.report is None else json.dumps(self.report.to_dict())
        stopping = "null" if self.stopping is None else json.dumps(asdict(self.stopping))
        np.savez(
            p,
            format=FORMAT,
            version=__version__,
            bias=self.bias,
            nprobe=self.nprobe,
            metric=self.metric,
            fingerprint=self.fingerprint,
            ntotal=-1 if self.ntotal is None else self.ntotal,
            stopping=stopping,
            report=report,
        )
        return p

    @classmethod
    def load(cls, path: str | PathLike[str]) -> Tuning:
        """Read a tuning written by save() (format 3) or by ivf-tune 0.2 (format 2)."""
        with np.load(path, allow_pickle=False) as z:
            if "format" not in z or int(z["format"]) not in READABLE_FORMATS:
                raise ValueError(
                    f"{path}: not an ivf_tune tuning of format {' or '.join(map(str, READABLE_FORMATS))}"
                )
            metric = str(z["metric"])
            if metric not in METRICS:
                raise ValueError(f"{path}: unknown metric {metric!r}")
            report = json.loads(str(z["report"]))
            bias = np.ascontiguousarray(z["bias"], dtype=np.float32)
            parsed = None if report is None else Report.from_dict(report)
            ntotal = int(z["ntotal"]) if "ntotal" in z else -1
            stopping = json.loads(str(z["stopping"])) if "stopping" in z else None
            return cls(
                bias,
                int(z["nprobe"]),
                metric,
                str(z["fingerprint"]),
                parsed,
                ntotal=None if ntotal < 0 else ntotal,
                stopping=None if stopping is None else Patience(**stopping),
            )
