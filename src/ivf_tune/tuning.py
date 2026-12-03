"""A fitted tuning (biases + probe count) and its report, saved as a plain .npz."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from enum import Enum
from os import PathLike
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np

from ._fit import Arm
from ._types import F32, METRICS, Metric
from .partition import Partition

FORMAT = 2


class Routing(str, Enum):
    """What a tuning routes by."""

    BIASES = "biases"
    """Centroid score plus the learned per-list bias."""
    CENTROIDS = "centroids"
    """Plain centroid score (all-zero bias): the biases did not pass the checks."""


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
    """Per-list biases and a probe count for one index, identified by its centroid fingerprint."""

    bias: F32
    nprobe: int
    metric: Metric
    fingerprint: str
    report: Report | None = None

    @classmethod
    def centroids(cls, partition: Partition, nprobe: int) -> Tuning:
        """The plain nearest-centroid routing at `nprobe`, as a tuning."""
        return cls(partition.zero_bias(), int(nprobe), partition.metric, partition.fingerprint)

    @property
    def uses_bias(self) -> bool:
        return bool(np.any(self.bias != 0))

    def check(self, partition: Partition) -> None:
        """ValueError unless this tuning was fitted on an index with `partition`'s centroids."""
        if self.fingerprint != partition.fingerprint or self.metric != partition.metric:
            raise ValueError("this tuning was fitted on a different index (centroids or metric differ)")
        partition.check_bias(self.bias)

    def save(self, path: str | PathLike[str]) -> Path:
        """Write the tuning as .npz (suffix added if missing) and return the path written."""
        p = Path(path)
        if p.suffix != ".npz":
            p = p.with_name(p.name + ".npz")
        report = "null" if self.report is None else json.dumps(self.report.to_dict())
        np.savez(
            p,
            format=FORMAT,
            bias=self.bias,
            nprobe=self.nprobe,
            metric=self.metric,
            fingerprint=self.fingerprint,
            report=report,
        )
        return p

    @classmethod
    def load(cls, path: str | PathLike[str]) -> Tuning:
        with np.load(path, allow_pickle=False) as z:
            if "format" not in z or int(z["format"]) != FORMAT:
                raise ValueError(f"{path}: not an ivf_tune tuning of format {FORMAT}")
            metric = str(z["metric"])
            if metric not in METRICS:
                raise ValueError(f"{path}: unknown metric {metric!r}")
            report = json.loads(str(z["report"]))
            bias = np.ascontiguousarray(z["bias"], dtype=np.float32)
            parsed = None if report is None else Report.from_dict(report)
            return cls(bias, int(z["nprobe"]), metric, str(z["fingerprint"]), parsed)
