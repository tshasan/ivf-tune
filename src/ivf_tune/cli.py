"""Command line: fit a tuning for a saved Faiss IVF index, or show one.

ivf-tune fit index.faiss queries.npy -o tuning.npz [--truth truth.npy] [--base base.npy [--base-ids ids.npy]]
             [--shift shift.npy [--shift-truth truth.npy]] [--k 10] [--target 0.95] [--seed 0] [--quiet]
ivf-tune show tuning.npz
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .api import fit
from .tuning import Tuning


def _load(path: Path | None) -> Any:
    return None if path is None else np.load(path, mmap_mode="r")


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="ivf-tune", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit", help="learn per-list biases and a probe count")
    f.add_argument("index", type=Path, help="Faiss IndexIVF file")
    f.add_argument("queries", type=Path, help=".npy float32 (n, d): a sample of real queries")
    f.add_argument("-o", "--output", type=Path, required=True)
    f.add_argument("--truth", type=Path, help=".npy int64 (n, k): exact top-k ids (else computed)")
    f.add_argument(
        "--base",
        type=Path,
        help=".npy base vectors, for exact truth on compressed indexes; "
        "row i must be stored id i unless --base-ids is given",
    )
    f.add_argument("--base-ids", type=Path, help=".npy int64: the stored id of each row of --base")
    f.add_argument("--shift", type=Path, help=".npy queries from a different distribution to guard against")
    f.add_argument(
        "--shift-truth",
        type=Path,
        help=".npy int64: exact top-k ids of --shift (needed for compressed indexes)",
    )
    f.add_argument("--k", type=int, default=10)
    f.add_argument("--target", type=float, default=0.95, help="recall@k target in (0, 1] (default 0.95)")
    f.add_argument("--max-fit", type=int, default=50_000)
    f.add_argument("--holdout", type=int, default=6000, help="select + check queries held out (default 6000)")
    f.add_argument("--seed", type=int, default=0, help="seed of the fit / select / check split")
    f.add_argument("--threads", type=int, help="Faiss OpenMP threads")
    f.add_argument("-q", "--quiet", action="store_true", help="print only the output path")
    s = sub.add_parser("show", help="print a tuning's report as JSON")
    s.add_argument("tuning", type=Path)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    a = _parser().parse_args(argv)
    try:
        if a.cmd == "show":
            t = Tuning.load(a.tuning)
            report = None if t.report is None else t.report.to_dict()
            print(json.dumps({"nprobe": t.nprobe, "uses_bias": t.uses_bias, "report": report}, indent=2))
            return 0
        import faiss

        if a.threads:
            faiss.omp_set_num_threads(a.threads)
        index = faiss.read_index(str(a.index))
        tuning = fit(
            index,
            np.load(a.queries),
            _load(a.truth),
            base=_load(a.base),
            base_ids=_load(a.base_ids),
            k=a.k,
            target=a.target,
            shift_queries=_load(a.shift),
            shift_truth=_load(a.shift_truth),
            max_fit=a.max_fit,
            holdout=a.holdout,
            seed=a.seed,
            verbose=not a.quiet,
        )
    except (TypeError, ValueError, OSError, RuntimeError, ImportError) as error:
        print(f"ivf-tune: {error}", file=sys.stderr)
        return 1
    print(f"wrote {tuning.save(a.output)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
