"""Reproduce every number in benchmarks/results. Resumable: each step skips what it has saved.

benchmarks/download.sh
uv run --group bench python benchmarks/run.py
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TIMING_CPU = "5"  # a core whose SMT sibling stays idle; see /sys/devices/system/cpu/cpu5/topology
TIMED = ("t2i-1M", "deep-1M", "sift-128-euclidean")  # seed 0; SIFT measures the noise floor


def step(script: str, *args: str) -> None:
    print("$", script, *args, flush=True)
    subprocess.run([sys.executable, str(HERE / script), *args], check=True, cwd=HERE.parent)


def main() -> None:
    step("prepare.py")
    step("prepare.py", "--nlist", "4096", "t2i-1M", "deep-1M", "nytimes-256-angular")
    step("ablations.py", "run")
    step("timing.py", "--threads", "1", "--cpus", TIMING_CPU, "--seeds", "0", *TIMED)
    step("timing.py", "--threads", str(os.cpu_count()), "--seeds", "0", *TIMED)
    step("summarize.py")
    step("ablations.py", "summarize")
    step("plot.py")


if __name__ == "__main__":
    main()
