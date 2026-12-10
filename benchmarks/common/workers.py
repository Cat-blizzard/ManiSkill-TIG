"""Run MS4 jobs in processes of their own, CPU jobs side by side.

MS4 on the CPU uses one core per process, so the many replays of layer 3 run in
parallel processes. A job is a JSON configuration handed to ``python -m MODULE worker
CONFIG``; the module's worker writes the result where the configuration says.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from benchmarks.common.run_info import REPO

CPU_WORKERS = 8
"""CPU jobs at once: the server's other users keep the rest of the cores."""


@dataclass
class Job:
    module: str
    """Module with a ``worker`` entry point, such as ``benchmarks.layers.tasks``."""
    config: dict[str, Any]
    """Must hold ``out``, the path the worker writes."""
    gpu: bool = False
    """GPU jobs run one at a time."""


@dataclass(frozen=True)
class SolverWarnings:
    """Occurrences of MuJoCo Warp's iteration-limit messages in one worker's output."""

    linesearch: int
    solver: int


def count_solver_warnings(log: Path) -> SolverWarnings | None:
    """Scan a completed worker's stdout and stderr without loading the log into memory."""
    linesearch = solver = 0
    try:
        with log.open("rb") as stream:
            for line in stream:
                linesearch += line.count(b"linesearch iterations limit reached")
                solver += line.count(b"solver iterations limit reached")
    except FileNotFoundError:
        return None
    return SolverWarnings(linesearch, solver)


def _start(job: Job, work_dir: Path, index: int) -> subprocess.Popen[str]:
    config = work_dir / f"job_{index}.json"
    config.write_text(json.dumps(job.config))
    env = dict(os.environ)
    # One thread each: the processes run side by side.
    env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    # Output to a file: a full pipe would stop the process.
    with (work_dir / f"job_{index}.log").open("w") as log:
        return subprocess.Popen(
            [sys.executable, "-m", job.module, "worker", str(config)],
            cwd=REPO,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
        )


def run_jobs(
    jobs: list[Job], work_dir: Path, timeout: float = 7200
) -> list[SolverWarnings | None]:
    """Run up to CPU_WORKERS CPU jobs alongside one GPU job.

    Returns:
        Solver warning counts in input job order, or None for a missing log.

    Raises:
        RuntimeError: If a job fails or does not end in ``timeout`` seconds.
    """
    waiting = {"cpu": [i for i, j in enumerate(jobs) if not j.gpu]}
    waiting["gpu"] = [i for i, j in enumerate(jobs) if j.gpu]
    limits = {"cpu": CPU_WORKERS, "gpu": 1}
    running: dict[int, tuple[str, subprocess.Popen[str]]] = {}
    warnings: list[SolverWarnings | None] = [None] * len(jobs)
    began = time.monotonic()
    try:
        while waiting["cpu"] or waiting["gpu"] or running:
            for kind in ("cpu", "gpu"):
                busy = sum(1 for k, _ in running.values() if k == kind)
                while waiting[kind] and busy < limits[kind]:
                    index = waiting[kind].pop(0)
                    running[index] = (kind, _start(jobs[index], work_dir, index))
                    busy += 1
            for index, (_, process) in list(running.items()):
                if process.poll() is None:
                    continue
                del running[index]
                log = work_dir / f"job_{index}.log"
                if process.returncode != 0:
                    raise RuntimeError(
                        f"job {index} ({jobs[index].config}) failed:\n"
                        + log.read_text()[-3000:]
                    )
                warnings[index] = count_solver_warnings(log)
                log.unlink(missing_ok=True)
            if time.monotonic() - began > timeout:
                raise RuntimeError(f"jobs did not end in {timeout:g} s")
            time.sleep(0.5)
    finally:
        for _, process in running.values():
            process.kill()
    return warnings
