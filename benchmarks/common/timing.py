"""Time repeated steps on a GPU: warm up, then median of several synchronized groups."""

from __future__ import annotations

import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class Timing:
    """Milliseconds per step of each group and their median."""

    groups_ms: list[float]

    @property
    def median_ms(self) -> float:
        """Median of the per-group milliseconds per step."""
        return statistics.median(self.groups_ms)


def time_steps(
    step: Callable[[], None],
    sync: Callable[[], None],
    *,
    warmup: int = 50,
    groups: int = 5,
    steps: int = 200,
) -> Timing:
    """Time ``step``.

    Args:
        step: Runs one step; may return before the GPU finishes.
        sync: Waits until the GPU has finished all queued work.
        warmup: Untimed steps first (they include graph capture and kernel loading).
        groups: Number of timed groups.
        steps: Steps per group.

    Returns:
        Milliseconds per step of every group.
    """
    for _ in range(warmup):
        step()
    sync()
    out: list[float] = []
    for _ in range(groups):
        sync()
        start = time.perf_counter()
        for _ in range(steps):
            step()
        sync()
        out.append((time.perf_counter() - start) * 1000.0 / steps)
    return Timing(out)
