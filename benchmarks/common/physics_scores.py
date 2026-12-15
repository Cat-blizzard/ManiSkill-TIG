"""Scores reproducible from the R2 report alone, without importing a simulator."""

from __future__ import annotations

import math
import re
from typing import Any

from benchmarks.report import Metric, finite_number
from benchmarks.tolerances import TASK_SUCCESS_RATE

TASK_TITLE = "Layer 3: task replays"
LOAD_TITLE = "Loaded cube on a kinematic table"
IMPACT_TITLE = "First impact on a kinematic table"

TASKS = ("PickCube-v1", "PushCube-v1", "PullCube-v1", "StackCube-v1")
FREQUENCIES = ((100, 20), (240, 60))
SEEDS = tuple(range(50))

HALF = 0.02
TABLE_HALF = (1.209, 0.6045, 0.45982146)
ALERT_MM = 2 * HALF * 1000 / 4
GAP = 0.006
INITIAL_VZ = -1.2
GRAVITY = 9.81


def free_gap(ticks: int, dt: float) -> float:
    """Semi-implicit Euler under constant gravity and zero contact impulse."""
    return GAP + ticks * dt * INITIAL_VZ - GRAVITY * dt**2 * ticks * (ticks + 1) / 2


def _number(value: Any) -> float:
    if not finite_number(value):
        raise ValueError("expected a finite physical measurement")
    return float(value)


def impact_scores(data: dict[str, Any]) -> list[Metric]:
    dt = _number(data["runtime"]["physics_dt_seconds"])
    ticks = data["direct"]
    if (
        dt <= 0
        or len(ticks) not in (4, 8, 16)
        or not math.isclose(dt * len(ticks), 1 / 60, rel_tol=1e-6)
    ):
        raise ValueError("expected one complete 60 Hz impact interval")
    first, last = ticks[0], ticks[-1]
    impulses = [_number(t["support_impulse_ns"]) for t in ticks]
    return [
        Metric(
            "first",
            "free fall gap error",
            "m",
            abs(_number(first["gap_m"]) - free_gap(1, dt)),
            1e-5,
            "max",
        ),
        Metric("first", "unexpected impulse", "N s", abs(impulses[0]), 1e-6, "max"),
        Metric(
            "last",
            "gap error",
            "m",
            abs(_number(last["gap_m"]) - _number(data["gap_m"])),
            1e-5,
            "max",
        ),
        Metric(
            "last",
            "speed error",
            "m/s",
            abs(_number(last["vz_m_s"]) - _number(data["vz_m_s"])),
            1e-5,
            "max",
        ),
        Metric(
            "last",
            "impulse error",
            "N s",
            abs(_number(data["force_z_n"]) * dt - impulses[-1]),
            1e-6,
            "max",
        ),
        Metric("interval", "no support", "flag", int(max(impulses) <= 1e-6), 0, "max"),
    ]


def load_scores(data: dict[str, Any], index: int) -> list[Metric]:
    """Recover only depths over the table. Score earlier events as more severe."""
    row = data["summary"][index]
    ticks = data["ticks"]
    columns = data["columns"]
    if (
        data["hz"] != 240
        or len(ticks) != 180
        or len(data["summary"]) != 2
        or _number(row["load_n"]) != (0, 50)[index]
        or columns[1] != "gap_mm"
        or columns[7:10] != ["center_z_mm", "center_x_mm", "center_y_mm"]
    ):
        raise ValueError("expected the complete 240 Hz loaded cube trace")
    events: dict[str, int | None] = dict.fromkeys(
        ("over_10mm", "center_below_surface", "outside_footprint")
    )
    depth = center = 0.0
    for tick, worlds in enumerate(ticks, 1):
        if len(worlds) != 2:
            raise ValueError("expected two load cases")
        sample = worlds[index]
        x, y = _number(sample[8]), _number(sample[9])
        if any(
            abs(p) * 0.001 + math.sqrt(3) * HALF >= bound
            for p, bound in zip((x, y), TABLE_HALF[:2], strict=True)
        ):
            events["outside_footprint"] = events["outside_footprint"] or tick
            continue
        depth = max(depth, -_number(sample[1]))
        center = max(center, -_number(sample[7]))
        if depth > ALERT_MM:
            events["over_10mm"] = events["over_10mm"] or tick
        if center > 0:
            events["center_below_surface"] = events["center_below_surface"] or tick

    scores = [
        Metric("over table", "max penetration", "mm", depth, ALERT_MM, "max"),
        Metric("over table", "max center depth", "mm", center, 0, "max"),
    ]
    for event, first in events.items():
        actual = row[f"first_{event}_tick"]
        if type(actual) is not type(first) or actual != first:
            raise ValueError(f"inconsistent first {event} tick")
        # Zero if no event. A first violation on the last tick still counts.
        remaining = 0 if first is None else len(ticks) + 1 - first
        scores.append(
            Metric(
                event,
                "ticks from first event through end",
                "ticks",
                remaining,
                0,
                "max",
            )
        )
    return scores


def success_score(successes: int, reference: int, count: int) -> Metric:
    gap = abs(successes / count - reference / count)
    return Metric(
        "plain",
        "absolute success rate gap",
        "fraction",
        gap,
        TASK_SUCCESS_RATE.value,
        "max",
    )


def task_scores(runs: dict[str, Any]) -> dict[str, list[Metric]]:
    """Restore the original G6 comparisons from paired booleans, never printed text."""
    scores: dict[str, list[Metric]] = {}
    for task in TASKS:
        for sim, ctrl in FREQUENCIES:
            slug = f"{task.split('-')[0].lower()}_{sim}hz"
            reference = runs[f"{slug}/PhysX CPU"]["reference_sha256"]
            counts: dict[str, int] = {}
            for side in ("PhysX CPU", "PhysX GPU", "MS4 CPU", "MS4 GPU"):
                run = runs[f"{slug}/{side}"]
                digest = run["reference_sha256"]
                if digest is not None and (
                    not re.fullmatch("[0-9a-f]{64}", digest)
                    or (reference is not None and digest != reference)
                ):
                    raise ValueError(f"inconsistent replay input: {slug} / {side}")
                ids: list[Any] = run["seed_order"]
                success: list[Any] = run["outcomes"]["plain__success"]
                if (
                    ids != list(SEEDS)
                    or any(type(i) is not int for i in ids)
                    or type(success) is not list
                    or len(success) != len(SEEDS)
                    or any(type(b) is not bool for b in success)
                ):
                    raise ValueError(f"invalid paired outcomes: {slug} / {side}")
                counts[side] = sum(success)
                if side != "PhysX CPU":
                    name = f"Success rate: {task} {sim}/{ctrl} Hz, {side}"
                    scores[name] = [
                        success_score(counts[side], counts["PhysX CPU"], len(SEEDS))
                    ]
    return scores
