"""Flag deep overlap under a matched normal load without a robot."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from benchmarks.common.physics_scores import ALERT_MM, LOAD_TITLE, load_scores
from benchmarks.loaded_box import run as press

if TYPE_CHECKING:
    from benchmarks.report import Context, Section


def violation(row: dict[str, Any]) -> str:
    """Report failures even when the box subsequently rebounds or escapes."""
    at = row["first_outside_footprint_tick"]
    center = row["first_center_below_surface_tick"]
    deep = row["first_over_10mm_tick"]
    reasons: list[str] = []
    if deep is not None:
        reasons.append(f"over {ALERT_MM:g} mm on tick {deep}")
    if center is not None:
        reasons.append(f"center below surface on tick {center}")
    if at is not None:
        reasons.append(f"left test area on tick {at}")
    return ", ".join(reasons)


def run(context: Context) -> Section:
    from benchmarks.report import Check, Section

    del context
    section = Section(LOAD_TITLE)
    lines = [
        "Standalone Newton, CPU, 240 Hz, 64 g cube, 40 mm side, every-tick collision detection.",
        "The downward force ramps from zero to 50 N over 0.125 s, holds to 0.5 s,",
        "then turns off for 0.25 s. The 10 mm alert is one quarter of the edge length.",
        "The guided corner changes the DOFs and the solver's inverse weight.",
        "The free edge and corner start balanced and can tip. Check the footprint",
        "and center crossings before interpreting a plane gap as table penetration.",
        "",
        "| Integrator | Initial support | Load (N) | First gap below -10 mm | "
        "First center below | First outside area |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for integrator in ("implicitfast", "discrete"):
        for pose, guided in (
            ("face", False),
            ("edge", False),
            ("corner", False),
            ("corner", True),
        ):
            label = pose + (" guided" if guided else " free")
            result = press(
                240, integrator, support_pose=pose, guided=guided, loads=(0.0, 50.0)
            )
            section.measurements[integrator + " " + label] = result
            for index, row in enumerate(result["summary"]):
                load = row["load_n"]
                name = f"{integrator} {label} {load:g} N"
                reason = violation(row)
                section.checks.append(
                    Check(
                        name,
                        "exceeds" if reason else "pass",
                        reason or "inside test area, no deep overlap",
                        metrics=load_scores(result, index),
                    )
                )
                lines.append(
                    f"| {integrator} | {label} | {load:g} | "
                    f"{row['first_over_10mm_tick'] or '—'} | "
                    f"{row['first_center_below_surface_tick'] or '—'} | "
                    f"{row['first_outside_footprint_tick'] or '—'} |"
                )
    section.markdown = "\n".join(lines)
    return section
