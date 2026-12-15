"""Analytic impact and independent Newton replay across collision schedules."""

from __future__ import annotations

from typing import TYPE_CHECKING

from benchmarks.common.physics_scores import IMPACT_TITLE, impact_scores
from benchmarks.scenes.impact import Impact, Integrator, impact

if TYPE_CHECKING:
    from benchmarks.report import Context, Section

INTEGRATORS: tuple[Integrator, ...] = ("implicitfast", "discrete")


def consistent(result: Impact) -> bool:
    """Check scheduling and readback, separately from physical compliance.

    The float32 free-fall tolerance matches test_control_step. Direct and
    framework solves allow 10 micrometres per second velocity discrepancy.
    The final impulse check permits 1e-6 N s, below 0.05% of one 240 Hz
    gravitational impulse on the 64 g cube.
    """
    return all(
        not m.failed for m in impact_scores(result.to_dict()) if m.case != "interval"
    )


def run(context: Context) -> "Section":
    from benchmarks.report import Check, Section

    section = Section(IMPACT_TITLE)
    rows = [
        "CPU, 64 g cube, 6 mm clearance, downward speed 1.2 m/s, one 60 Hz control interval.",
        "The first load is the first tick with vertical support impulse above 1e-6 N s.",
        "The checks compare free fall, direct Newton replay and final force readback.",
        "Signed gaps are recorded separately. A negative gap indicates penetration.",
        "",
        "| Hz | Integrator | Refresh | First load tick | End gap (mm) | End vertical force (N) |",
        "| ---: | --- | --- | ---: | ---: | ---: |",
    ]
    for hz in (240, 480, 960) if context.suite == "full" else (240,):
        for integrator in INTEGRATORS:
            for refresh in (False, True):
                result = impact(integrator, refresh, sim_freq=hz)
                schedule = result.runtime["collision_refresh"]
                label = f"{hz} Hz {integrator} {schedule}"
                first = next(
                    (t.index for t in result.direct if t.support_impulse_ns > 1e-6),
                    None,
                )
                data = result.to_dict()
                metrics = impact_scores(data)
                section.checks.append(
                    Check(
                        label,
                        "exceeds" if any(m.failed for m in metrics) else "pass",
                        "free fall, support and independent solver readback",
                        metrics=metrics,
                    )
                )
                section.measurements[label] = data
                rows.append(
                    f"| {hz} | {integrator} | {schedule} | {first} | "
                    f"{1000 * result.gap_m:.4f} | {result.force_z_n:.4f} |"
                )
    section.markdown = "\n".join(rows)
    return section
