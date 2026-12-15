"""Contact detection per physics step (Goal 5 design 5): MS4 detects contacts once per
control step by default (``NewtonSimConfig.collide_every_substep`` False), so within
the 4 physics steps of a control step at 240/60 Hz the contacts are those found at its
start. This section runs the same scenes with detection before every physics step and
shows both next to PhysX CPU: the cube at rest (1 kg), the stack of 5, the slopes of 35
and 45 degrees (where MS4's cube tumbles), and the grasp (0.2 and 1 kg, finger sets A
and B); all on the MS4 CPU, 1 world. Then the time of a control step on the GPU (CUDA
graph, as the speed section measures it) for T1 to T3 at 1024 worlds and T2, T3 at
4096. Only recorded, with no pass line: these are the data for deciding whether to
detect contacts at every physics step. Full suite only."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np

from benchmarks.layers import basic as basic_layer
from benchmarks.layers import grasp as grasp_layer
from benchmarks.layers import throughput
from benchmarks.scenes import basic, grasp
from mani_skill.sim.newton.sim import NewtonSimConfig

if TYPE_CHECKING:
    from benchmarks.report import Check, Context, Section

BASIC_CASES = (
    basic.rest_case(1.0),
    basic.stack_case(5),
    basic.incline_case(35.0),
    basic.incline_case(45.0),
)
GRASP_MASSES = (0.2, 1.0)
GRASP_SETS = (grasp.SET_A, grasp.SET_B)
SPEED_RUNS = (("T1", 1024), ("T2", 1024), ("T3", 1024), ("T2", 4096), ("T3", 4096))
MODES = {"control": "per control step (now)", "physics": "per physics step"}


def every_substep(sim_freq: int, control_freq: int) -> NewtonSimConfig:
    return NewtonSimConfig(
        sim_freq=sim_freq, control_freq=control_freq, collide_every_substep=True
    )


def _value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float) and abs(value) < 1e-3 and value != 0.0:
        return f"{value:.3g}"
    return f"{value:.4g}"


def _basic(context: Context, case: basic.BasicCase) -> tuple[list[str], Check]:
    from benchmarks.report import Check

    spec = case.spec
    runs = {
        "PhysX CPU": basic_layer.run_ms3(context, case, "physx_cpu"),
        MODES["control"]: basic.run_ms4(case, 1, "cpu"),
        MODES["physics"]: basic.run_ms4(
            case, 1, "cpu", every_substep(spec.sim_freq, spec.control_freq)
        ),
    }
    if case.kind == "incline":
        corrected = replace(
            every_substep(spec.sim_freq, spec.control_freq),
            correct_static_surface_slip=True,
        )
        runs["per physics step + fixed-surface slip correction"] = basic.run_ms4(
            case, 1, "cpu", corrected
        )
    values = {side: basic.metrics(case, t) for side, t in runs.items()}
    numbers = dict.fromkeys(n for side_values in values.values() for n in side_values)
    lines = [
        f"**{case.name}**",
        "",
        "| Number | " + " | ".join(values) + " |",
        "|---|" + "---|" * len(values),
    ]
    for number in numbers:
        cells = [_value(side_values.get(number)) for side_values in values.values()]
        lines.append(f"| {number} | " + " | ".join(cells) + " |")
    lines.append("")
    changed = [
        n
        for n in numbers
        if values[MODES["control"]].get(n) != values[MODES["physics"]].get(n)
    ]
    detail = f"{len(changed)} of {len(numbers)} numbers change" + (
        f": {', '.join(changed)}" if changed else ""
    )
    return lines, Check(
        name=f"Per physics step: {case.name}", status="recorded", detail=detail
    )


def _grasp(context: Context) -> tuple[list[str], list[Check]]:
    from benchmarks.report import Check

    plan_path, marks = grasp_layer.plan(context)
    actions = np.load(plan_path)["actions"]
    lines = [
        "**Grasp** (lengths in mm; release: distance from PhysX CPU's)",
        "",
        "| Mass | Run | Push | Finger gap | Penetration mean / max | Slip | Dropped "
        "| Release vs PhysX CPU | Highest z |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    checks: list[Check] = []
    for mass in GRASP_MASSES:
        reference = grasp.metrics(
            grasp.GraspRun.from_npz(
                np.load(grasp_layer.run_ms3(context, mass, "physx_cpu", plan_path))
            ),
            marks,
        )
        rows: list[tuple[str, dict[str, Any]]] = [("PhysX CPU", reference)]
        for fingers in GRASP_SETS:
            for mode, config in (
                ("control", None),
                ("physics", every_substep(240, 60)),
            ):
                run = grasp.run_ms4(actions, mass, fingers, 1, "cpu", config)
                rows.append(
                    (f"MS4 {fingers.name}, {MODES[mode]}", grasp.metrics(run, marks))
                )
        for label, v in rows:
            release = float(
                np.linalg.norm(
                    np.asarray(v["release"], np.float64)
                    - np.asarray(reference["release"], np.float64)
                )
            )
            lines.append(
                f"| {mass:g} kg | {label} | {v['push_mm']:.3g} | "
                f"{1e3 * v['finger_gap']:.3g} | {1e3 * v['penetration_mean']:.3g} / "
                f"{1e3 * v['penetration_max']:.3g} | {1e3 * v['slip']:.3g} | "
                f"{'yes' if v['dropped'] else 'no'} | {1e3 * release:.3g} | "
                f"{1e3 * v['lifted_max_z']:.4g} |"
            )
        dropped = {label: v["dropped"] for label, v in rows[1:]}
        checks.append(
            Check(
                name=f"Per physics step: grasp {mass:g} kg",
                status="recorded",
                detail="dropped: "
                + "; ".join(f"{k}: {'yes' if d else 'no'}" for k, d in dropped.items()),
            )
        )
    lines.append("")
    return lines, checks


def _speed(context: Context) -> tuple[list[str], Check]:
    from benchmarks.report import Check

    lines = [
        "**Time of a control step**, MS4 GPU, CUDA graph, 240/60 Hz (median of the "
        "speed section's groups)",
        "",
        f"| Scene | N | ms/step, {MODES['control']} | ms/step, {MODES['physics']} "
        "| Ratio | Contacts per world |",
        "|---|---|---|---|---|---|",
    ]
    ratios: list[str] = []
    for scene, n in SPEED_RUNS:
        once = throughput.run_ms4(context, scene, n, breakdown=False)
        every = throughput.run_ms4(
            context, scene, n, breakdown=False, collide_every_substep=True
        )
        a, b = once["graph"]["ms_per_step"], every["graph"]["ms_per_step"]
        ratios.append(f"{scene} N={n} {b / a:.2f}x")
        lines.append(
            f"| {scene} | {n} | {a:.2f} | {b:.2f} | {b / a:.2f} | "
            f"{once['contacts_per_world']:.1f} / {every['contacts_per_world']:.1f} |"
        )
    lines.append("")
    return lines, Check(
        name="Per physics step: time of a control step",
        status="recorded",
        detail=", ".join(ratios),
    )


def run(context: Context) -> Section:
    from benchmarks.report import Section

    # These workers reuse the basic, grasp and speed file names. Keep both
    # measurements when the complete suite runs those sections as well.
    context = replace(context, work_dir=context.work_dir / "contact_frequency")
    context.work_dir.mkdir(mode=0o700)
    lines = [__doc__ or "", ""]
    checks: list[Check] = []
    for case in BASIC_CASES:
        more, check = _basic(context, case)
        lines += more
        checks.append(check)
    more, grasp_checks = _grasp(context)
    lines += more
    checks += grasp_checks
    more, check = _speed(context)
    lines += more
    checks.append(check)
    return Section(
        title="Layer 2: contact detection per physics step",
        checks=checks,
        markdown="\n".join(lines),
    )
