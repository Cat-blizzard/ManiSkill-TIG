"""Layer 2, first scenes (Goal 5 design 2.1-2.4): a cube in free fall, a cube at rest
on the ground, a cube on a slope, stacks of 3 and 5 cubes; 240/60 Hz, explicit
materials (friction 0.5 on every shape unless stated), masses from densities, PhysX's
default body damping set to 0. MS4 runs on the CPU (1 world) and the GPU (1 world, and
1024 worlds from the same start: world 0 compared, the largest distance of any world
from world 0 recorded); ManiSkill 3 ran PhysX CPU and GPU, 1 world each. Quick runs
the free fall on both MS4 devices and four other cases on the MS4 CPU only.

Free fall is compared, on every side, with the semi-implicit Euler solution at control
steps 1, 10 and 60. The other numbers are checked against the tolerances of
``benchmarks/tolerances.py`` (a fifth of StackCube's thresholds) on the MS4 columns;
the PhysX columns are shown against the same tolerances for reference. Incline tilt
is the angle between the cube and slope normals while the cube is fully over the slope.
An exit past a side, the uphill edge, or the underside before a downhill departure
fails the incline check. The incline with different frictions checks how the engine
combines them and is recorded."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from benchmarks.common.ms3 import ms3_result
from benchmarks.scenes import basic
from benchmarks.tolerances import BASIC

if TYPE_CHECKING:
    from benchmarks.report import Check, Context, Section

GPU_WORLDS = 1024
COLUMNS = {
    "ms4_cpu": "MS4 CPU",
    "ms4_gpu_1": "MS4 GPU 1",
    "ms4_gpu_1024": f"MS4 GPU {GPU_WORLDS} (world 0)",
    "physx_cpu": "PhysX CPU",
    "physx_gpu": "PhysX GPU",
}
CHECKED: dict[str, tuple[str, ...]] = {
    "fall": ("fall_position", "fall_velocity", "fall_rotation"),
    "rest": (
        "rest_drift",
        "rest_penetration",
        "rest_penetration_max",
        "rest_linear_speed",
        "rest_angular_speed",
        "against_physx_cpu",
    ),
    "incline": (
        "incline_hold",
        "incline_acceleration",
        "incline_tilt_deg",
        "incline_bad_exit",
    ),
    "stack": ("stack_toppled", "stack_drift", "stack_sink", "against_physx_cpu"),
}
"""Numbers with a tolerance, per kind; the others are recorded."""
TOLERANCE_OF = {"rest_penetration_max": "rest_penetration"}

TUMBLES = (
    "MS4 defect found in Goal 5: the cube does not slide flat but tips over and "
    "tumbles down the slope at friction 0.5. In some cases the fitted acceleration "
    "also exceeds the Coulomb prediction. Detecting contacts at every "
    "physics step, a pyramidal friction cone and other settings were tried in "
    "ms4-work/scripts/m2b_incline_*.py; none removes it at every angle"
)
SOFT_STACK = (
    "MS4's contacts are soft (MuJoCo with Newton's default contact gains): every "
    "contact of the stack is pressed in, 2.05 mm together for five cubes, while "
    "PhysX keeps the stack at its height; the stack's own sink is within tolerance"
)
FLOAT32_SPIN = (
    "float32: the falling cube's spin speeds up from 3 to 3.00023 rad/s in 1 s in MS4 "
    "(3.00024 in PhysX CPU), so it turns 1.2e-4 rad further than the exact spin; "
    "float64 MuJoCo C on MS4's own model keeps 3 rad/s exactly "
    "(ms4-work/scripts/m2b_fall_rotation.py, m2b_fall_spin64.py)"
)
KNOWN: dict[tuple[str, str], str] = {
    ("fall", "fall_rotation"): FLOAT32_SPIN,
    ("incline 28 deg", "incline_tilt_deg"): TUMBLES,
    ("incline 35 deg", "incline_tilt_deg"): TUMBLES,
    ("incline 45 deg", "incline_tilt_deg"): TUMBLES,
    ("incline 35 deg", "incline_acceleration"): TUMBLES,
    ("incline 45 deg", "incline_acceleration"): TUMBLES,
    ("stack of 5", "against_physx_cpu"): SOFT_STACK,
}
"""(case, number) over its tolerance on an MS4 column, and why."""


def slug(case: basic.BasicCase) -> str:
    return case.spec.name.removeprefix("basic_").replace(".", "p")


def run_ms3(context: Context, case: basic.BasicCase, backend: str) -> basic.Trajectory:
    """ManiSkill 3's run of a case, 1 world; stored or live."""
    side = "gpu" if backend == "physx_cuda" else "cpu"
    spec = case.spec.to_json()
    spec["run"] = {"backend": backend, "num_envs": 1, "zero_actor_damping": True}
    spec["task"] = basic.ms3_task(case)
    path = ms3_result(
        context,
        "trajectory",
        spec,
        f"basic/{slug(case)}_{side}.npz",
        f"ManiSkill 3 PhysX {side.upper()} layer 2 scene '{case.name}': world 0 cube "
        "poses and velocities per control step",
    )
    return basic.Trajectory.from_npz(np.load(path))


def limit(case: basic.BasicCase, number: str) -> float:
    if number in ("stack_toppled", "incline_bad_exit"):
        return 0.0
    value = BASIC[TOLERANCE_OF.get(number, number)].value
    if number == "stack_sink":
        return value * len(case.cubes)
    return value


@dataclass
class CaseResult:
    case: basic.BasicCase
    values: dict[str, dict[str, float]]
    """Column, then number."""
    spread: float | None


def run_case(
    context: Context, case: basic.BasicCase, columns: tuple[str, ...]
) -> CaseResult:
    runs: dict[str, basic.Trajectory] = {}
    for column in columns:
        if column == "ms4_cpu":
            runs[column] = basic.run_ms4(case, 1, "cpu")
        elif column == "ms4_gpu_1":
            runs[column] = basic.run_ms4(case, 1, "cuda")
        elif column == "ms4_gpu_1024":
            runs[column] = basic.run_ms4(case, GPU_WORLDS, "cuda")
    runs["physx_cpu"] = run_ms3(context, case, "physx_cpu")
    runs["physx_gpu"] = run_ms3(context, case, "physx_cuda")
    values = {column: basic.metrics(case, t) for column, t in runs.items()}
    if case.kind in ("rest", "stack"):
        reference = runs["physx_cpu"].p[-1, -1].astype(np.float64)
        for column, t in runs.items():
            if column != "physx_cpu":
                values[column]["against_physx_cpu"] = basic.distance(
                    t.p[-1, -1], reference
                )
    many = runs.get("ms4_gpu_1024")
    return CaseResult(
        case=case,
        values=values,
        spread=None if many is None else float(many.spread.max()),
    )


def _check(result: CaseResult) -> Check:
    from benchmarks.report import Check, Metric

    case = result.case
    if case.kind == "incline" and case.expected == "record":
        return Check(name=case.name, status="recorded", detail="friction combination")
    columns = [c for c in result.values if c.startswith("ms4") or case.kind == "fall"]
    numbers = [
        n for n in CHECKED[case.kind] if any(n in result.values[c] for c in columns)
    ]
    scores: list[Metric] = []
    for column in columns:
        for number in numbers:
            if number not in result.values[column]:
                continue
            tolerance = BASIC.get(TOLERANCE_OF.get(number, number))
            unit = tolerance.unit if tolerance else "flag"
            if number == "stack_sink":
                unit = "m"  # The threshold already includes every layer.
            scores.append(
                Metric(
                    column,
                    number,
                    unit,
                    float(result.values[column][number]),
                    limit(case, number),
                    "max",
                )
            )
    over = [m.key for m in scores if m.failed]
    if not over:
        return Check(
            name=case.name,
            status="pass",
            detail=f"{len(numbers)} numbers, {', '.join(COLUMNS[c] for c in columns)}",
            metrics=scores,
        )
    reasons = {KNOWN.get((case.name, number), "") for _, number in over}
    detail = "; ".join(f"{number} on {COLUMNS[column]}" for column, number in over)
    explained = "" if "" in reasons else "Layer 2 basic scenes, known differences"
    return Check(
        name=case.name,
        status="exceeds",
        detail=detail,
        explained_by=explained,
        metrics=scores,
    )


def _cell(value: float | None, tolerance: float | None) -> str:
    if value is None:
        return ""
    text = f"{value:.3g}"
    if tolerance is None:
        return text
    return text + (" ok" if value <= tolerance else " **over**")


def _table(result: CaseResult) -> list[str]:
    case = result.case
    columns = list(result.values)
    names: list[str] = []
    for column in columns:
        for number in result.values[column]:
            if number not in names:
                names.append(number)
    checked = CHECKED[case.kind]
    lines = [
        f"### {case.name}",
        "",
        "| Number | Tolerance | " + " | ".join(COLUMNS[c] for c in columns) + " |",
        "|---|---|" + "---|" * len(columns),
    ]
    for number in names:
        tolerance = limit(case, number) if number in checked else None
        cells = [_cell(result.values[c].get(number), tolerance) for c in columns]
        shown = "" if tolerance is None else f"{tolerance:g}"
        lines.append(f"| {number} | {shown} | " + " | ".join(cells) + " |")
    if result.spread is not None:
        lines.append(
            f"\nLargest distance of any of the {GPU_WORLDS} MS4 GPU worlds' cubes from "
            f"world 0's: {result.spread:.3g} m."
        )
    reasons = [
        (number, KNOWN[(case.name, number)])
        for number in names
        if (case.name, number) in KNOWN
    ]
    for number, reason in reasons:
        lines.append(f"\n- {number}: {reason}")
    return [*lines, ""]


def run(context: Context) -> Section:
    from benchmarks.report import Section

    full = context.suite == "full"
    cases = [c for c in basic.all_cases() if full or c.name in basic.QUICK_CASES]
    results: list[CaseResult] = []
    for case in cases:
        if full:
            columns: tuple[str, ...] = ("ms4_cpu", "ms4_gpu_1", "ms4_gpu_1024")
        elif case.kind == "fall":
            columns = ("ms4_cpu", "ms4_gpu_1")
        else:
            columns = ("ms4_cpu",)
        results.append(run_case(context, case, columns))
    mixed = [r for r in results if r.case.expected == "record"]
    lines = [__doc__ or "", ""]
    for result in results:
        lines += _table(result)
    for result in mixed:
        case = result.case
        average = basic.slide_acceleration(case, sum(case.friction) / 2)
        lines.append(
            f"Friction combination ({case.name}): with the larger coefficient "
            f"({max(case.friction):g}, MuJoCo) the cube holds; with the average "
            f"({sum(case.friction) / 2:g}, PhysX's default) it slides at "
            f"{average:.3f} m/s^2."
        )
    details: dict[str, Any] = {"tolerances": {k: v.value for k, v in BASIC.items()}}
    lines.append(f"\nTolerances: `{details['tolerances']}`")
    return Section(
        title="Layer 2: basic scenes",
        checks=[_check(r) for r in results],
        markdown="\n".join(lines),
    )
