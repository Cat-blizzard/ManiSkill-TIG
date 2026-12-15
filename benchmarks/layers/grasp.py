"""Grasp (Goal 5 design 3, M1 report 5.5): the Panda closes on a 4 cm cube of 0.05,
0.2, 0.5 or 1 kg, lifts it 20 cm, shakes it twice 10 cm to each side, puts it down and
lets go, every side replaying the joint targets ManiSkill 3's motion planner made on
PhysX CPU with the 0.2 kg cube. Layout as PickCube, at 240/60 Hz; friction 0.3 on
the cube and the table, 2.0 on the finger pads; PhysX's default damping kept. MS4 runs
four finger settings, set on the built model only: A as now; B, finger armature 0.1;
C, B with the finger limits' solimp dmax 0.99; and A with pad friction 1.15 (the
average PhysX takes, where MuJoCo takes the larger 2.0). In full on the CPU and the
GPU (1 and 1024 worlds from the same start: world 0 compared); quick runs 0.2 kg, A
and B, on the MS4 CPU. ManiSkill 3 ran PhysX CPU and GPU, 1 world each.

Push: how far closing and holding moves the cube in xy. Finger gap: the largest
|q1 - q2| then. Penetration: 0.04 - (q1 + q2) while holding (mean, max). Slip: the
cube's largest move in the TCP frame while lifted and shaken. Dropped: the lifted cube
came back below 3 cm before lowering. Release: where the cube is after letting go.
Push, slip and release are compared with PhysX CPU (the difference, "vs CPU"); finger
gap and penetration are MS4's own."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from benchmarks.common.ms3 import ms3_result
from benchmarks.scenes import grasp, tasks
from benchmarks.tolerances import GRASP

if TYPE_CHECKING:
    from benchmarks.report import Context, Metric, Section

GPU_WORLDS = 1024
OWN = ("finger_gap", "penetration_max")
AGAINST = ("push", "slip", "release")
SOFT_FINGERS = (
    "M1 report 5.5, a decision left open: the Panda's 15 g fingers carry no armature, "
    "and MuJoCo's contacts are soft in proportion to the mass they push. The gripper "
    "drive (about 30 N) presses each finger about 20 mm into the cube, where it "
    "oscillates (ms4-work/scripts/m2b_grasp_contact.py); the cube slips, drops, or at "
    "0.05 kg is thrown off. With finger armature 0.1 (set B) every mass is held"
)
FINGER_IMPACT = (
    "The fingers close at 0.32 m/s and go about 7 mm into the cube each before settling "
    "1.2 mm deep (ms4-work/scripts/m2b_grasp_contact.py): with armature 0.1 the finger "
    "contacts are stiffer but still soft (M1 report 5.5)"
)
NUMBERS = (*OWN, *AGAINST, "dropped")
KNOWN: dict[tuple[str, str], str] = {
    **{(grasp.SET_A.name, n): SOFT_FINGERS for n in NUMBERS},
    **{(grasp.SET_F.name, n): SOFT_FINGERS for n in NUMBERS},
    (grasp.SET_B.name, "penetration_max"): FINGER_IMPACT,
    (grasp.SET_C.name, "penetration_max"): FINGER_IMPACT,
}
"""(finger set, number) over its tolerance, and why. Set A is MS4 as now; the friction
variant keeps set A's fingers. Sets B and C also move the cube up to 3.7 mm in the
hand while lifting and shaking it at every mass (slip); that is not explained."""


def plan(context: Context) -> tuple[Path, dict[str, int]]:
    """ManiSkill 3's planned grasp: actions, segment marks and its own frames."""
    spec = grasp.grasp_scene(grasp.PLAN_MASS).to_json()
    spec["run"] = {
        "backend": "physx_cpu",
        "num_envs": 1,
        "control_mode": "pd_joint_pos",
    }
    spec["task"] = grasp.plan_task()
    path = ms3_result(
        context,
        "grasp_plan",
        spec,
        "grasp/plan.npz",
        "ManiSkill 3 mplib plan of the grasp on PhysX CPU, 0.2 kg cube: actions, "
        "segment marks, and the planning run's cube, cube-in-TCP and finger frames",
        plan=True,
    )
    with np.load(path) as data:
        marks = data["marks"]
        if marks.shape != (len(grasp.SEGMENTS),) or marks.dtype.kind not in "iu":
            raise ValueError(
                f"{path}: grasp plan must give an integer mark per segment"
            )
        order = [int(mark) for mark in marks]
        if order[0] != 0 or any(a >= b for a, b in zip(order, order[1:])):
            raise ValueError(f"{path}: grasp plan marks must start at 0 and increase")
        segments: dict[str, int] = dict(zip(grasp.SEGMENTS, order, strict=True))
        if segments["close"] + grasp.CLOSE_STEPS > segments["lift"]:
            raise ValueError(f"{path}: grasp plan has no hold frames")
        grasp.check_actions(data["actions"], segments["end"])
        grasp.GraspRun.from_npz(data).validate(segments["end"] + 1)
    return path, segments


def stored_name(mass: float, side: str) -> str:
    """Path of a ManiSkill 3 replay inside the reference folder (``side``: cpu, gpu)."""
    return f"grasp/{f'{mass:g}'.replace('.', 'p')}kg_{side}.npz"


def run_ms3(context: Context, mass: float, backend: str, plan_path: Path) -> Path:
    """ManiSkill 3's replay of the plan with a cube of ``mass``; stored or live."""
    side = "gpu" if backend == "physx_cuda" else "cpu"
    spec = grasp.grasp_scene(mass).to_json()
    spec["run"] = {"backend": backend, "num_envs": 1, "control_mode": "pd_joint_pos"}
    spec["task"] = {"plan": str(plan_path)}
    return ms3_result(
        context,
        "grasp",
        spec,
        stored_name(mass, side),
        f"ManiSkill 3 PhysX {side.upper()} replay of the planned grasp, {mass:g} kg "
        "cube: world 0 cube, cube-in-TCP and finger frames",
    )


def flip_offsets() -> list[tuple[float, ...]]:
    """The flip rate's cube start offsets, one per run (as layer 3's first seed)."""
    return [tasks.perturbation(r, 1)[0] for r in range(tasks.REPEATS)]


def run_ms3_flips(context: Context, mass: float, backend: str, plan_path: Path) -> Any:
    """ManiSkill 3's replays of the plan for the flip rate (design 7): the cube's start
    perturbed in each run and, on the GPU, also run as planned again; the cube's
    height per frame (runs, frames)."""
    gpu = backend == "physx_cuda"
    side = "gpu" if gpu else "cpu"
    runs: list[dict[str, Any]] = [{"offset": list(o)} for o in flip_offsets()]
    if gpu:
        runs += [{"offset": [0.0, 0.0, 0.0]} for _ in range(tasks.REPEATS)]
    spec = grasp.grasp_scene(mass).to_json()
    spec["run"] = {"backend": backend, "num_envs": 1, "control_mode": "pd_joint_pos"}
    spec["task"] = {"plan": str(plan_path), "runs": runs}
    path = ms3_result(
        context,
        "grasp",
        spec,
        stored_name(mass, f"{side}_flips"),
        f"ManiSkill 3 PhysX {side.upper()} replays of the planned grasp, {mass:g} kg "
        f"cube, for the flip rate: the cube's height per frame, {len(runs)} runs",
    )
    return np.load(path)["z"]


def _dropped(heights: Any, marks: dict[str, int]) -> list[bool]:
    return [grasp.dropped(np.asarray(z, np.float64), marks) for z in heights]


def _times(outcomes: list[bool]) -> str:
    return f"{sum(outcomes)}/{len(outcomes)}"


def flips(
    context: Context,
    plan_path: Path,
    marks: dict[str, int],
    same_start: dict[float, list[bool]],
) -> tuple[list[str], str]:
    """Design 7 for the grasp: per mass and side, how often the cube drops over
    REPEATS runs with the start perturbed and, on a GPU, as planned (MS4 set A).
    Returns the table and the masses whose outcome flips, per side."""
    actions = np.load(plan_path)["actions"]
    offsets = np.asarray(flip_offsets())
    n = tasks.REPEATS
    lines = [
        "",
        f"**Flip rate** (design 7): how often the cube drops in {n} runs; perturbed: "
        f"the cube's start moved by {tasks.PERTURBATION:g} m; repeated: GPU runs as "
        f"planned; same start: MS4's {GPU_WORLDS} GPU worlds above. MS4 with "
        f"finger set {grasp.SET_A.name}",
        "",
        "| Mass | Side | Perturbed: dropped | Repeated: dropped | Same start: dropped |",
        "|---|---|---|---|---|",
    ]
    flipping: dict[str, list[str]] = {}

    def row(mass: float, side: str, *outcomes: list[bool] | None) -> None:
        cells = ["-" if o is None else _times(o) for o in outcomes]
        lines.append(f"| {mass:g} kg | {side} | " + " | ".join(cells) + " |")
        if any(o and 0 < sum(o) < len(o) for o in outcomes):
            flipping.setdefault(side, []).append(f"{mass:g} kg")

    for mass in grasp.MASSES:
        cpu = _dropped(run_ms3_flips(context, mass, "physx_cpu", plan_path), marks)
        gpu = _dropped(run_ms3_flips(context, mass, "physx_cuda", plan_path), marks)
        row(mass, "PhysX CPU", cpu, None, None)
        row(mass, "PhysX GPU", gpu[:n], gpu[n:], None)
        moved = {
            device: grasp.run_ms4(
                actions, mass, grasp.SET_A, n, device, offsets=offsets
            )
            for device in ("cpu", "cuda")
        }
        repeated = [
            grasp.run_ms4(actions, mass, grasp.SET_A, 1, "cuda").heights
            for _ in range(n)
        ]
        row(mass, "MS4 CPU", _dropped(moved["cpu"].heights, marks), None, None)
        row(
            mass,
            "MS4 GPU",
            _dropped(moved["cuda"].heights, marks),
            [_dropped(h, marks)[0] for h in repeated],
            same_start.get(mass),
        )
    summary = "; ".join(f"{k}: {', '.join(v)}" for k, v in flipping.items())
    return lines, summary or "no mass flips on any side"


def _scores(
    case: str, values: dict[str, Any], reference: dict[str, Any]
) -> list[Metric]:
    from benchmarks.report import Metric

    scores = [
        Metric(
            case,
            n,
            GRASP[n].unit,
            float(values[n]) if n in OWN else _against(values, reference, n),
            GRASP[n].value,
            "max",
        )
        for n in (*OWN, *AGAINST)
    ]
    scores.append(
        Metric(
            case,
            "dropped",
            "mismatch",
            int(values["dropped"] != reference["dropped"]),
            0,
            "max",
        )
    )
    return scores


def _against(values: dict[str, Any], reference: dict[str, Any], number: str) -> float:
    if number == "slip":
        return abs(values["slip"] - reference["slip"])
    difference = np.asarray(values[number], np.float64) - np.asarray(
        reference[number], np.float64
    )
    return float(np.linalg.norm(difference))


def _mm(value: float) -> str:
    return f"{1e3 * value:.3g}"


def run(context: Context) -> Section:
    from benchmarks.report import Check, Metric, Section

    full = context.suite == "full"
    masses = grasp.MASSES if full else (grasp.QUICK_MASS,)
    sets = grasp.FINGER_SETS if full else grasp.QUICK_SETS
    ms4_runs: list[tuple[str, int, str]] = [("CPU", 1, "cpu")]
    if full:
        ms4_runs += [("GPU 1", 1, "cuda"), (f"GPU {GPU_WORLDS}", GPU_WORLDS, "cuda")]
    plan_path, marks = plan(context)
    plan_data = np.load(plan_path)
    actions = plan_data["actions"]
    planned = grasp.GraspRun.from_npz(plan_data)
    rows: list[tuple[float, str, dict[str, Any], list[str]]] = []
    over: dict[str, list[str]] = {s.name: [] for s in sets}
    scores: dict[str, list[Metric]] = {s.name: [] for s in sets}
    spreads: list[float] = []
    same_start: dict[float, list[bool]] = {}
    replay_gap = 0.0
    for mass in masses:
        physx_runs = {
            backend: grasp.GraspRun.from_npz(
                np.load(run_ms3(context, mass, backend, plan_path))
            )
            for backend in ("physx_cpu", "physx_cuda")
        }
        physx = {b: grasp.metrics(r, marks) for b, r in physx_runs.items()}
        if mass == grasp.PLAN_MASS:
            replay = physx_runs["physx_cpu"]
            replay_gap = float(np.abs(replay.cube - planned.cube).max())
        reference = physx["physx_cpu"]
        rows.append((mass, "PhysX CPU", reference, []))
        rows.append(
            (
                mass,
                "PhysX GPU",
                physx["physx_cuda"],
                [
                    m.metric
                    for m in _scores("PhysX GPU", physx["physx_cuda"], reference)
                    if m.failed
                ],
            )
        )
        for fingers in sets:
            for label, worlds, device in ms4_runs:
                result = grasp.run_ms4(actions, mass, fingers, worlds, device)
                values = grasp.metrics(result, marks)
                measured = _scores(f"{mass:g} kg / {label}", values, reference)
                scores[fingers.name].extend(measured)
                failed = [m.metric for m in measured if m.failed]
                rows.append((mass, f"MS4 {label}, {fingers.name}", values, failed))
                over[fingers.name] += [f"{mass:g} kg {n} ({label})" for n in failed]
                if worlds > 1:
                    spreads.append(result.spread)
                if worlds > 1 and fingers == grasp.SET_A:
                    same_start[mass] = _dropped(result.heights, marks)
    checks: list[Check] = []
    for fingers in sets:
        failed = over[fingers.name]
        numbers = {item.split(" ")[2] for item in failed}
        reasons = {KNOWN.get((fingers.name, n), "") for n in numbers}
        checks.append(
            Check(
                name=f"MS4 grasp, {fingers.name}",
                metrics=scores[fingers.name],
                status="exceeds" if failed else "pass",
                detail=(
                    f"{len(failed)} over: "
                    + "; ".join(failed[:6])
                    + (" ..." if len(failed) > 6 else "")
                )
                if failed
                else f"{len(masses)} masses within tolerance",
                explained_by=""
                if not failed or "" in reasons
                else "; ".join(sorted(reasons)),
            )
        )
    checks.append(
        Check(
            name="PhysX CPU replay of the plan",
            status="pass" if replay_gap <= 1e-6 else "exceeds",
            detail=f"largest cube distance from the planning run: {replay_gap:.3g} m",
            metrics=[
                Metric("plan", "max position error", "m", replay_gap, 1e-6, "max")
            ],
        )
    )
    lines = [
        __doc__ or "",
        "",
        "Tolerances: "
        + ", ".join(f"{n} {GRASP[n].value:g} {GRASP[n].unit}" for n in GRASP)
        + "; dropped as on PhysX CPU. Lengths in mm.",
        "",
        f"Segments (action index each starts at): {marks}.",
        "",
        "| Mass | Run | Push | vs CPU | Finger gap | Penetration mean / max | Slip "
        "| vs CPU | Dropped | Release vs CPU |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    references = {
        mass: values for mass, label, values, _ in rows if label == "PhysX CPU"
    }
    for mass, label, values, failed in rows:
        reference = references[mass]

        def mark(number: str, text: str, failed: list[str] = failed) -> str:
            return text + (" **over**" if number in failed else "")

        against = label != "PhysX CPU"
        cells = [
            _mm(values["push_mm"] / 1e3),
            mark("push", _mm(_against(values, reference, "push"))) if against else "",
            mark("finger_gap", _mm(values["finger_gap"])),
            _mm(values["penetration_mean"])
            + " / "
            + mark("penetration_max", _mm(values["penetration_max"])),
            _mm(values["slip"]),
            mark("slip", _mm(_against(values, reference, "slip"))) if against else "",
            mark("dropped", "yes" if values["dropped"] else "no"),
            mark("release", _mm(_against(values, reference, "release")))
            if against
            else "",
        ]
        lines.append(f"| {mass:g} kg | {label} | " + " | ".join(cells) + " |")
    if spreads:
        lines.append(
            f"\nLargest distance of any of the {GPU_WORLDS} MS4 GPU worlds' cube from "
            f"world 0's: {max(spreads):.3g} m."
        )
    if full:
        flip_lines, summary = flips(context, plan_path, marks, same_start)
        lines += flip_lines
        checks.append(Check(name="Grasp flip rate", status="recorded", detail=summary))
    return Section(title="Layer 2: grasp", checks=checks, markdown="\n".join(lines))
