"""M1's force limit cases, rerun: a 1 kg slider driven towards 1 m (kp 1e4, kd 1e2,
force limit 5 N, or 3 N in case c'), F_eff = m v(0.1 s) / 0.1 s. MS4 runs 1 world on
the CPU and 1024 on the GPU; ManiSkill 3 ran PhysX CPU (1 world) and GPU (16 worlds)
with the slider's joint friction and link damping set to 0, and once with PhysX's
default joint friction 0.05 kept. Every number of M1 report 3.5 is recomputed and
compared with the report at the digits it printed."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from benchmarks.common.digits import printed_like, same_as_printed
from benchmarks.common.model_scores import table_scores
from benchmarks.common.ms3 import ms3_result
from benchmarks.scenes import force_limit

if TYPE_CHECKING:
    from benchmarks.report import Context, Section

GPU_WORLDS = 1024
MS3_GPU_WORLDS = 16

# M1 report 3.5, as printed: per case, the force on MS4's joint, MS4's F_eff, PhysX's
# F_eff with friction and link damping 0; and PhysX's F_eff with its default friction.
M1_TABLE: dict[str, dict[str, str]] = {
    "a position": dict(joint="5.0", ms4="3.53", physx="5.00"),
    "b position_velocity v*=0": dict(joint="5.0", ms4="3.53", physx="5.00"),
    "c position_velocity v*=10": dict(joint="5.0", ms4="3.53", physx="5.00"),
    "d velocity v*=10": dict(joint="5.0", ms4="3.53", physx="5.00"),
    "c' limit 3 N": dict(joint="3.0", ms4="2.12", physx="3.00"),
}
M1_PHYSX_FRICTION = {"a position": "4.478", "c' limit 3 N": "2.478"}


def run_ms3(context: Context, backend: str, variant: str) -> dict[str, dict[str, Any]]:
    """ManiSkill 3's rows by case name; stored or live."""
    gpu = backend == "physx_cuda"
    spec = force_limit.rig_scene().to_json()
    spec["run"] = {
        "backend": backend,
        "num_envs": MS3_GPU_WORLDS if gpu else 1,
        "variant": variant,
    }
    spec["task"] = {
        "cases": force_limit.ms3_cases(),
        "steps": force_limit.STEPS,
        "mass": force_limit.MASS,
    }
    side = "gpu" if gpu else "cpu"
    path = ms3_result(
        context,
        "force_limit",
        spec,
        f"force_limit/{side}_{variant}.json",
        f"ManiSkill 3 PhysX {side.upper()} force limit cases ({variant}): F_eff",
    )
    rows: list[dict[str, Any]] = json.loads(path.read_text())
    return {row["case"]: row for row in rows}


def run(context: Context) -> Section:
    from benchmarks.report import Check, Metric, Section, finite_number

    rows: list[tuple[str, str, float, str]] = []
    spreads: list[Metric] = []
    for case in force_limit.CASES:
        low, high, joint = force_limit.run_ms4(case, 1, None)
        gpu_low, gpu_high, _ = force_limit.run_ms4(case, GPU_WORLDS, "cuda:0")
        values = (low, high, gpu_low, gpu_high)
        if not all(finite_number(float(v)) for v in values):
            raise ValueError(f"nonfinite force range for {case.name}")
        spreads.append(
            Metric(
                case.name,
                "MS4 CPU and GPU spread",
                "N",
                float(max(values) - min(values)),
                0,
                "max",
            )
        )
        expected = M1_TABLE[case.name]
        rows.append((case.name, "MS4 joint force", joint, expected["joint"]))
        rows.append((case.name, "MS4 F_eff", low, expected["ms4"]))
    for backend in ("physx_cpu", "physx_cuda"):
        zeroed = run_ms3(context, backend, "zeroed")
        friction = run_ms3(context, backend, "zero_link_damping")
        side = "GPU" if backend == "physx_cuda" else "CPU"
        for case in force_limit.CASES:
            row = zeroed[case.name]
            spreads.append(
                Metric(
                    case.name,
                    f"PhysX {side} spread",
                    "N",
                    abs(row["F_eff_max"] - row["F_eff_min"]),
                    0,
                    "max",
                )
            )
            rows.append(
                (
                    case.name,
                    f"PhysX {side} F_eff",
                    row["F_eff_min"],
                    M1_TABLE[case.name]["physx"],
                )
            )
            if case.name in M1_PHYSX_FRICTION:
                rows.append(
                    (
                        case.name,
                        f"PhysX {side} F_eff, default friction",
                        friction[case.name]["F_eff_min"],
                        M1_PHYSX_FRICTION[case.name],
                    )
                )
    same = [r for r in rows if same_as_printed(r[2], r[3])]
    checks = [
        Check(
            name="M1 report 3.5 numbers",
            metrics=[
                m
                for case, name, value, text in rows
                for m in table_scores(
                    f"{case} / {name}", float(value), text, same_as_printed(value, text)
                )
            ],
            status="pass" if len(same) == len(rows) else "exceeds",
            detail=f"{len(same)} of {len(rows)} the same at the printed digits",
        ),
        Check(
            name="Same F_eff in every world, MS4 CPU and GPU",
            status="pass" if not any(m.failed for m in spreads) else "exceeds",
            metrics=spreads,
            detail="M1: CPU 1 world and GPU 1024 worlds give the same result",
        ),
    ]
    lines = [
        __doc__ or "",
        "",
        "| Case | Number | M1 report | Now | Same at M1's digits |",
        "|---|---|---|---|---|",
        *(
            f"| {case} | {name} | {text} | {printed_like(value, text)} "
            f"({value:.6g}) | {'yes' if same_as_printed(value, text) else 'no'} |"
            for case, name, value, text in rows
        ),
        "",
    ]
    return Section(title="M1 force limit", checks=checks, markdown="\n".join(lines))
