"""Joint limit impact (Goal 5 design 2.6, M1 report 5.1): a link of 0.1, 1 or 10 kg on
a horizontal prismatic joint hits the upper limit at 0.1, 0.5 or 1 m/s; 240 Hz, every
physics step recorded, 2 s. MS4 runs MuJoCo's native limit response and ke 1e5 with
critical damping (set in this benchmark only), on the CPU (1 world) and in full also
on the GPU (1 and 1024 worlds from the same start: world 0 compared, the largest
difference of any world from world 0 recorded). ManiSkill 3 ran PhysX CPU and GPU, 1
world each, with the joint friction and link damping PhysX adds set to 0. Quick runs
1 kg at 0.5 m/s on the MS4 CPU.

Overshoot: how far past the limit the joint goes. Settle: time from the first touch
until the joint stays within 1 mm of the limit and below 1 cm/s (inf: not within 2 s).
Rebound: the largest speed away from the limit after the touch, as a fraction of the
impact speed. Retreat: how far the joint moves back from the limit (recorded only)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

from benchmarks.common.ms3 import ms3_result
from benchmarks.scenes import limit
from benchmarks.tolerances import LIMIT

if TYPE_CHECKING:
    from benchmarks.report import Context, Section

GPU_WORLDS = 1024
CHECKED = ("overshoot", "settle", "rebound")
GAINS_SCALED = (
    "Newton 1.8.0's force-space conversion changes the transient limit response. "
    "At the default dmax of 0.95 a critical damping request becomes an effective "
    "damping ratio of about 0.224. The first limit reaction can be about 5% of the "
    "force computed from the authored gains at saturated impedance. Under a constant "
    "load F the steady violation still follows F / ke. See Newton issue #5787."
)


def run_ms3(
    context: Context, mass: float, backend: str
) -> dict[float, dict[str, float]]:
    """ManiSkill 3's metrics for one mass, by speed; stored or live."""
    side = "gpu" if backend == "physx_cuda" else "cpu"
    spec = limit.rig_scene(mass).to_json()
    spec["run"] = {"backend": backend, "num_envs": 1, "variant": "zeroed"}
    spec["task"] = limit.ms3_task()
    path = ms3_result(
        context,
        "limit_impact",
        spec,
        f"limit/{f'{mass:g}'.replace('.', 'p')}kg_{side}.npz",
        f"ManiSkill 3 PhysX {side.upper()} joint limit impact, {mass:g} kg: world 0 "
        "joint position and speed per physics step, one row per speed",
    )
    out: dict[float, dict[str, float]] = {}
    with np.load(path, allow_pickle=False) as data:
        speeds, q, v = data["speeds"], data["q"], data["v"]
    expected = (len(limit.SPEEDS), limit.STEPS + 1)
    if q.shape != expected or v.shape != expected:
        raise ValueError(f"expected reference position and velocity shape {expected}")
    if (
        speeds.shape != (len(limit.SPEEDS),)
        or speeds.dtype.kind != "f"
        or not np.array_equal(speeds, np.asarray(limit.SPEEDS, dtype=speeds.dtype))
    ):
        raise ValueError("reference speeds do not match the limit cases")
    for k, speed in enumerate(speeds.tolist()):
        out[limit.SPEEDS[k]] = limit.metrics(q[k], v[k], float(speed))
    return out


def _fmt(number: str, value: float) -> str:
    if math.isinf(value):
        return "inf"
    if number == "overshoot" or number == "retreat":
        return f"{value * 1000:.3g} mm"
    if number == "settle":
        return f"{value:.3g} s"
    return f"{value:.3g}"


def _ok(number: str, value: float) -> bool:
    return value <= LIMIT[number].value


def run(context: Context) -> Section:
    """Score all requested rigs and preserve their numerical results for comparison."""
    from benchmarks.report import Check, Section

    full = context.suite == "full"
    cases = limit.CASES if full else (limit.QUICK_CASE,)
    ms4_runs: list[tuple[str, int, str | None]] = [("CPU", 1, None)]
    if full:
        ms4_runs += [
            ("GPU 1", 1, "cuda:0"),
            (f"GPU {GPU_WORLDS}", GPU_WORLDS, "cuda:0"),
        ]
    physx = {
        (mass, backend): run_ms3(context, mass, backend)
        for mass in sorted({c.mass for c in cases})
        for backend in ("physx_cpu", "physx_cuda")
    }
    rows: list[tuple[str, str, dict[str, float]]] = []
    spreads: list[float] = []
    measurements: dict[str, Any] = {}

    def record(
        case: limit.LimitCase,
        label: str,
        values: dict[str, float],
        worlds: int,
        spread: float | None = None,
    ) -> None:
        """Keep validated world counts and distinguish an unsettled trace in JSON."""
        rows.append((case.name, label, values))
        measurements[f"{case.name} / {label}"] = {
            "validated_worlds": worlds,
            "samples_per_world": limit.STEPS + 1,
            "max_position_spread_m": spread,
            "overshoot_m": values["overshoot"],
            "settled": math.isfinite(values["settle"]),
            "settle_s": values["settle"] if math.isfinite(values["settle"]) else None,
            "rebound": values["rebound"],
            "retreat_m": values["retreat"],
        }

    over: dict[str, list[str]] = {limit.DEFAULT.name: [], limit.STIFF.name: []}
    for case in cases:
        for gains in (limit.DEFAULT, limit.STIFF):
            for label, worlds, device in ms4_runs:
                q, v, spread = limit.run_ms4(case, gains, worlds, device)
                values = limit.metrics(q, v, case.speed)
                record(case, f"MS4 {label}, {gains.name}", values, worlds, spread)
                if worlds > 1:
                    spreads.append(spread)
                over[gains.name] += [
                    f"{case.name} {number} ({label})"
                    for number in CHECKED
                    if not _ok(number, values[number])
                ]
        for backend, label in (("physx_cpu", "PhysX CPU"), ("physx_cuda", "PhysX GPU")):
            record(case, label, physx[(case.mass, backend)][case.speed], 1)
    checks: list[Check] = []
    for gains in (limit.DEFAULT, limit.STIFF):
        failed = over[gains.name]
        checks.append(
            Check(
                name=f"MS4 limit, {gains.name}",
                status="exceeds" if failed else "pass",
                detail=(
                    f"{len(failed)} over: "
                    + "; ".join(failed[:6])
                    + (" ..." if len(failed) > 6 else "")
                )
                if failed
                else f"{len(cases)} cases within tolerance",
                explained_by=GAINS_SCALED if failed and gains is limit.STIFF else "",
            )
        )
    physx_over = [
        f"{name} {number} ({label})"
        for name, label, values in rows
        if label.startswith("PhysX")
        for number in CHECKED
        if not _ok(number, values[number])
    ]
    checks.append(
        Check(
            name="PhysX limit (reference)",
            status="recorded",
            detail=f"{len(physx_over)} over the tolerances"
            + (": " + "; ".join(physx_over[:4]) if physx_over else ""),
        )
    )
    tolerance = ", ".join(f"{n} {LIMIT[n].value:g} {LIMIT[n].unit}" for n in CHECKED)
    lines = [
        __doc__ or "",
        "",
        f"Tolerances: {tolerance}.",
        "",
        "| Case | Run | Overshoot | Settle | Rebound | Retreat |",
        "|---|---|---|---|---|---|",
    ]
    for name, label, values in rows:
        cells = [
            _fmt(n, values[n])
            + ("" if n not in CHECKED or _ok(n, values[n]) else " **over**")
            for n in ("overshoot", "settle", "rebound", "retreat")
        ]
        lines.append(f"| {name} | {label} | " + " | ".join(cells) + " |")
    if spreads:
        lines.append(
            f"\nLargest difference of any of the {GPU_WORLDS} MS4 GPU worlds from world "
            f"0: {max(spreads):.3g} m."
        )
    return Section(
        title="Layer 2: joint limit impact",
        checks=checks,
        markdown="\n".join(lines),
        measurements=measurements,
    )
