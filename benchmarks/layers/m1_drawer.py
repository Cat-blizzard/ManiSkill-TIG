"""M1's drawer test, rerun: the generated drawer cabinet is pulled open with a joint
force of +10 N for 1.5 s and pushed shut with -10 N for 1.5 s. MS4 runs 1 world on the
CPU and 1024 on the GPU; ManiSkill 3 ran PhysX CPU (1 world) and GPU (1024 worlds), once
as it loads the URDF ("default": joint friction and link damping 0.05) and once with
those set to 0 ("zeroed"). The table keeps M1's published results alongside the
current measurements at 60 Hz. MS4 now uses MuJoCo's native limit response on this
URDF. Its replay regression and the physical overshoot requirement are separate checks."""

from __future__ import annotations

import hashlib
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from benchmarks.common.digits import printed_like, same_as_printed
from benchmarks.common.model_scores import table_scores
from benchmarks.common.ms3 import ms3_result, sha256
from benchmarks.scenes import drawer
from benchmarks.scenes.shapes import drawer_scene
from benchmarks.tolerances import LIMIT

if TYPE_CHECKING:
    from benchmarks.report import Context, Section

Array = np.ndarray[Any, Any]

GPU_WORLDS = 1024
DT = 1 / 60

COLUMNS = (
    "ms4_cpu",
    "ms4_gpu",
    "cpu_default",
    "gpu_default",
    "cpu_zeroed",
    "gpu_zeroed",
)
"""MS4 CPU and GPU, then PhysX CPU and GPU, default and zeroed."""
# M1 report 3.4, as printed, in the order of COLUMNS.
M1_TABLE: dict[str, tuple[str, ...]] = {
    "off_axis_m": ("3.2e-8", "3.2e-8", "4.4e-8", "6.2e-6", "4.8e-8", "6.6e-6"),
    "time_to_open_s": ("0.667", "0.667", "0.717", "0.717", "0.667", "0.667"),
    "time_to_shut_s": ("0.650", "0.650", "0.717", "0.717", "0.667", "0.667"),
    "end_of_pull_m": ("0.2995", "0.2995", "0.3000", "0.3000", "0.3000", "0.3000"),
    "end_of_push_m": ("0.0004", "0.0004", "0.0000", "0.0000", "0.0000", "0.0000"),
    "max_m": ("0.3248", "0.3248", "0.3000", "0.3000", "0.3000", "0.3000"),
    "min_m": ("-0.0247", "-0.0247", "0", "0", "0", "0"),
    "analytic_error_mm": ("0.37", "0.37", "23", "23", "0.96", "0.96"),
}
M1_SPREAD = "0"
"""M1: in 1024 worlds every world gives the same result (MS4 and PhysX GPU)."""

MS4_NATIVE_LIMIT: dict[str, str] = {
    "off_axis_m": "3.4e-8",
    "time_to_open_s": "0.667",
    "time_to_shut_s": "0.667",
    "end_of_pull_m": "0.3003",
    "end_of_push_m": "-0.0003",
    "max_m": "0.3038",
    "min_m": "-0.0036",
    "analytic_error_mm": "0.37",
}
"""Native limit (solref 0.02 s, damping ratio 1), verified on CPU and 1024 GPU worlds."""


@dataclass
class Series:
    """World 0's joint position, the off-axis distance over all worlds, the spread."""

    qpos: Array
    off_axis: Array
    spread: float
    physics_qpos: Array | None = None
    solref: Array | None = None


@dataclass(frozen=True)
class Measurement:
    name: str
    column: str
    value: float
    historical: str

    @property
    def expected(self) -> str:
        if self.column.startswith("ms4_") and self.name != "spread_over_worlds":
            return MS4_NATIVE_LIMIT[self.name]
        return self.historical

    @property
    def matches(self) -> bool:
        # Zero spread means identical trajectories, even below the displayed precision.
        if self.name == "spread_over_worlds":
            return self.value == 0.0
        return same_as_printed(self.value, self.expected)


def axis() -> Array:
    """The drawer's slide direction in the world."""
    yaw = drawer.ROOT_YAW
    c, s = np.cos(yaw), np.sin(yaw)
    rotation = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return rotation @ drawer.drawer_cabinet().axis_in_cabinet


def run_ms4(
    num_envs: int,
    device: str | None,
    *,
    two_step_limit: bool = False,
    sample_physics: bool = False,
) -> Series:
    """Pull and push in MS4 with the M1 test's own code."""
    with tempfile.TemporaryDirectory() as tmp:
        result = drawer.run_pull_and_push(
            Path(tmp),
            num_envs,
            device,
            two_step_limit=two_step_limit,
            sample_physics=sample_physics,
        )
    q, handle, slide = result["qpos"], result["handle"], result["axis"]
    offset = handle - handle[:, :1]
    along = offset @ slide
    off_axis = np.linalg.norm(offset - along[..., None] * slide, axis=2).max(axis=0)
    return Series(
        qpos=q[0],
        off_axis=off_axis,
        spread=float(np.abs(q - q[:1]).max()),
        physics_qpos=result.get("physics_qpos"),
        solref=result.get("solref"),
    )


@dataclass(frozen=True)
class LimitImpact:
    opening: float
    closing: float
    all_reached: bool

    @property
    def passes(self) -> bool:
        return (
            self.all_reached
            and max(self.opening, self.closing) <= LIMIT["overshoot"].value
        )


def physical_impact(qpos: Array) -> LimitImpact:
    """Peak penetration over every world and physics step of each force phase."""
    expected_frames = 2 * round(drawer.PHASE_SECONDS * 240) + 1
    if qpos.ndim != 2 or not qpos.shape[0] or qpos.shape[1] != expected_frames:
        raise ValueError(
            f"expected {expected_frames} drawer physics frames per world, got {qpos.shape}"
        )
    if not np.isfinite(qpos).all():
        raise ValueError("non-finite drawer physics trace")
    middle = (qpos.shape[1] - 1) // 2
    highest = qpos[:, : middle + 1].max(axis=1)
    lowest = qpos[:, middle:].min(axis=1)
    return LimitImpact(
        opening=max(float(highest.max()) - drawer.STROKE, 0.0),
        closing=max(-float(lowest.min()), 0.0),
        all_reached=bool(
            np.all(highest >= drawer.STROKE - drawer.LIMIT_TOLERANCE)
            and np.all(lowest <= drawer.LIMIT_TOLERANCE)
        ),
    )


def run_ms3(context: Context, backend: str, variant: str) -> Series:
    """ManiSkill 3's pull and push; stored or live."""
    gpu = backend == "physx_cuda"
    cabinet = drawer.drawer_cabinet()
    spec = drawer_scene(context.work_dir).to_json()
    spec["run"] = {
        "backend": backend,
        "num_envs": GPU_WORLDS if gpu else 1,
        "variant": variant,
    }
    spec["task"] = {
        "drawer_link": "drawer",
        "handle_in_drawer": cabinet.handle_in_drawer.tolist(),
        "phase_seconds": drawer.PHASE_SECONDS,
        "force": drawer.FORCE,
        "axis": axis().tolist(),
    }
    side = "gpu" if gpu else "cpu"
    path = ms3_result(
        context,
        "drawer",
        spec,
        f"drawer/{side}_{variant}.npz",
        f"ManiSkill 3 PhysX {side.upper()} drawer pull and push ({variant}): world 0 "
        "joint position and handle, off-axis distance and spread over the worlds",
    )
    data = np.load(path)
    return Series(
        qpos=data["qpos"].astype(np.float64),
        off_axis=data["off_axis"].astype(np.float64),
        spread=float(data["qpos_spread"].max()),
    )


def metrics(series: Series) -> dict[str, float]:
    """M1's drawer numbers (ms4-work/scripts/m1_drawer_*.py)."""
    q = series.qpos
    steps = (len(q) - 1) // 2
    cabinet = drawer.drawer_cabinet()
    tau = cabinet.drawer_mass / drawer.DAMPING
    t = np.arange(len(q)) * DT
    analytic = (drawer.FORCE / drawer.DAMPING) * (t - tau * (1 - np.exp(-t / tau)))
    before = (analytic < drawer.STROKE - 0.01) & (np.arange(len(q)) <= steps)
    opened = np.flatnonzero(q[: steps + 1] >= drawer.STROKE - 1e-3)
    shut = np.flatnonzero(q[steps:] <= 1e-3)
    return {
        "off_axis_m": float(series.off_axis.max()),
        "time_to_open_s": float(opened[0] * DT) if opened.size else float("inf"),
        "time_to_shut_s": float(shut[0] * DT) if shut.size else float("inf"),
        "end_of_pull_m": float(q[steps]),
        "end_of_push_m": float(q[-1]),
        "max_m": float(q.max()),
        "min_m": float(q.min()),
        "analytic_error_mm": float(np.abs(q[before] - analytic[before]).max()) * 1000,
    }


def run(context: Context) -> Section:
    from benchmarks.report import Check, Metric, Section

    full = context.suite == "full"
    series = {
        "ms4_cpu": run_ms4(1, None),
        "ms4_gpu": run_ms4(GPU_WORLDS, "cuda:0"),
        **{
            f"{side}_{variant}": run_ms3(
                context, "physx_cuda" if side == "gpu" else "physx_cpu", variant
            )
            for variant in ("default", "zeroed")
            for side in ("cpu", "gpu")
        },
    }
    values = {column: metrics(s) for column, s in series.items()}
    rows: list[Measurement] = []
    for name, printed in M1_TABLE.items():
        for column, text in zip(COLUMNS, printed, strict=True):
            rows.append(Measurement(name, column, values[column][name], text))
    for column in ("ms4_gpu", "gpu_default", "gpu_zeroed"):
        rows.append(
            Measurement("spread_over_worlds", column, series[column].spread, M1_SPREAD)
        )
    checks: list[Check] = []
    for ms4, label in (
        (False, "PhysX reproduces M1 3.4"),
        (True, "MS4 native-limit replay"),
    ):
        group = [row for row in rows if row.column.startswith("ms4_") == ms4]
        results = [row.matches for row in group]
        checks.append(
            Check(
                label,
                "pass" if all(results) else "exceeds",
                f"{sum(results)} of {len(results)} match at the printed digits",
                metrics=[
                    m
                    for row in group
                    for m in table_scores(
                        f"{row.column} / {row.name}",
                        float(row.value),
                        row.expected,
                        row.matches,
                    )
                ],
            )
        )
    peaks = {
        column: float(
            np.max(
                [0.0, values[column]["max_m"] - drawer.STROKE, -values[column]["min_m"]]
            )
        )
        for column in ("ms4_cpu", "ms4_gpu")
    }
    tolerance = LIMIT["overshoot"].value
    checks.append(
        Check(
            "MS4 drawer overshoot",
            "pass" if all(peak <= tolerance for peak in peaks.values()) else "exceeds",
            f"At control samples: {1000 * peaks['ms4_cpu']:.3f} mm CPU and "
            f"{1000 * peaks['ms4_gpu']:.3f} mm GPU; limit {1000 * tolerance:g} mm",
            metrics=[
                Metric(side, "overshoot", "m", float(peak), tolerance, "max")
                for side, peak in peaks.items()
            ],
        )
    )
    lines = [
        __doc__ or "",
        "",
        "| Number | Column | Historical M1 | Expected replay | Measured | Matches replay |",
        "|---|---|---|---|---|---|",
        *(
            f"| {r.name} | {r.column} | {r.historical} | {r.expected} | "
            f"{printed_like(r.value, r.expected)} ({r.value:.6g}) | "
            f"{'yes' if r.matches else 'no'} |"
            for r in rows
        ),
        "",
    ]
    if full:
        asset_hash = hashlib.sha256(
            drawer.drawer_cabinet().urdf.encode("utf-8")
        ).hexdigest()
        lines.extend(
            [
                "**Drawer slide limit at each 240 Hz physics step**",
                "",
                "One +10 N pull and one −10 N push, each lasting 1.5 s at 60 Hz control. "
                "The optional slide profile uses solref (2/240 s, 1.5). Each row uses the "
                "maximum over all worlds, with a 2 mm criterion on both ends. Every world "
                "must reach both stops within 1 mm. Sampling disables CUDA graph capture "
                "and reads 721 frames per world. Every fourth frame is checked against "
                "the articulation's 60 Hz control trace.",
                "",
                f"Generated drawer URDF SHA-256: {asset_hash}. "
                f"Scene source SHA-256: {sha256(Path(drawer.__file__))}. "
                f"Report layer source SHA-256: {sha256(Path(__file__))}.",
                "",
                "| Slide profile | Device and worlds | Compiled solref (s, damping ratio) "
                "| Opening overshoot (mm) | Closing overshoot (mm) | All reached both stops |",
                "|---|---|---|---:|---:|---|",
            ]
        )
        for worlds, device in ((1, None), (GPU_WORLDS, "cuda:0")):
            side = f"{'CPU' if device is None else 'GPU'} × {worlds}"
            for name, trace in (
                ("native", run_ms4(worlds, device, sample_physics=True)),
                (
                    "two-step",
                    run_ms4(worlds, device, two_step_limit=True, sample_physics=True),
                ),
            ):
                assert trace.physics_qpos is not None and trace.solref is not None
                impact = physical_impact(trace.physics_qpos)
                lines.append(
                    f"| {name} | {side} | {trace.solref[0]:.8g}, {trace.solref[1]:.8g} "
                    f"| {1000 * impact.opening:.4f} | "
                    f"{1000 * impact.closing:.4f} | {'yes' if impact.all_reached else 'no'} |"
                )
                checks.append(
                    Check(
                        f"Drawer {name} limit at physics steps, {side}",
                        "pass" if impact.passes else "exceeds",
                        f"opening {1000 * impact.opening:.4f} mm, "
                        f"closing {1000 * impact.closing:.4f} mm; "
                        f"both stops reached in every world: {impact.all_reached}",
                        metrics=[
                            Metric(
                                "opening",
                                "overshoot",
                                "m",
                                float(impact.opening),
                                tolerance,
                                "max",
                            ),
                            Metric(
                                "closing",
                                "overshoot",
                                "m",
                                float(impact.closing),
                                tolerance,
                                "max",
                            ),
                            Metric(
                                "all worlds",
                                "missed stop",
                                "flag",
                                int(not impact.all_reached),
                                0,
                                "max",
                            ),
                        ],
                    )
                )
    return Section(title="M1 drawer", checks=checks, markdown="\n".join(lines))
