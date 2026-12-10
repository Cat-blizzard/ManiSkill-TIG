"""M1's drawer test, rerun: the generated drawer cabinet is pulled open with a joint
force of +10 N for 1.5 s and pushed shut with -10 N for 1.5 s. MS4 runs 1 world on the
CPU and 1024 on the GPU; ManiSkill 3 ran PhysX CPU (1 world) and GPU (1024 worlds), once
as it loads the URDF ("default": joint friction and link damping 0.05) and once with
those set to 0 ("zeroed"). The table keeps M1's published results alongside the
current measurements at 60 Hz. MS4 now uses MuJoCo's native limit response on this
URDF. Its replay regression and the physical overshoot requirement are separate checks."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from benchmarks.common.digits import printed_like, same_as_printed
from benchmarks.common.ms3 import ms3_result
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


def run_ms4(num_envs: int, device: str | None) -> Series:
    """Pull and push in MS4 with the M1 test's own code."""
    with tempfile.TemporaryDirectory() as tmp:
        result = drawer.run_pull_and_push(Path(tmp), num_envs, device)
    q, handle, slide = result["qpos"], result["handle"], result["axis"]
    offset = handle - handle[:, :1]
    along = offset @ slide
    off_axis = np.linalg.norm(offset - along[..., None] * slide, axis=2).max(axis=0)
    return Series(qpos=q[0], off_axis=off_axis, spread=float(np.abs(q - q[:1]).max()))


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
    from benchmarks.report import Check, Section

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
        results = [row.matches for row in rows if row.column.startswith("ms4_") == ms4]
        checks.append(
            Check(
                label,
                "pass" if all(results) else "exceeds",
                f"{sum(results)} of {len(results)} match at the printed digits",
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
    return Section(title="M1 drawer", checks=checks, markdown="\n".join(lines))
