"""Layer 4: does one backend reproduce its own results? (design 4.4, 4.5)

Each scene (D3 first, then the chaotic D1 and D2) runs 180 control steps several times:
twice in one process, again in a second process, with the reference world moved to
world 5 and 15, with 1, 256 and 1024 worlds instead of 16, with every world the same,
with MS4's CUDA graph off, and on a second GPU. The trajectory of the reference world
(joint positions of the Panda, poses of the free cubes) is compared bit for bit. Where
two runs differ, the largest difference at control steps 1, 10, 60 and 180 is reported:
arm joints (rad), fingers (m), cube positions (m) and cube rotations (rad), and the first
control step that differs.

MS4 runs live; every MS4 run happens in a worker process (``python -m
benchmarks.layers.determinism worker``), so each comparison knows exactly which process
and GPU produced what. ManiSkill 3 runs live with ``--ms3-python``, otherwise its rows
come from the stored ``determinism.json``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from benchmarks.common.run_info import REPO
from benchmarks.scenes import determinism as scenes
from benchmarks.scenes.determinism import (
    CHECK_STEPS,
    PANDA_PRISMATIC,
    STEPS,
    DeterminismScene,
)

if TYPE_CHECKING:
    from benchmarks.report import Context, Section

Array = np.ndarray[Any, Any]

SEQUENCE = "tracking/seq_panda_S3.npz"
"""D3's arm targets: M1's Panda S3, stored with the reference data."""
REFERENCE = "determinism.json"
"""The ManiSkill 3 rows, as recorded."""
QUANTITIES = ("joint_rad", "finger_m", "body_m", "body_rad")


@dataclass(frozen=True)
class Run:
    """One run of a scene."""

    label: str
    num_envs: int
    reference_world: int = 0
    identical: bool = False
    cuda_graph: bool = True


@dataclass(frozen=True)
class Process:
    """Runs that share one process. ``gpu``: ``main`` or ``second`` for a CUDA process,
    None for a CPU one."""

    name: str
    gpu: str | None
    runs: tuple[Run, ...]
    enhanced_determinism: bool = False
    """ManiSkill 3 CPU only: PhysX's ``enable_enhanced_determinism``."""


SAME = Run("same_a", 16)
SAME_B = Run("same_b", 16)
CPU_SAME = Run("same_a", 1)
CPU_SAME_B = Run("same_b", 1)
GPU_MATRIX = (
    SAME,
    SAME_B,
    Run("world5", 16, reference_world=5),
    Run("world15", 16, reference_world=15),
    Run("n1", 1),
    Run("n256", 256),
    Run("n1024", 1024),
    Run("identical", 16, identical=True),
)
GRAPH_OFF = Run("graph_off", 16, cuda_graph=False)


def ms4_plan(full: bool) -> tuple[Process, ...]:
    """MS4's processes: quick runs D3's same-process and world-index rows only."""
    if not full:
        return (Process("gpu", "main", GPU_MATRIX[:4]),)
    return (
        Process("gpu", "main", (*GPU_MATRIX, GRAPH_OFF)),
        Process("gpu_again", "main", (SAME,)),
        Process("gpu_other", "second", (SAME,)),
        Process("cpu", None, (CPU_SAME, CPU_SAME_B)),
        Process("cpu_again", None, (CPU_SAME,)),
    )


def ms3_plan() -> tuple[Process, ...]:
    """ManiSkill 3's processes (always the full matrix; it is recorded once)."""
    return (
        Process("gpu", "main", GPU_MATRIX),
        Process("gpu_again", "main", (SAME,)),
        Process("gpu_other", "second", (SAME,)),
        Process("cpu", None, (CPU_SAME, CPU_SAME_B)),
        Process("cpu_again", None, (CPU_SAME,)),
        Process("cpu_enh", None, (CPU_SAME, CPU_SAME_B), enhanced_determinism=True),
        Process("cpu_enh_again", None, (CPU_SAME,), enhanced_determinism=True),
    )


# Row name, then two (process, run label) pairs, or one pair and None for the spread
# over the worlds of an "identical" run.
Pair = tuple[str, str]
COMPARISONS: tuple[tuple[str, Pair, Pair | None], ...] = (
    ("GPU: same process", ("gpu", "same_a"), ("gpu", "same_b")),
    ("GPU: another process", ("gpu", "same_a"), ("gpu_again", "same_a")),
    ("GPU: reference in world 5", ("gpu", "same_a"), ("gpu", "world5")),
    ("GPU: reference in world 15", ("gpu", "same_a"), ("gpu", "world15")),
    ("GPU: N=1 instead of 16", ("gpu", "same_a"), ("gpu", "n1")),
    ("GPU: N=256 instead of 16", ("gpu", "same_a"), ("gpu", "n256")),
    ("GPU: N=1024 instead of 16", ("gpu", "same_a"), ("gpu", "n1024")),
    ("GPU: CUDA graph off", ("gpu", "same_a"), ("gpu", "graph_off")),
    ("GPU: second GPU", ("gpu", "same_a"), ("gpu_other", "same_a")),
    ("GPU: 16 identical worlds", ("gpu", "identical"), None),
    ("CPU: same process", ("cpu", "same_a"), ("cpu", "same_b")),
    ("CPU: another process", ("cpu", "same_a"), ("cpu_again", "same_a")),
    (
        "CPU, enhanced determinism: same process",
        ("cpu_enh", "same_a"),
        ("cpu_enh", "same_b"),
    ),
    (
        "CPU, enhanced determinism: another process",
        ("cpu_enh", "same_a"),
        ("cpu_enh_again", "same_a"),
    ),
)


# ---------------------------------------------------------------------------------- #
# Recording (also mirrored in benchmarks/ms3/run.py, which cannot import this module)
# ---------------------------------------------------------------------------------- #
def rotation_angle(a: Array, b: Array) -> Array:
    """Angle (rad) between xyzw quaternions, accurate for tiny angles."""
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    ax, aw = a[..., :3], a[..., 3:]
    bx, bw = b[..., :3], b[..., 3:]
    # r = conj(a) * b
    rw = (aw * bw + (ax * bx).sum(-1, keepdims=True))[..., 0]
    rx = aw * bx - bw * ax - np.cross(ax, bx)
    return 2 * np.arctan2(np.linalg.norm(rx, axis=-1), np.abs(rw))


def summarize(
    qpos: list[Array], bodies: list[Array], reference_world: int
) -> dict[str, Array]:
    """The reference world's trajectory, and per control step the largest difference
    of any world from it (meaningful for an "identical" run)."""
    q = np.stack(qpos)  # (T+1, N, dof)
    b = np.stack(bodies)  # (T+1, N, nb, 7)
    ref_q = q[:, reference_world]
    ref_b = b[:, reference_world]
    dq = np.abs(q.astype(np.float64) - ref_q[:, None].astype(np.float64))
    arm = [j for j in range(q.shape[2]) if j not in PANDA_PRISMATIC]
    fingers = [j for j in PANDA_PRISMATIC if j < q.shape[2]]
    zero = np.zeros(len(q))
    if b.shape[2]:
        dp = np.linalg.norm(
            b[..., :3].astype(np.float64) - ref_b[:, None, :, :3], axis=-1
        )
        dr = rotation_angle(
            b[..., 3:], np.broadcast_to(ref_b[:, None, :, 3:], b[..., 3:].shape)
        )
        spread_m, spread_rad = dp.max(axis=(1, 2)), dr.max(axis=(1, 2))
    else:
        spread_m, spread_rad = zero, zero
    return {
        "qpos": ref_q,
        "bodies": ref_b,
        "spread_joint_rad": dq[:, :, arm].max(axis=(1, 2)),
        "spread_finger_m": dq[:, :, fingers].max(axis=(1, 2)) if fingers else zero,
        "spread_body_m": spread_m,
        "spread_body_rad": spread_rad,
    }


def _qpos_rows(articulation: Any) -> Array:
    """An articulation's joint positions per world, (N, dof), as a copy."""
    return np.asarray(articulation.get_qpos().numpy()).copy()


def _pose_rows(actor: Any) -> Array:
    """An actor's pose per world, (N, 7) with an xyzw quaternion."""
    return np.asarray(actor.pose.numpy())


def record_ms4(
    scene: DeterminismScene, run: Run, device: str
) -> tuple[dict[str, Array], float]:
    """Run a scene once in MS4; return its summary and the stepping time (s)."""
    from benchmarks.scenes.env import ParityEnv
    from mani_skill.sim.core.pose import Pose
    from mani_skill.sim.newton.sim import NewtonSimConfig

    state = scenes.initial_state(
        scene, run.num_envs, run.reference_world, run.identical
    )
    env = ParityEnv(
        scene.spec,
        num_envs=run.num_envs,
        device=device,
        sim_config=NewtonSimConfig(
            sim_freq=scene.spec.sim_freq,
            control_freq=scene.spec.control_freq,
            use_cuda_graph=run.cuda_graph,
        ),
        control_mode=scene.control_mode,
    )

    def start(e: ParityEnv) -> None:
        if scene.tracked == "robot":
            assert e.agent is not None
            e.agent.reset(state.qpos)
        else:
            articulation = e.urdf_articulations[scene.tracked]
            articulation.set_qpos(state.qpos)
            articulation.set_qvel(np.zeros_like(state.qpos))
        for name in scene.free_actors:
            rows = state.actor_poses[name]
            e.parity_actors[name].set_pose(Pose(rows[:, :3], q=rows[:, 3:]))

    env.on_episode_start = start
    try:
        env.reset()
        if scene.tracked == "robot":
            assert env.agent is not None
            articulation = env.agent.robot
        else:
            articulation = env.urdf_articulations[scene.tracked]
        empty = np.zeros((run.num_envs, 0, 7), np.float32)

        def frame() -> tuple[Array, Array]:
            q = _qpos_rows(articulation)
            poses = [_pose_rows(env.parity_actors[n]) for n in scene.free_actors]
            return q, np.stack(poses, axis=1) if poses else empty

        q0, b0 = frame()
        qpos, bodies = [q0], [b0]
        began = time.perf_counter()
        for t in range(STEPS):
            if scene.actions is None:
                env.step(None)
            else:
                env.step(np.tile(scene.actions[t], (run.num_envs, 1)))
            q, b = frame()
            qpos.append(q)
            bodies.append(b)
        seconds = time.perf_counter() - began
    finally:
        env.close()
    return summarize(qpos, bodies, run.reference_world), seconds


def scene_by_name(name: str, reference_dir: Path) -> DeterminismScene:
    if name == "D1":
        return scenes.d1()
    if name == "D2":
        return scenes.d2()
    return scenes.d3(reference_dir / SEQUENCE)


def worker(config_path: str) -> None:
    """Run every run of one process for one scene and save each as ``LABEL.npz``."""
    config = json.loads(Path(config_path).read_text())
    scene = scene_by_name(config["scene"], Path(config["reference_dir"]))
    out = Path(config["out"])
    out.mkdir(parents=True, exist_ok=True)
    meta: dict[str, Any] = {}
    for data in config["runs"]:
        run = Run(**data)
        summary, seconds = record_ms4(scene, run, config["device"])
        arrays: dict[str, Any] = dict(summary)
        np.savez_compressed(out / f"{run.label}.npz", **arrays)
        meta[run.label] = {"seconds": round(seconds, 3)}
    (out / "meta.json").write_text(json.dumps(meta))


# ---------------------------------------------------------------------------------- #
# Running the processes
# ---------------------------------------------------------------------------------- #
def _gpu_index(context: Context, gpu: str | None) -> int | None:
    if gpu is None:
        return None
    return context.gpu if gpu == "main" else context.second_gpu


def run_ms4_process(
    context: Context, scene: str, process: Process, out: Path
) -> Path | None:
    """Run one MS4 process; None if it needs a second GPU that was not given."""
    env = dict(os.environ)
    if process.gpu is not None:
        index = _gpu_index(context, process.gpu)
        if index is None and process.gpu == "second":
            return None
        if index is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(index)
    target = out / f"ms4_{scene}_{process.name}"
    config = {
        "scene": scene,
        "reference_dir": str(context.reference_dir),
        "device": "cuda" if process.gpu is not None else "cpu",
        "runs": [asdict(run) for run in process.runs],
        "out": str(target),
    }
    config_path = out / f"ms4_{scene}_{process.name}.json"
    config_path.write_text(json.dumps(config))
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "benchmarks.layers.determinism",
            "worker",
            str(config_path),
        ],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=3600,
        check=False,
    )
    if result.returncode != 0:
        tail = (result.stdout + result.stderr)[-3000:]
        raise RuntimeError(
            f"MS4 determinism worker {scene}/{process.name} failed:\n{tail}"
        )
    return target


def ms3_spec(
    context: Context, scene: DeterminismScene, process: Process
) -> dict[str, Any]:
    """What ``benchmarks/ms3/run.py determinism`` takes for one process."""
    spec = scene.spec.to_json()
    run_config: dict[str, Any] = {
        "backend": "physx_cuda" if process.gpu is not None else "physx_cpu",
        "control_mode": scene.control_mode,
    }
    if process.enhanced_determinism:
        run_config["sim_config"] = {
            "scene_config": {"enable_enhanced_determinism": True}
        }
    spec["run"] = run_config
    spec["task"] = {
        "tracked": scene.tracked,
        "free_actors": list(scene.free_actors),
        "prismatic": list(PANDA_PRISMATIC),
        "steps": STEPS,
        "actions": None if scene.actions is None else scene.actions.tolist(),
        "runs": [
            {
                **asdict(run),
                "init": scenes.initial_state(
                    scene, run.num_envs, run.reference_world, run.identical
                ).to_json(),
            }
            for run in process.runs
        ],
    }
    return spec


def run_ms3_process(
    context: Context, scene: DeterminismScene, process: Process
) -> Path | None:
    """Run one ManiSkill 3 process live; None if it needs a missing second GPU."""
    from benchmarks.common.ms3 import run_task

    env: dict[str, str] = {}
    if process.gpu is not None:
        index = _gpu_index(context, process.gpu)
        if index is None and process.gpu == "second":
            return None
        if index is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(index)
    return run_task(
        context,
        "determinism",
        ms3_spec(context, scene, process),
        f"ms3_{scene.name}_{process.name}",
        env_overrides=env,
    )


# ---------------------------------------------------------------------------------- #
# Comparing
# ---------------------------------------------------------------------------------- #
@dataclass
class Row:
    """One comparison of one scene."""

    name: str
    bitwise: bool | None
    """None: not run."""
    first_step: int | None
    at: dict[int, dict[str, float]]
    """Control step -> quantity -> largest difference."""


def _per_step(a: dict[str, Array], b: dict[str, Array]) -> dict[str, Array]:
    qa, qb = a["qpos"].astype(np.float64), b["qpos"].astype(np.float64)
    dq = np.abs(qa - qb)
    arm = [j for j in range(dq.shape[1]) if j not in PANDA_PRISMATIC]
    fingers = [j for j in PANDA_PRISMATIC if j < dq.shape[1]]
    zero = np.zeros(len(dq))
    ba, bb = a["bodies"], b["bodies"]
    if ba.shape[1]:
        body_m = np.linalg.norm(
            ba[..., :3].astype(np.float64) - bb[..., :3], axis=-1
        ).max(axis=1)
        body_rad = rotation_angle(ba[..., 3:], bb[..., 3:]).max(axis=1)
    else:
        body_m = body_rad = zero
    return {
        "joint_rad": dq[:, arm].max(axis=1),
        "finger_m": dq[:, fingers].max(axis=1) if fingers else zero,
        "body_m": body_m,
        "body_rad": body_rad,
    }


def compare(name: str, a: dict[str, Array] | None, b: dict[str, Array] | None) -> Row:
    """Bitwise comparison of two runs' reference worlds, and the bounds."""
    if a is None or b is None:
        return Row(name, None, None, {})
    steps = len(a["qpos"])
    same_step = [
        bool(
            np.array_equal(a["qpos"][t], b["qpos"][t])
            and np.array_equal(a["bodies"][t], b["bodies"][t])
        )
        for t in range(steps)
    ]
    differ = [t for t, same in enumerate(same_step) if not same]
    per = _per_step(a, b)
    return Row(
        name,
        not differ,
        differ[0] if differ else None,
        {
            t: {k: float(per[k][t]) for k in QUANTITIES}
            for t in CHECK_STEPS
            if t < steps
        },
    )


def spread(name: str, a: dict[str, Array] | None) -> Row:
    """Differences between the worlds of an "identical" run."""
    if a is None:
        return Row(name, None, None, {})
    per = {k: a[f"spread_{k}"] for k in QUANTITIES}
    nonzero = [
        t
        for t in range(len(per["joint_rad"]))
        if any(per[k][t] > 0 for k in QUANTITIES)
    ]
    return Row(
        name,
        not nonzero,
        nonzero[0] if nonzero else None,
        {t: {k: float(per[k][t]) for k in QUANTITIES} for t in CHECK_STEPS},
    )


def rows_from(results: dict[str, Path | None]) -> list[Row]:
    """Every comparison whose processes ran; ``results`` maps process -> folder."""

    def planned(pair: Pair) -> bool:
        if pair[0] not in results:
            return False  # process not in the plan
        folder = results[pair[0]]
        return folder is None or (folder / f"{pair[1]}.npz").exists()

    def load(pair: Pair) -> dict[str, Array] | None:
        folder = results[pair[0]]
        if folder is None:  # planned, but skipped (no second GPU)
            return None
        with np.load(folder / f"{pair[1]}.npz") as data:
            return {k: data[k] for k in data.files}

    rows: list[Row] = []
    for name, first, second in COMPARISONS:
        if not planned(first) or (second is not None and not planned(second)):
            continue
        if second is None:
            rows.append(spread(name, load(first)))
        else:
            rows.append(compare(name, load(first), load(second)))
    return rows


def row_to_json(row: Row) -> dict[str, Any]:
    return {
        "name": row.name,
        "bitwise": row.bitwise,
        "first_step": row.first_step,
        "at": {str(t): v for t, v in row.at.items()},
    }


def row_from_json(data: dict[str, Any]) -> Row:
    return Row(
        data["name"],
        data["bitwise"],
        data["first_step"],
        {int(t): v for t, v in data["at"].items()},
    )


# ---------------------------------------------------------------------------------- #
# The section
# ---------------------------------------------------------------------------------- #
def _cell(values: dict[str, float]) -> str:
    def f(x: float) -> str:
        return "0" if x == 0 else f"{x:.1e}"

    return (
        f"{f(values['joint_rad'])} / {f(values['finger_m'])} / "
        f"{f(values['body_m'])} / {f(values['body_rad'])}"
    )


def table(rows: list[Row]) -> list[str]:
    head = " | ".join(f"step {t}" for t in CHECK_STEPS)
    lines = [
        f"| Comparison | Bitwise | First differing step | {head} |",
        "|---|---|---|" + "---|" * len(CHECK_STEPS),
    ]
    for row in rows:
        if row.bitwise is None:
            lines.append(
                f"| {row.name} | not run | | " + " | " * (len(CHECK_STEPS) - 1) + " |"
            )
            continue
        cells = " | ".join(_cell(row.at[t]) if t in row.at else "" for t in CHECK_STEPS)
        first = "" if row.first_step is None else str(row.first_step)
        lines.append(
            f"| {row.name} | {'yes' if row.bitwise else 'no'} | {first} | {cells} |"
        )
    return lines


def ms3_rows(context: Context) -> tuple[dict[str, list[Row]], str]:
    """ManiSkill 3's rows per scene: live (and stored with ``--record-ms3``) or
    stored. Returns the rows and where they came from."""
    from benchmarks.common.ms3 import store_reference

    if context.live_ms3:
        rows: dict[str, list[Row]] = {}
        for name in ("D3", "D1", "D2"):
            scene = scene_by_name(name, context.reference_dir)
            results = {p.name: run_ms3_process(context, scene, p) for p in ms3_plan()}
            rows[name] = rows_from(results)
        if context.record_ms3:
            produced = context.work_dir / REFERENCE
            produced.write_text(
                json.dumps(
                    {k: [row_to_json(r) for r in v] for k, v in rows.items()}, indent=1
                )
            )
            store_reference(
                context,
                REFERENCE,
                produced,
                "ManiSkill 3 PhysX layer 4 comparisons (bitwise or largest difference)",
            )
        return rows, "live"
    path = context.reference_dir / REFERENCE
    if not path.exists():
        return {}, "missing"
    data: dict[str, list[dict[str, Any]]] = json.loads(path.read_text())
    return {k: [row_from_json(r) for r in v] for k, v in data.items()}, "stored"


def run(context: Context) -> Section:
    from benchmarks.report import Check, Section

    full = context.suite == "full"
    names = ("D3", "D1", "D2") if full else ("D3",)
    lines = [
        __doc__.strip() if __doc__ else "",
        "",
        "Cells: arm joints (rad) / fingers (m) / cube positions (m) / cube rotations "
        "(rad), the largest difference at that control step.",
        "",
    ]
    checks: list[Check] = []
    ms3, source = ms3_rows(context)
    with tempfile.TemporaryDirectory(dir=context.work_dir) as tmp:
        for name in names:
            results = {
                p.name: run_ms4_process(context, name, p, Path(tmp))
                for p in ms4_plan(full)
            }
            rows = rows_from(results)
            ran = [r for r in rows if r.bitwise is not None]
            bitwise = sum(bool(r.bitwise) for r in ran)
            checks.append(
                Check(
                    name=f"MS4 {name}",
                    status="pass" if bitwise == len(ran) else "recorded",
                    detail=f"{bitwise} of {len(ran)} comparisons bitwise",
                )
            )
            lines += [f"### {name}, MS4", "", *table(rows), ""]
            if name in ms3:
                ran3 = [r for r in ms3[name] if r.bitwise is not None]
                bitwise3 = sum(bool(r.bitwise) for r in ran3)
                checks.append(
                    Check(
                        name=f"ManiSkill 3 PhysX {name} ({source})",
                        status="pass" if bitwise3 == len(ran3) else "recorded",
                        detail=f"{bitwise3} of {len(ran3)} comparisons bitwise",
                    )
                )
                lines += [
                    f"### {name}, ManiSkill 3 PhysX ({source})",
                    "",
                    *table(ms3[name]),
                    "",
                ]
    return Section(
        title="Layer 4: determinism", checks=checks, markdown="\n".join(lines)
    )


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "worker":
        worker(sys.argv[2])
    else:
        raise SystemExit("usage: python -m benchmarks.layers.determinism worker CONFIG")
