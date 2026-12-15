"""M1's three-way tracking comparison, rerun: MS4 Newton, ManiSkill 3 PhysX CPU and
PhysX GPU replay M1's joint target sequences with ``pd_joint_pos`` (control 60 Hz,
physics 240 Hz, robot root raised 0.5 m). The report checks M1's printed results and
also applies the original trajectory thresholds to today's replay against PhysX CPU.

Inputs are M1's sequences (stored with the reference data, not regenerated). MS4 runs
16 worlds on the GPU and 1 on the CPU; ManiSkill 3 ran 1 world on the CPU and 16 on the
GPU. Tables use world 0.
"""

from __future__ import annotations

import contextlib
import dataclasses
from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from benchmarks.common.digits import printed_like, same_as_printed
from benchmarks.common.model_scores import table_scores
from benchmarks.common.ms3 import ms3_result
from benchmarks.scenes.env import ParityEnv, SceneSpec
from benchmarks.tolerances import TRACKING_FLAG

if TYPE_CHECKING:
    from benchmarks.report import Context, Metric, Section

Array = np.ndarray[Any, Any]

SEQUENCES = {
    "panda": ("S1", "S2", "S3", "S4"),
    "xarm6_nogripper": ("S1", "S4"),
    "so100": ("S1", "S4"),
}
FINGERS = {"panda": (7, 8)}
"""Prismatic joints, reported in mm and kept out of the arm columns."""
TCP_LINK = {"panda": "panda_hand_tcp", "xarm6_nogripper": "link6"}
GPU_WORLDS = 16
EXTRA_WORLDS = (1, 1024)
"""Full suite (Goal 5 design 2.5): the MS4 GPU also tracks with 1 and 1024 worlds;
world 0 is compared with the MS4 CPU within TRACKING_FLAG. M1's numbers stay at 16."""
STEP_INDEX = 30
"""S1 steps all targets at 0.5 s."""
NO_LIMIT = 1e6

LABEL = {
    "panda": "Panda",
    "xarm6_nogripper": "xArm6",
    "so100": "SO100",
}

# M1 report 3.3, as printed. Per robot and sequence: tracking error max MS4 / CPU / GPU
# (rad), arm difference MS4-CPU, MS4-GPU, CPU-GPU (rad), finger difference MS4-CPU and
# CPU-GPU (mm), TCP difference MS4-CPU and CPU-GPU (mm).
M1_TABLE: dict[tuple[str, str], dict[str, str]] = {
    ("panda", "S1"): dict(
        track_ms4="0.371",
        track_cpu="0.350",
        track_gpu="0.350",
        arm_ms4_cpu="0.0266",
        arm_ms4_gpu="0.0268",
        arm_cpu_gpu="6.8e-4",
        finger_ms4_cpu="5.80",
        finger_cpu_gpu="0.001",
        tcp_ms4_cpu="7.8",
        tcp_cpu_gpu="0.63",
    ),  # fmt: skip
    ("panda", "S2"): dict(
        track_ms4="0.310",
        track_cpu="0.295",
        track_gpu="0.295",
        arm_ms4_cpu="0.0151",
        arm_ms4_gpu="0.0151",
        arm_cpu_gpu="1.1e-4",
        finger_ms4_cpu="4.46",
        finger_cpu_gpu="0.004",
        tcp_ms4_cpu="3.6",
        tcp_cpu_gpu="0.13",
    ),  # fmt: skip
    ("panda", "S3"): dict(
        track_ms4="1.186",
        track_cpu="1.180",
        track_gpu="1.180",
        arm_ms4_cpu="0.1618",
        arm_ms4_gpu="0.1618",
        arm_cpu_gpu="2.9e-3",
        finger_ms4_cpu="1.85",
        finger_cpu_gpu="0.011",
        tcp_ms4_cpu="73.6",
        tcp_cpu_gpu="2.75",
    ),  # fmt: skip
    ("panda", "S4"): dict(
        track_ms4="0.123",
        track_cpu="0.126",
        track_gpu="0.126",
        arm_ms4_cpu="0.0053",
        arm_ms4_gpu="0.0052",
        arm_cpu_gpu="1.2e-4",
        finger_ms4_cpu="2.44",
        finger_cpu_gpu="0.002",
        tcp_ms4_cpu="4.2",
        tcp_cpu_gpu="0.13",
    ),  # fmt: skip
    ("xarm6_nogripper", "S1"): dict(
        track_ms4="0.266",
        track_cpu="0.250",
        track_gpu="0.250",
        arm_ms4_cpu="0.0210",
        arm_ms4_gpu="0.0210",
        arm_cpu_gpu="< 1e-5",
        tcp_ms4_cpu="7.9",
        tcp_cpu_gpu="0.00",
    ),  # fmt: skip
    ("xarm6_nogripper", "S4"): dict(
        track_ms4="0.056",
        track_cpu="0.058",
        track_gpu="0.058",
        arm_ms4_cpu="0.0019",
        arm_ms4_gpu="0.0019",
        arm_cpu_gpu="< 1e-5",
        tcp_ms4_cpu="0.8",
        tcp_cpu_gpu="0.00",
    ),  # fmt: skip
    ("so100", "S1"): dict(
        track_ms4="0.264",
        track_cpu="0.255",
        track_gpu="0.255",
        arm_ms4_cpu="0.0110",
        arm_ms4_gpu="0.0110",
        arm_cpu_gpu="< 1e-5",
        tcp_ms4_cpu="3.1",
        tcp_cpu_gpu="0.00",
    ),  # fmt: skip
    ("so100", "S4"): dict(
        track_ms4="0.277",
        track_cpu="0.267",
        track_gpu="0.267",
        arm_ms4_cpu="0.0118",
        arm_ms4_gpu="0.0118",
        arm_cpu_gpu="1e-5",
        tcp_ms4_cpu="1.2",
        tcp_cpu_gpu="0.00",
    ),  # fmt: skip
}
# M1 report 3.3, the text below the table.
M1_SPREAD = {"ms4": "6.0e-7", "gpu": "8.3e-7"}
"""Largest difference between the 16 worlds of one engine, over every sequence."""
M1_RMS_PANDA_S3 = {"ms4": "0.121", "cpu": "0.113"}
"""RMS tracking error over all arm joints and steps, Panda S3."""
M1_RMS_RELATIVE = "< 7"
"""Largest relative difference (%) of the RMS tracking error, MS4 against PhysX CPU,
over every sequence ("MS4 and PhysX within 7 %")."""
M1_STEP = {
    ("panda", "ms4"): {"overshoot_pct": "8.5", "settle_s": "0.83"},
    ("panda", "cpu"): {"overshoot_pct": "1.8", "settle_s": "0.60"},
}
"""S1 step response: largest overshoot (% of the step) and settling time to 1e-3."""
M1_STEP_SMALL = "0.02"
"""xArm6 and SO100: overshoot at most 0.02 % in every engine."""
# Cause A, evidence 1, and the remaining Panda S1 and S3 values: arm difference MS4-CPU
# with both force limits at 1e6.
M1_NO_FORCE_LIMIT = {
    ("xarm6_nogripper", "S1"): "0.0048",
    ("so100", "S1"): "0.0025",
    ("so100", "S4"): "0.0029",
    ("panda", "S2"): "0.0049",
    ("panda", "S1"): "0.0145",
    ("panda", "S3"): "0.0349",
}
# D5: largest change of MS4's trajectory with the URDF's passive damping set to 0.
M1_ZERO_DAMPING = {"panda": "1.1e-4", "so100": "1.1e-4", "xarm6_nogripper": "2.7e-3"}


@dataclass
class Run:
    """World 0 of one replay, and the spread over its worlds."""

    qpos: Array
    tcp: Array
    spread: float


def tracking_scene(uid: str) -> SceneSpec:
    """Empty scene with the robot raised 0.5 m at its rest keyframe, as M1."""
    return SceneSpec(name=f"track_{uid}", robot=uid, ground=True)


def sequence_path(context: Context, uid: str, seq: str) -> Path:
    """M1's sequence file (actions, rest, joint_targets), stored as an input."""
    return context.reference_dir / "tracking" / f"seq_{uid}_{seq}.npz"


@contextlib.contextmanager
def variant_patches(variant: str) -> Generator[None]:
    """M1's variants, patched for the duration of one MS4 run.

    ``no_force_limit``: drive force limit 1e6 instead of the robot's, so no drive
    saturates. ``zero_damping``: the URDF's passive joint damping set to 0 (design D5).
    """
    from mani_skill.agents.base_agent import BaseAgent
    from mani_skill.agents.controllers import pd_joint_pos as pd
    from mani_skill.sim.core.builders.records import (
        FixedJointRecord,
        UndefinedJointRecord,
    )

    saved: list[tuple[Any, str, Any]] = []

    def patch(owner: Any, name: str, value: Any) -> None:
        saved.append((owner, name, getattr(owner, name)))
        setattr(owner, name, value)

    if variant == "no_force_limit":
        records = pd.PDJointPosControllerConfig.drive_records
        set_drive = pd.PDJointPosController.set_drive_property

        def drive_records(self: Any) -> Any:
            return records(dataclasses.replace(self, force_limit=NO_LIMIT))

        def set_drive_property(self: Any) -> None:
            config = self.config
            self.config = dataclasses.replace(config, force_limit=NO_LIMIT)
            try:
                set_drive(self)
            finally:
                self.config = config

        patch(pd.PDJointPosControllerConfig, "drive_records", drive_records)
        patch(pd.PDJointPosController, "set_drive_property", set_drive_property)
    elif variant == "zero_damping":
        set_drives = BaseAgent._set_drives  # pyright: ignore[reportPrivateUsage]

        def patched(self: Any, builder: Any) -> None:
            set_drives(self, builder)
            for link in builder.link_builders:
                record = link.joint_record
                if not isinstance(record, (FixedJointRecord, UndefinedJointRecord)):
                    link.set_joint_properties(dataclasses.replace(record, damping=0.0))

        patch(BaseAgent, "_set_drives", patched)
    elif variant != "default":
        raise ValueError(variant)
    try:
        yield
    finally:
        for owner, name, value in reversed(saved):
            setattr(owner, name, value)


def run_ms4(
    context: Context,
    uid: str,
    seq: str,
    device: str,
    variant: str = "default",
    worlds: int = GPU_WORLDS,
) -> Run:
    """Replay a sequence in MS4: ``worlds`` worlds on the GPU, 1 on the CPU."""
    actions = np.load(sequence_path(context, uid, seq))["actions"]
    num_envs = worlds if device == "cuda" else 1
    with variant_patches(variant):
        env = ParityEnv(
            tracking_scene(uid),
            num_envs=num_envs,
            device=device,
            control_mode="pd_joint_pos",
        )
        try:
            env.reset()
            agent: Any = env.agent
            robot = agent.robot

            def tcp() -> Array:
                if uid == "so100":
                    return agent.tcp_pose.numpy()[:, :3]
                return robot.find_link_by_name(TCP_LINK[uid]).pose.numpy()[:, :3]

            qpos: list[Array] = [robot.get_qpos().numpy().copy()]
            tcps: list[Array] = [tcp().copy()]
            for action in actions:
                env.step(np.tile(action, (num_envs, 1)))
                qpos.append(robot.get_qpos().numpy().copy())
                tcps.append(tcp().copy())
        finally:
            env.close()
    q = np.stack(qpos).astype(np.float64)
    return Run(
        qpos=q[:, 0],
        tcp=np.stack(tcps)[:, 0].astype(np.float64),
        spread=float(np.abs(q - q[:, :1]).max()),
    )


def run_ms3(
    context: Context, uid: str, seq: str, backend: str, variant: str = "default"
) -> Run:
    """ManiSkill 3's replay: 1 world on the CPU, 16 on the GPU; stored or live."""
    gpu = backend == "physx_cuda"
    spec = tracking_scene(uid).to_json()
    spec["run"] = {
        "backend": backend,
        "num_envs": GPU_WORLDS if gpu else 1,
        "control_mode": "pd_joint_pos",
        "variant": variant,
    }
    spec["task"] = {"sequence": str(sequence_path(context, uid, seq))}
    prefix = ("nfl_" if variant == "no_force_limit" else "") + ("gpu" if gpu else "cpu")
    path = ms3_result(
        context,
        "tracking",
        spec,
        f"tracking/{prefix}_{uid}_{seq}.npz",
        f"ManiSkill 3 PhysX {'GPU, 16 worlds' if gpu else 'CPU'} replay of M1's "
        f"{uid} {seq} ({variant}): world 0 qpos and TCP, spread over the worlds",
    )
    data = np.load(path)
    return Run(
        qpos=data["qpos"].astype(np.float64),
        tcp=data["tcp"].astype(np.float64),
        spread=float(data["qpos_spread"].max()),
    )


# ---------------------------------------------------------------------------------- #
# M1's metrics (ms4-work/scripts/m1_compare.py)
# ---------------------------------------------------------------------------------- #
def _arm(uid: str, dof: int) -> list[int]:
    return [j for j in range(dof) if j not in FINGERS.get(uid, ())]


def metrics(uid: str, runs: dict[str, Run], targets: Array) -> dict[str, float]:
    """M1's numbers for one robot and sequence: tracking error, differences between
    engines (arm in rad, fingers and TCP in mm), and the RMS tracking error over all arm
    joints and steps together (the RMS the M1 report quotes)."""
    dof = targets.shape[1]
    arm = _arm(uid, dof)
    fingers = list(FINGERS.get(uid, ()))
    out: dict[str, float] = {}
    for engine, run in runs.items():
        error = np.abs(run.qpos[1:] - targets)
        out[f"track_{engine}"] = float(error[:, arm].max())
        out[f"rms_{engine}"] = float(np.sqrt((error[:, arm] ** 2).mean()))
    for a, b in (("ms4", "cpu"), ("ms4", "gpu"), ("cpu", "gpu"), ("ms4_cpu", "ms4")):
        if a not in runs or b not in runs:
            continue
        diff = np.abs(runs[a].qpos - runs[b].qpos)
        out[f"arm_{a}_{b}"] = float(diff[:, arm].max())
        if fingers:
            out[f"finger_{a}_{b}"] = float(diff[:, fingers].max()) * 1000
        tcp = np.linalg.norm(runs[a].tcp - runs[b].tcp, axis=1)
        out[f"tcp_{a}_{b}"] = float(tcp.max()) * 1000
    return out


def step_response(run: Run, targets: Array) -> tuple[float, float]:
    """S1: largest overshoot in % of the step, and longest settling time (s) to an
    error below 1e-3, over the stepped joints (M1's definition)."""
    delta = targets[STEP_INDEX] - targets[STEP_INDEX - 1]
    overshoot: list[float] = []
    settle: list[float] = []
    for j in range(targets.shape[1]):
        if abs(delta[j]) < 1e-9:
            continue
        after = run.qpos[STEP_INDEX + 1 :, j] - targets[STEP_INDEX:, j]
        overshoot.append(
            100 * max(0.0, float((after * np.sign(delta[j])).max())) / abs(delta[j])
        )
        bad = np.flatnonzero(np.abs(after) > 1e-3)
        if len(bad) and bad[-1] == len(after) - 1:
            settle.append(float("nan"))
        else:
            settle.append(0.0 if not len(bad) else (bad[-1] + 1) / 60)
    return max(overshoot), max(settle)


# ---------------------------------------------------------------------------------- #
# The report section
# ---------------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Known:
    """A number of M1 report 3.3 that is not reproduced at its printed digits, why, and
    what holds instead.

    ``pinned``: the number is deterministic, so it must differ every time (a test fails
    if it ever matches). Otherwise it may or may not match from run to run.
    """

    reason: str
    holds: str
    """The number as it should have been printed, or the bound the report states."""
    pinned: bool
    full_only: bool = False
    """Computed only by the full suite."""


KNOWN: dict[str, Known] = {
    "SO100 S4 arm_cpu_gpu": Known(
        reason="M1 report printed 1e-5 for 5.13e-6, the value of M1's own comparison "
        "(ms4-work/results/m1_compare.md, joint grip). The stored PhysX references are "
        "bitwise M1's.",
        holds="5.13e-6",
        pinned=True,
    ),
    "RMS MS4 against CPU, % (max)": Known(
        reason="M1 report says the RMS tracking errors of MS4 and PhysX differ by less "
        "than 7 % and quotes Panda S3 (6.93 %); M1's own data give 7.20 % for xArm6 S1.",
        holds="7.20",
        pinned=True,
    ),
    "SO100 zero passive damping change": Known(
        reason="M1 report gives one bound for Panda and SO100, <= 1.1e-4; SO100's own "
        "value in M1's data is 3.9e-17: SO100's URDF has no joint damping (layer 1 "
        "finds no urdf-passive-damping for it), so setting it to 0 changes nothing.",
        holds="≤ 1.1e-4",
        pinned=True,
        full_only=True,
    ),
}

RECORDED: dict[str, str] = {
    "spread over 16 worlds ms4": "MS4 on the GPU does not reproduce its own runs bit "
    "for bit, and the worlds of one run differ by the order of float atomic sums "
    "(layer 4). This spread changes from run to run in float32 steps of 1.19e-7 at "
    "q ~ 1: 4.77e-7 and 5.96e-7 in two runs of Panda S3 while checking the port, "
    "7.15e-7 in a full run with another job on the GPU. As design 3.3 has it for what "
    "cannot be reproduced bit for bit, it is recorded next to M1's number, not compared.",
}
"""Numbers shown next to M1's but not compared, with the reason."""


@dataclass
class Comparison:
    """A recomputed number next to M1's printed one."""

    name: str
    value: float
    printed: str

    @property
    def same(self) -> bool:
        return same_as_printed(self.value, self.printed)

    @property
    def known(self) -> Known | None:
        return KNOWN.get(self.name)

    @property
    def recorded(self) -> bool:
        """Shown, not compared (``RECORDED``)."""
        return self.name in RECORDED

    @property
    def explained(self) -> bool:
        """Differs from the report, for a known reason, and what holds instead holds."""
        known = self.known
        return (
            not self.same
            and known is not None
            and same_as_printed(self.value, known.holds)
        )


def compare_with_m1(context: Context, full: bool) -> tuple[list[Comparison], str]:
    """Rerun what M1 report 3.3 states and pair every number with M1's.

    Args:
        context: Report options.
        full: Also rerun the no-force-limit and zero-damping variants.

    Returns:
        The comparisons, and Markdown tables of everything computed.
    """
    comparisons: list[Comparison] = []
    lines: list[str] = []
    spread = {"ms4": 0.0, "gpu": 0.0}
    ms4_cpu_gpu = 0.0
    small_step = 0.0
    rms_relative = 0.0
    rms_relative_at = ""
    zero_damping: dict[str, float] = {}
    table = [
        "| Robot, sequence | Track max MS4 / CPU / GPU (rad) | MS4-CPU | MS4-GPU | "
        "CPU-GPU | Fingers MS4-CPU / CPU-GPU (mm) | TCP MS4-CPU / CPU-GPU (mm) | "
        "MS4 CPU-GPU (rad) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for uid, seqs in SEQUENCES.items():
        for seq in seqs:
            targets = np.load(sequence_path(context, uid, seq))["joint_targets"]
            runs = {
                "ms4": run_ms4(context, uid, seq, "cuda"),
                "ms4_cpu": run_ms4(context, uid, seq, "cpu"),
                "cpu": run_ms3(context, uid, seq, "physx_cpu"),
                "gpu": run_ms3(context, uid, seq, "physx_cuda"),
            }
            m = metrics(uid, runs, targets)
            spread["ms4"] = max(spread["ms4"], runs["ms4"].spread)
            spread["gpu"] = max(spread["gpu"], runs["gpu"].spread)
            ms4_cpu_gpu = max(ms4_cpu_gpu, m["arm_ms4_cpu_ms4"])
            key = f"{LABEL[uid]} {seq}"
            relative = 100 * abs(m["rms_ms4"] / m["rms_cpu"] - 1)
            if relative > rms_relative:
                rms_relative, rms_relative_at = relative, key
            for name, printed in M1_TABLE[(uid, seq)].items():
                comparisons.append(Comparison(f"{key} {name}", m[name], printed))
            fingers = (
                f"{m['finger_ms4_cpu']:.2f} / {m['finger_cpu_gpu']:.3f}"
                if "finger_ms4_cpu" in m
                else "-"
            )
            table.append(
                f"| {key} | {m['track_ms4']:.3f} / {m['track_cpu']:.3f} / "
                f"{m['track_gpu']:.3f} | {m['arm_ms4_cpu']:.4f} | "
                f"{m['arm_ms4_gpu']:.4f} | {m['arm_cpu_gpu']:.1e} | {fingers} | "
                f"{m['tcp_ms4_cpu']:.1f} / {m['tcp_cpu_gpu']:.2f} | "
                f"{m['arm_ms4_cpu_ms4']:.1e} |"
            )
            if (uid, seq) == ("panda", "S3"):
                for engine, printed in M1_RMS_PANDA_S3.items():
                    comparisons.append(
                        Comparison(f"{key} RMS {engine}", m[f"rms_{engine}"], printed)
                    )
            if seq == "S1":
                for engine in ("ms4", "cpu", "gpu"):
                    overshoot, settle = step_response(runs[engine], targets)
                    expected = M1_STEP.get((uid, "cpu" if engine == "gpu" else engine))
                    if uid != "panda":
                        small_step = max(small_step, overshoot)
                    elif expected is not None and engine != "gpu":
                        comparisons.append(
                            Comparison(
                                f"{key} step overshoot % {engine}",
                                overshoot,
                                expected["overshoot_pct"],
                            )
                        )
                        comparisons.append(
                            Comparison(
                                f"{key} step settling s {engine}",
                                settle,
                                expected["settle_s"],
                            )
                        )
            if full and (uid, seq) in M1_NO_FORCE_LIMIT:
                nfl = {
                    "ms4": run_ms4(context, uid, seq, "cuda", "no_force_limit"),
                    "cpu": run_ms3(context, uid, seq, "physx_cpu", "no_force_limit"),
                    "gpu": run_ms3(context, uid, seq, "physx_cuda", "no_force_limit"),
                }
                n = metrics(uid, nfl, targets)
                comparisons.append(
                    Comparison(
                        f"{key} no force limit arm MS4-CPU",
                        n["arm_ms4_cpu"],
                        M1_NO_FORCE_LIMIT[(uid, seq)],
                    )
                )
            if full:
                zd = run_ms4(context, uid, seq, "cuda", "zero_damping")
                change = float(
                    np.abs(zd.qpos - runs["ms4"].qpos)[
                        :, _arm(uid, targets.shape[1])
                    ].max()
                )
                zero_damping[uid] = max(zero_damping.get(uid, 0.0), change)
    for engine, printed in M1_SPREAD.items():
        comparisons.append(
            Comparison(f"spread over 16 worlds {engine}", spread[engine], printed)
        )
    comparisons.append(
        Comparison("xArm6, SO100 S1 step overshoot % (max)", small_step, M1_STEP_SMALL)
    )
    comparisons.append(
        Comparison("RMS MS4 against CPU, % (max)", rms_relative, M1_RMS_RELATIVE)
    )
    for uid, value in zero_damping.items():
        comparisons.append(
            Comparison(
                f"{LABEL[uid]} zero passive damping change", value, M1_ZERO_DAMPING[uid]
            )
        )
    lines += [
        "Recomputed table of M1 report 3.3 (world 0; arm columns are the largest "
        "joint value; the last column compares MS4 on the CPU with MS4 on the GPU, "
        "which M1 did not run):",
        "",
        *table,
        "",
        f"Largest MS4 CPU-GPU arm difference: {ms4_cpu_gpu:.2e} rad. Largest "
        f"relative difference of the RMS tracking error, MS4 against PhysX CPU: "
        f"{rms_relative:.2f} % ({rms_relative_at}).",
        "",
    ]
    return comparisons, "\n".join(lines)


def compare_world_counts(context: Context) -> tuple[list[str], list[str], list[Metric]]:
    """Design 2.5: the MS4 GPU with EXTRA_WORLDS worlds against the MS4 CPU, every
    sequence; world 0's largest arm (rad) and finger (m) difference over the run.
    Return the table, violations and per-sequence measurements."""
    from benchmarks.report import Metric

    scores: list[Metric] = []
    flag = TRACKING_FLAG
    lines = [
        f"MS4 GPU with {' and '.join(map(str, EXTRA_WORLDS))} worlds against the MS4 "
        f"CPU (world 0; tolerance: arm {flag['revolute'].value:g} rad, fingers "
        f"{1000 * flag['prismatic'].value:g} mm, {flag['revolute'].basis}):",
        "",
        "| Robot, sequence | Worlds | Arm (rad) | Fingers (mm) | Spread over the "
        "worlds (rad or m) |",
        "|---|---|---|---|---|",
    ]
    over: list[str] = []
    for uid, seqs in SEQUENCES.items():
        for seq in seqs:
            cpu = run_ms4(context, uid, seq, "cpu")
            dof = cpu.qpos.shape[1]
            fingers = list(FINGERS.get(uid, ()))
            for worlds in EXTRA_WORLDS:
                gpu = run_ms4(context, uid, seq, "cuda", worlds=worlds)
                diff = np.abs(gpu.qpos - cpu.qpos)
                arm = float(diff[:, _arm(uid, dof)].max())
                finger = float(diff[:, fingers].max()) if fingers else 0.0
                key = f"{LABEL[uid]} {seq}"
                case = f"{key} {worlds} worlds"
                scores.append(
                    Metric(case, "arm", "rad", arm, flag["revolute"].value, "max")
                )
                if fingers:
                    scores.append(
                        Metric(
                            case, "fingers", "m", finger, flag["prismatic"].value, "max"
                        )
                    )
                lines.append(
                    f"| {key} | {worlds} | {arm:.2e} | "
                    f"{f'{1000 * finger:.3f}' if fingers else '-'} | {gpu.spread:.2e} |"
                )
                if arm > flag["revolute"].value or finger > flag["prismatic"].value:
                    over.append(f"{key} {worlds} worlds")
    return lines, over, scores


def run(context: Context) -> Section:
    from benchmarks.report import Check, Metric, Section

    comparisons, tables = compare_with_m1(context, context.suite == "full")
    compared = [c for c in comparisons if not c.recorded]
    same = [c for c in compared if c.same]
    differ = [c for c in compared if not c.same]
    unexplained = [c for c in differ if not c.explained]
    detail = f"{len(same)} of {len(compared)} the same at the printed digits"
    if differ:
        detail += f"; {len(differ) - len(unexplained)} differ for a known reason"
    if len(compared) < len(comparisons):
        detail += f"; {len(comparisons) - len(compared)} recorded only"
    check = Check(
        name="M1 report 3.3 numbers",
        metrics=[
            m
            for c in compared
            for m in table_scores(c.name, float(c.value), c.printed, c.same)
        ],
        status="pass" if not differ else "exceeds",
        detail=detail,
        explained_by="" if unexplained else "M1 tracking known differences",
    )
    lines = [
        __doc__.strip() if __doc__ else "",
        "",
        tables,
        "| Number | M1 report | Now | Same at M1's digits |",
        "|---|---|---|---|",
        *(
            f"| {c.name} | {c.printed} | {printed_like(c.value, c.printed)} "
            f"({c.value:.6g}) | "
            f"{'recorded' if c.recorded else 'yes' if c.same else 'no'} |"
            for c in comparisons
        ),
        "",
        "Known differences (a number in this list may also match in a given run "
        "unless it is pinned):",
        "",
        *(
            f"- {name} ({'pinned' if k.pinned else 'varies from run to run'}): "
            f"{k.reason} Holds instead: {k.holds}."
            for name, k in KNOWN.items()
        ),
        "",
        "Recorded, not compared:",
        "",
        *(f"- {name}: {reason}" for name, reason in RECORDED.items()),
        "",
    ]
    if unexplained:
        lines += [
            "Not explained:",
            "",
            *(f"- {c.name}: M1 {c.printed}, now {c.value:.6g}" for c in unexplained),
            "",
        ]
    checks = [check]
    for metric, kind, scale, unit in (
        ("arm_ms4_cpu", "revolute", 1.0, "rad"),
        ("finger_ms4_cpu", "prismatic", 1000.0, "mm"),
    ):
        limit = TRACKING_FLAG[kind].value * scale
        relevant = [c for c in comparisons if c.name.endswith(f" {metric}")]
        missed = [
            c.name.removesuffix(f" {metric}")
            for c in relevant
            if not np.isfinite(c.value) or c.value > limit
        ]
        checks.append(
            Check(
                f"MS4 vs PhysX CPU, {kind} trajectory",
                "exceeds" if missed else "pass",
                f"{len(missed)} of {len(relevant)} sequences exceed {limit:g} {unit}"
                + (": " + ", ".join(missed) if missed else ""),
                metrics=[
                    Metric(
                        c.name.removesuffix(f" {metric}"),
                        kind,
                        unit,
                        float(c.value),
                        limit,
                        "max",
                    )
                    for c in relevant
                ],
            )
        )
    if context.suite == "full":
        world_lines, over, scores = compare_world_counts(context)
        lines += ["", *world_lines, ""]
        checks.append(
            Check(
                name="MS4 GPU 1 and 1024 worlds against MS4 CPU",
                status="exceeds" if over else "pass",
                detail="; ".join(over) if over else "every sequence within tolerance",
                metrics=scores,
            )
        )
    return Section(
        title="M1 three-way tracking", checks=checks, markdown="\n".join(lines)
    )
