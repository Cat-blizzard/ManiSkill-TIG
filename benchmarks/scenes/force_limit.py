"""The force limit rig of M1 report 3.5: a 1 kg slider on a prismatic joint, without
gravity along its axis, driven towards 1 m with kp 1e4, kd 1e2 and a 5 N force limit.
The effective drive force is F_eff = m * v(0.1 s) / 0.1 s."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, cast

import numpy as np

from benchmarks.scenes.env import SceneSpec
from mani_skill.envs.scene import ManiSkillScene
from mani_skill.sim.core.builders.articulation import ArticulationBuilder
from mani_skill.sim.core.builders.records import DriveRecord, PrismaticJointRecord
from mani_skill.sim.core.pose import Pose
from mani_skill.sim.newton.sim import NewtonSim, NewtonSimConfig

MASS = 1.0
KP = 1e4
KD = 1e2
FORCE_LIMIT = 5.0
TARGET = 1.0
STEPS = 6
"""Control steps at 60 Hz: 0.1 s."""

DriveMode = Literal["position", "velocity", "position_velocity"]


@dataclass(frozen=True)
class Case:
    """One drive configuration. ManiSkill 3 has one drive mode, so a velocity drive is
    stiffness 0 there (``ms3_kp``)."""

    name: str
    mode: DriveMode
    v_target: float
    force_limit: float = FORCE_LIMIT
    ms3_kp: float = KP


CASES = (
    Case("a position", "position", 0.0),
    Case("b position_velocity v*=0", "position_velocity", 0.0),
    Case("c position_velocity v*=10", "position_velocity", 10.0),
    Case("d velocity v*=10", "velocity", 10.0, ms3_kp=0.0),
    Case("c' limit 3 N", "position_velocity", 10.0, force_limit=3.0),
)


def slider_rig(builder: ArticulationBuilder, mode: DriveMode = "position") -> None:
    """Fill ``builder`` with the rig: a fixed base box and the slider."""
    base = builder.create_link_builder()
    base.set_name("base").add_box_collision(half_size=(0.05, 0.05, 0.05))
    slider = builder.create_link_builder(base)
    slider.set_name("slider").set_mass_and_inertia(MASS, inertia=(1e-2, 1e-2, 1e-2))
    slider.set_joint_properties(
        PrismaticJointRecord(
            name="slide",
            limits=(-100.0, 100.0),
            drive=DriveRecord(
                mode=mode, stiffness=KP, damping=KD, force_limit=FORCE_LIMIT
            ),
        )
    )
    builder.set_initial_pose(Pose((0.0, 0.0, 1.0)))
    builder.set_name("slider_rig")


def _rig_for_export(
    new: Callable[[], ArticulationBuilder],
) -> list[ArticulationBuilder]:
    builder = new()
    slider_rig(builder)
    return [builder]


def rig_scene() -> SceneSpec:
    """The rig as a scene for the ManiSkill 3 side (drives are set per case there)."""
    return SceneSpec(name="force_limit", ground=False, articulations=_rig_for_export)


def ms3_cases() -> list[dict[str, Any]]:
    """The cases as ``benchmarks/ms3/run.py force_limit`` takes them."""
    return [
        {
            "name": case.name,
            "kp": case.ms3_kp,
            "kd": KD,
            "force_limit": case.force_limit,
            "target": TARGET,
            "v_target": case.v_target,
        }
        for case in CASES
    ]


def run_ms4(
    case: Case, num_envs: int, device: str | None
) -> tuple[float, float, float]:
    """Run one case in MS4 (as M1's script did).

    Returns:
        The smallest and largest F_eff over the worlds, and the actuator force MuJoCo
        applies on the joint in world 0 at the last step.
    """
    sim = NewtonSim(
        num_envs=num_envs, cfg=NewtonSimConfig(spacing=0.0), physics_device=device
    )
    scene = ManiSkillScene(physics_sim=sim, render_sim=sim)
    builder = scene.create_articulation_builder()
    slider_rig(builder, case.mode)
    articulation = builder.build("slider_rig", fix_root_link=True)
    sim.compile_physical_scene()
    joint = articulation.active_joints[0]
    if case.force_limit != FORCE_LIMIT:
        joint.set_drive_properties(KP, KD, force_limit=case.force_limit)
    articulation.set_joint_drive_targets(np.full((num_envs, 1), TARGET, np.float32))
    if case.mode != "position":
        articulation.set_joint_drive_velocity_targets(
            np.full((num_envs, 1), case.v_target, np.float32)
        )
    for _ in range(STEPS):
        sim.control_step()
    seconds = STEPS / sim.cfg.control_freq
    velocity = cast(Any, articulation.get_qvel()).numpy()[:, 0].astype(np.float64)
    data: Any = sim._solver.mjw_data  # pyright: ignore[reportPrivateUsage]
    joint_force = float(data.qfrc_actuator.numpy()[0][0])
    sim.close()
    force = MASS * velocity / seconds
    return float(force.min()), float(force.max()), joint_force
