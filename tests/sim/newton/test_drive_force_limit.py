# Pins down how the drive force limit acts in every drive mode of the Newton backend.

from typing import Any, cast

import numpy as np
import pytest
import warp as wp

from mani_skill.envs.scene import ManiSkillScene
from mani_skill.sim.core.builders.records import (
    DriveMode,
    DriveRecord,
    PrismaticJointRecord,
)
from mani_skill.sim.core.entities.articulation import Articulation
from mani_skill.sim.core.pose import Pose
from mani_skill.sim.newton.sim import NewtonSim, NewtonSimConfig

MASS = 1.0
STIFFNESS, DAMPING, FORCE_LIMIT = 1e4, 1e2, 5.0
"""The PD force asked for is far above the limit, so the limit always clamps it."""
POSITION_TARGET = 1.0
STEPS = 6
"""Control steps measured: 0.1 s at 60 Hz, 24 physics steps at 240 Hz."""

CASES: list[tuple[DriveMode, float]] = [
    ("position", 0.0),
    # The damping part opposes the stiffness part once the slider moves.
    ("position_velocity", 0.0),
    # Both parts push forward and each alone exceeds the limit: clamping each MuJoCo
    # actuator on its own would give twice the limit, clamping their sum gives the limit.
    ("position_velocity", 10.0),
    ("velocity", 10.0),
]


def _build_slider(
    mode: DriveMode, num_envs: int, device: str | None
) -> tuple[NewtonSim, Articulation]:
    """Build a 1 kg slider on a horizontal prismatic joint driven in the given mode."""
    sim = NewtonSim(
        num_envs=num_envs, cfg=NewtonSimConfig(spacing=0.0), physics_device=device
    )
    scene = ManiSkillScene(physics_sim=sim, render_sim=sim)
    builder = scene.create_articulation_builder()
    base = builder.create_link_builder()
    base.set_name("base").add_box_collision(half_size=(0.05, 0.05, 0.05))
    slider = builder.create_link_builder(base)
    slider.set_name("slider").set_mass_and_inertia(MASS, inertia=(1e-2, 1e-2, 1e-2))
    slider.set_joint_properties(
        PrismaticJointRecord(
            name="slide",
            limits=(-100.0, 100.0),
            drive=DriveRecord(
                mode=mode,
                stiffness=STIFFNESS,
                damping=DAMPING,
                force_limit=FORCE_LIMIT,
            ),
        )
    )
    builder.set_initial_pose(Pose([0.0, 0.0, 1.0]))
    articulation = builder.build("slider_rig", fix_root_link=True)
    sim.compile_physical_scene()
    return sim, articulation


def _run(
    mode: DriveMode,
    velocity_target: float,
    num_envs: int,
    device: str | None,
    force_limit: float | None = None,
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any], float]:
    """Drive the slider and return its velocity, joint actuator force, actuator forces
    and the force limit that applies."""
    sim, slider = _build_slider(mode, num_envs, device)
    limit = FORCE_LIMIT
    if force_limit is not None:
        slider.active_joints[0].set_drive_properties(
            STIFFNESS, DAMPING, force_limit=force_limit
        )
        limit = force_limit
    slider.set_joint_drive_targets(
        np.full((num_envs, 1), POSITION_TARGET, dtype=np.float32)
    )
    if mode != "position":
        slider.set_joint_drive_velocity_targets(
            np.full((num_envs, 1), velocity_target, dtype=np.float32)
        )
    for _ in range(STEPS):
        sim.control_step()
    velocity = cast(np.ndarray[Any, Any], slider.qvel.numpy())[:, 0]
    data: Any = cast(Any, sim)._solver.mjw_data
    joint_force = cast(np.ndarray[Any, Any], data.qfrc_actuator.numpy())
    actuator_force = cast(np.ndarray[Any, Any], data.actuator_force.numpy())
    sim.close()
    return velocity, joint_force, actuator_force, limit


def _check(
    mode: DriveMode,
    velocity_target: float,
    num_envs: int,
    device: str | None,
    force_limit: float | None = None,
) -> None:
    velocity, joint_force, actuator_force, limit = _run(
        mode, velocity_target, num_envs, device, force_limit
    )
    # The limit clamps the sum of the drive's MuJoCo actuators on the joint.
    assert joint_force.shape == (num_envs, 1)
    np.testing.assert_allclose(joint_force, limit, rtol=1e-6)
    if (mode, velocity_target) == ("position_velocity", 10.0):
        assert np.all(actuator_force > limit)
    # The slider accelerates at limit / (m + dt * kd), not limit / m: MuJoCo's
    # implicitfast integrator keeps the drive damping in its implicit step even while
    # the joint-level limit clamps the force (it only drops the damping of an actuator
    # clamped by its own force range). With m = 1 kg, kd = 100 and dt = 1/240 s the
    # acceleration is 70.6 % of limit / m.
    duration = STEPS / 60.0
    dt = 1.0 / 240.0
    expected = limit / (MASS + dt * DAMPING) * duration
    np.testing.assert_allclose(velocity, expected, rtol=1e-4)


@pytest.mark.parametrize(("mode", "velocity_target"), CASES)
def test_force_limit_clamps_the_sum_of_the_drive_forces(
    mode: DriveMode, velocity_target: float
) -> None:
    _check(mode, velocity_target, 1, None)


def test_force_limit_set_after_compiling_applies() -> None:
    _check("position_velocity", 10.0, 1, None, force_limit=3.0)


@pytest.mark.gpu_sim
@pytest.mark.parametrize(("mode", "velocity_target"), CASES)
def test_force_limit_clamps_the_sum_of_the_drive_forces_1024(
    mode: DriveMode, velocity_target: float
) -> None:
    if not wp.is_cuda_available():
        pytest.skip("CUDA is not available")
    _check(mode, velocity_target, 1024, "cuda:0")
