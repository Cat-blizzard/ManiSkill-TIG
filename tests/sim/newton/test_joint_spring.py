# Verifies that passive joint springs reach MuJoCo as jnt_stiffness and qpos_spring, for
# single-axis joints and for the axes of a multi-axis joint, that joints without a spring
# get none, and that a spring settles its joint at the rest position.

import math
from typing import Any, cast

import newton
import numpy as np
import pytest

from mani_skill.envs.scene import ManiSkillScene
from mani_skill.sim.core.builders.records import (
    JointAxisRecord,
    MultiAxisJointRecord,
    PoseRecord,
    PrismaticJointRecord,
    RevoluteJointRecord,
)
from mani_skill.sim.core.entities.articulation import Articulation
from mani_skill.sim.newton.builders.mujoco_attributes import register_mujoco_attributes
from mani_skill.sim.newton.sim import NewtonSim, NewtonSimConfig

SETTLE_TOLERANCE = 1e-3
"""Distance [rad] from the rest position after 5 s; the slowest mode of the settling
joint decays with a 0.45 s time constant, which leaves about 1e-5 rad."""


def _make_sim() -> tuple[NewtonSim, ManiSkillScene]:
    sim = NewtonSim(num_envs=1, cfg=NewtonSimConfig(spacing=0.0), physics_device="cpu")
    return sim, ManiSkillScene(physics_sim=sim, render_sim=sim)


def _build(scene: ManiSkillScene) -> Articulation:
    """Base -> hinge (spring) -> slide (spring) -> multi-axis (springs) -> plain hinge."""
    builder = scene.create_articulation_builder()
    base = builder.create_link_builder()
    base.set_name("base").set_mass_and_inertia(1.0, inertia=(0.1, 0.1, 0.1))
    records = [
        RevoluteJointRecord(
            name="hinge",
            limits=(-1.0, 1.0),
            spring_stiffness=3.0,
            spring_rest=0.4,
        ),
        PrismaticJointRecord(
            name="slide",
            limits=(-0.5, 0.5),
            pose_in_parent=PoseRecord(position=(0.0, 0.0, -0.2)),
            spring_stiffness=5.0,
            spring_rest=-0.1,
        ),
        MultiAxisJointRecord(
            name="d6",
            pose_in_parent=PoseRecord(position=(0.0, 0.0, -0.2)),
            axes=(
                JointAxisRecord(
                    name="d6_y",
                    kind="revolute",
                    axis=(0.0, 1.0, 0.0),
                    spring_stiffness=7.0,
                    spring_rest=-0.3,
                ),
                JointAxisRecord(name="d6_z", kind="revolute", axis=(0.0, 0.0, 1.0)),
            ),
        ),
        RevoluteJointRecord(
            name="plain",
            limits=(-1.0, 1.0),
            pose_in_parent=PoseRecord(position=(0.0, 0.0, -0.2)),
        ),
    ]
    parent = base
    for index, record in enumerate(records):
        link = builder.create_link_builder(parent)
        link.set_name(f"link{index}").set_mass_and_inertia(1.0, inertia=(0.1, 0.1, 0.1))
        link.set_joint_properties(record)
        parent = link
    for link in builder.link_builders:
        link.set_disable_gravity(True)
    return builder.build("springs", fix_root_link=True)


def test_mujoco_registration_interoperates_with_native_templates() -> None:
    for native_first in (True, False):
        native = newton.ModelBuilder()
        template = newton.ModelBuilder()
        newton.solvers.SolverMuJoCo.register_custom_attributes(native)
        register_mujoco_attributes(template)
        target, source = (native, template) if native_first else (template, native)
        target.add_builder(source)
        assert "mujoco:dof_passive_stiffness" in target.custom_attributes


def test_springs_reach_mujoco() -> None:
    sim, scene = _make_sim()
    articulation = _build(scene)
    sim.compile_physical_scene()
    assert [joint.name for joint in articulation.active_joints] == [
        "hinge",
        "slide",
        "d6_y",
        "d6_z",
        "plain",
    ]
    solver: Any = sim._solver  # pyright: ignore[reportPrivateUsage]
    stiffness = solver.mjw_model.jnt_stiffness.numpy()[0]
    rest = solver.mjw_model.qpos_spring.numpy()[0]
    np.testing.assert_allclose(stiffness, [3.0, 5.0, 7.0, 0.0, 0.0], rtol=1e-6)
    np.testing.assert_allclose(rest, [0.4, -0.1, -0.3, 0.0, 0.0], rtol=1e-6)
    sim.close()


def test_spring_settles_at_its_rest_position() -> None:
    sim, scene = _make_sim()
    builder = scene.create_articulation_builder()
    base = builder.create_link_builder()
    base.set_name("base").set_mass_and_inertia(1.0, inertia=(0.1, 0.1, 0.1))
    link = builder.create_link_builder(base)
    link.set_name("arm").set_mass_and_inertia(1.0, inertia=(0.1, 0.1, 0.1))
    link.set_joint_properties(
        RevoluteJointRecord(
            name="hinge",
            limits=(-math.pi, math.pi),
            damping=2.0,
            spring_stiffness=4.0,
            spring_rest=0.5,
        )
    )
    for lb in builder.link_builders:
        lb.set_disable_gravity(True)
    articulation = builder.build("pendulum", fix_root_link=True)
    sim.compile_physical_scene()
    for _ in range(5 * sim.cfg.control_freq):
        sim.control_step()
    qpos = float(cast(np.ndarray, articulation.qpos.numpy())[0, 0])
    assert qpos == pytest.approx(0.5, abs=SETTLE_TOLERANCE)
    sim.close()
