# Verifies that robots with only single-axis joints keep the layout they had before
# multi-axis joints existed: joint i is the incoming joint of link i, active joints come
# in link order, and every active joint reads its own Newton coordinate and DOF.

from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from benchmarks.scenes.drawer import build_drawer
from mani_skill.agents.robots import SO100, Panda, XArm6NoGripper
from mani_skill.envs.scene import ManiSkillScene
from mani_skill.sim.core.entities.articulation import Articulation
from mani_skill.sim.newton.entities.articulation import NewtonArticulation
from mani_skill.sim.newton.sim import NewtonSim, NewtonSimConfig

ROBOTS = {
    "panda": Panda.urdf_path,
    "xarm6_nogripper": XArm6NoGripper.urdf_path,
    "so100": SO100.urdf_path,
}


def _check_layout(articulation: Articulation, model: Any) -> None:
    newton_articulation = cast(NewtonArticulation, articulation.physics_articulation)
    compiled = newton_articulation.compiled
    joints = articulation.joints
    assert len(joints) == len(articulation.links)
    assert [joint.index for joint in joints] == list(range(len(joints)))
    assert [joint.child_link_index for joint in joints] == list(range(len(joints)))
    assert [joint.joint for joint in compiled.joints] == list(range(len(joints)))
    active = [i for i, joint in enumerate(joints) if joint.active_index is not None]
    assert compiled.active_joints == active
    assert [joints[i].active_index for i in active] == list(range(len(active)))

    q_start = model.joint_q_start.numpy()
    qd_start = model.joint_qd_start.numpy()
    newton_joints = newton_articulation._joint_indices.numpy()[0]
    coords = newton_articulation._coords.numpy()[0]
    dofs = newton_articulation._dofs.numpy()[0]
    for column, index in enumerate(active):
        assert coords[column] == q_start[newton_joints[index]]
        assert dofs[column] == qd_start[newton_joints[index]]


@pytest.mark.parametrize("name", list(ROBOTS))
def test_robot_layout_is_one_joint_per_link(name: str) -> None:
    sim = NewtonSim(
        num_envs=2,
        cfg=NewtonSimConfig(spacing=0.0),
        physics_device="cpu",
        render_device="cpu",
    )
    scene = ManiSkillScene(physics_sim=sim, render_sim=sim)
    loader = scene.create_urdf_loader()
    loader.name = name
    builder = loader.load_file_as_articulation_builder(cast(str, ROBOTS[name]))
    # Layout only: no drives, so that URDF effort limits of zero (SO100) do not matter.
    for joint in builder.movable_joint_names:
        builder.set_joint_drive(joint, None)
    robot = builder.build(name, fix_root_link=True)
    sim.compile_physical_scene()
    _check_layout(robot, sim.model)
    assert robot.dof == len(
        [joint for joint in robot.joints if joint.active_index is not None]
    )
    assert robot.dof == int(np.asarray(robot.qpos.numpy()).shape[1])
    sim.close()


def test_drawer_layout_is_one_joint_per_link(tmp_path: Path) -> None:
    sim, articulation, _ = build_drawer(tmp_path, 2, None)
    _check_layout(articulation, sim.model)
    sim.close()
