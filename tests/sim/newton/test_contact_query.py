"""Verify world-local forces and Panda's grasp status."""

import numpy as np
import pytest
import warp as wp

from mani_skill.agents.robots import Panda
from mani_skill.envs.scene import ManiSkillScene
from mani_skill.sim.core.pose import Pose
from mani_skill.sim.newton.sim import NewtonSim


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu_sim)]
)
def test_panda_pair_forces_survive_only_in_unreset_worlds(device: str) -> None:
    if device == "cuda:0" and not wp.is_cuda_available():
        pytest.skip("CUDA is not available")
    sim = NewtonSim(num_envs=2, physics_device=device)
    scene = ManiSkillScene(physics_sim=sim, render_sim=sim)
    try:
        panda = Panda(scene, control_freq=sim.cfg.control_freq)
        cube_builder = scene.create_actor_builder()
        cube_builder.add_box_collision(half_size=(0.02, 0.02, 0.02))
        cube = cube_builder.build_kinematic("cube")
        other_builder = scene.create_actor_builder()
        other_builder.set_initial_pose(Pose((0, 0, 2)))
        other_builder.add_box_collision(half_size=(0.02, 0.02, 0.02))
        other = other_builder.build_kinematic("other")

        sim.compile_physical_scene()
        panda.initialize()
        rest = np.asarray(Panda.keyframes["rest"].qpos, dtype=np.float32)
        panda.reset(rest)
        # Align a fixed cube with the open gripper, so contact can settle without
        # depending on how long a free cube happens to stay between the fingers.
        cube.pose = panda.tcp_pose
        left = panda.robot.find_link_by_name("panda_leftfinger")
        np.testing.assert_array_equal(
            scene.get_pairwise_contact_forces(left, cube), np.zeros((2, 3))
        )
        action = np.asarray([*rest[:7], -1], dtype=np.float32)
        for _ in range(24):
            panda.set_action(action)
            sim.control_step()

        force = scene.get_pairwise_contact_forces(left, cube)
        assert np.all(np.linalg.norm(force, axis=-1) >= 0.5)
        np.testing.assert_allclose(
            scene.get_pairwise_contact_forces(cube, left), -force, atol=1e-5
        )
        np.testing.assert_array_equal(panda.is_grasping(cube), [True, True])
        np.testing.assert_array_equal(panda.is_grasping(other), [False, False])

        sim.reset_episode([0])
        after_reset = scene.get_pairwise_contact_forces(left, cube)
        np.testing.assert_array_equal(after_reset[0], [0, 0, 0])
        np.testing.assert_allclose(after_reset[1], force[1], atol=1e-5)
        np.testing.assert_array_equal(panda.is_grasping(cube), [False, True])
    finally:
        scene.close()
