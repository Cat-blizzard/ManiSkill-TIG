"""Reject invalid writes before they can change sibling worlds or leave stale targets."""

from typing import Any, cast

import numpy as np
import pytest
import warp as wp

from mani_skill.envs.tasks.pick_cube import PickCube
from mani_skill.sim.core.pose import Pose


def test_world_selection_before_mutation() -> None:
    env = PickCube(num_envs=2, physics_backend="newton.mj_warp:cpu")
    try:
        env.step(None)
        sim: Any = env.scene.physics_sim
        assert env.agent is not None
        robot = env.agent.robot
        drives = cast(np.ndarray, robot.get_drive_targets().numpy()).copy()
        before = env.get_obs()
        assert isinstance(before, np.ndarray)
        rng = [r.bit_generator.state for r in env._batched_episode_rng]
        for options in [
            {"env_idxx": [1]},
            {"reconfigure": "False"},
            {"reset_mask": [1, 0]},
            {"reset_mask": [False]},
            {"env_idx": [0], "reset_mask": [True, False]},
        ]:
            with pytest.raises(ValueError):
                env.reset(seed=999, options=options)
        invalid: tuple[Any, ...] = (
            [0, 0],
            [0, 2],
            [-1],
            [1.5],
            [True],
            [1, False],
            [[0, 1]],
        )
        for indices in invalid:
            with pytest.raises(ValueError):
                sim.reset_episode(indices)
            with pytest.raises(ValueError):
                robot.set_qf(np.ones(robot.dof), indices)
            with pytest.raises(ValueError):
                env.cube.set_pose(Pose([0, 0, 1]), indices)
        np.testing.assert_array_equal(env.get_obs(), before)
        np.testing.assert_array_equal(
            cast(np.ndarray, robot.get_drive_targets().numpy()), drives
        )
        assert env.elapsed_steps.tolist() == [1, 1]
        assert rng == [r.bit_generator.state for r in env._batched_episode_rng]
        assert np.all(sim._solver.mjw_data.time.numpy() > 0)
        obs, _ = env.reset(seed=43, options={"reset_mask": np.array([False, True])})
        assert isinstance(obs, np.ndarray)
        assert env.elapsed_steps.tolist() == [1, 0]
        np.testing.assert_array_equal(obs[0], before[0])
        assert not np.array_equal(obs[1], before[1])
    finally:
        env.close()
    with pytest.raises(RuntimeError, match="reset"):
        env.step(None)


def test_reset_hook_failure_requires_rebuild(monkeypatch: pytest.MonkeyPatch) -> None:
    env = PickCube(num_envs=2, physics_backend="newton.mj_warp:cpu")
    try:
        initial, _ = env.reset(seed=155)
        original = env._initialize_episode

        def fail(*args: Any, **kwargs: Any) -> None:
            original(*args, **kwargs)
            raise RuntimeError("episode hook failed")

        with monkeypatch.context() as patch:
            patch.setattr(env, "_initialize_episode", fail)
            with pytest.raises(RuntimeError, match="hook failed"):
                env.reset(env_idx=[1])
            with pytest.raises(RuntimeError, match="reset"):
                env.step(None)
        with pytest.raises(ValueError, match="all environments"):
            env.reset(env_idx=[0])
        state, _ = env.reset(seed=155)
        np.testing.assert_array_equal(state, initial)
    finally:
        env.close()


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu_sim)]
)
def test_invalid_inputs_are_atomic(device: str) -> None:
    if device != "cpu" and not wp.is_cuda_available():
        pytest.skip("requires CUDA")
    env = PickCube(num_envs=2, physics_backend=f"newton.mj_warp:{device}")
    try:
        assert env.agent is not None
        robot = env.agent.robot
        joint = robot.find_joint_by_name("panda_joint1")
        old = cast(np.ndarray, robot.get_drive_targets().numpy()).copy()
        for value in (float("nan"), float("inf"), -float("inf")):
            action = np.zeros((2, 8), dtype=np.float32)
            action[1, -1] = value
            device_action: wp.array[wp.float32] = wp.array(
                action, dtype=wp.float32, device=device
            )
            for frame in (action, device_action):
                with pytest.raises(ValueError, match="finite"):
                    env.step(frame)
        assert env.elapsed_steps.tolist() == [0, 0]
        np.testing.assert_array_equal(
            cast(np.ndarray, robot.get_drive_targets().numpy()), old
        )
        ke, kd = (
            cast(np.ndarray, joint.stiffness.numpy()).copy(),
            cast(np.ndarray, joint.damping.numpy()).copy(),
        )
        before = cast(np.ndarray, joint.limits.numpy()).copy()
        for arg in ([1.0, 2.0, 3.0], [-1.0, 1.0], [1.0, float("nan")]):
            with pytest.raises(ValueError):
                joint.set_drive_properties(321.0, arg)
            with pytest.raises(ValueError):
                joint.set_drive_properties(321.0, 5.0, force_limit=arg)
        with pytest.raises(ValueError):
            joint.set_limits([0.25, -0.2])
        np.testing.assert_array_equal(cast(np.ndarray, joint.limits.numpy()), before)
        np.testing.assert_array_equal(cast(np.ndarray, joint.stiffness.numpy()), ke)
        np.testing.assert_array_equal(cast(np.ndarray, joint.damping.numpy()), kd)
    finally:
        env.close()


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu_sim)]
)
@pytest.mark.parametrize("steel", [False, True])
def test_shared_pose_is_global_and_static_copies_use_world_ids(
    device: str, steel: bool
) -> None:
    from mani_skill.envs.scene import ManiSkillScene
    from mani_skill.sim.newton.sim import NewtonSim
    from mani_skill.sim.newton.steel import SteelSimConfig

    if device.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    sim = NewtonSim(
        num_envs=3, cfg=SteelSimConfig() if steel else None, physics_device=device
    )
    scene = ManiSkillScene(physics_sim=sim, render_sim=sim)
    try:
        floor = scene.create_actor_builder()
        floor.add_plane_collision()
        plane = floor.build_shared_static("plane")
        blocker = scene.create_actor_builder()
        worlds = [2, 0]
        blocker.set_scene_idxs(worlds)
        worlds.reverse()
        blocker.set_initial_pose(Pose((2.0, 0.0, 0.0)))
        blocker.add_box_collision(half_size=(0.01, 0.01, 0.01))
        selected = blocker.build_static("selected")
        assert list(selected.scene_idxs) == [2, 0]
        builder = scene.create_actor_builder()
        builder.set_initial_pose(Pose((0.0, 0.0, 0.04)))
        builder.add_box_collision(half_size=(0.02,) * 3)
        cube = builder.build("cube")
        sim.compile_physical_scene()
        for _ in range(12):
            sim.control_step()
        start = sim.capture_state()
        for ids in ([0], [2], [2, 0]):
            with pytest.raises(ValueError, match="shared static actor"):
                plane.set_pose(Pose((0.0, 0.0, -1.0)), env_idx=ids)
        plane.set_pose(Pose((0.0, 0.0, -1.0)), env_idx=[])
        np.testing.assert_array_equal(plane.pose.numpy()[:, 2], [0])
        sim.restore_state(start)  # failed writes did not edit the compiled model
        selected.set_pose(Pose((3.0, 0.0, 0.0)), env_idx=[0])
        np.testing.assert_array_equal(selected.pose.numpy()[:, 0], [2, 3])
        selected.set_pose(Pose([[4.0, 0.0, 0.0], [5.0, 0.0, 0.0]]), env_idx=[0, 2])
        np.testing.assert_array_equal(selected.pose.numpy()[:, 0], [5, 4])
        with pytest.raises(ValueError, match="absent in world"):
            selected.set_pose(Pose(), env_idx=[1])
        for _ in range(20):
            sim.control_step()
        np.testing.assert_allclose(cube.pose.numpy()[:, 2], 0.02, atol=0.003)
        plane.set_pose(Pose((0.0, 0.0, -1.0)), env_idx=[1, 0, 2])
        np.testing.assert_array_equal(plane.pose.numpy()[:, 2], [-1.0])
    finally:
        sim.close()


def test_builder_rejects_lossy_scene_ids_before_registration() -> None:
    from mani_skill.envs.scene import ManiSkillScene
    from mani_skill.sim.newton.sim import NewtonSim

    sim = NewtonSim(num_envs=3)
    scene = ManiSkillScene(physics_sim=sim, render_sim=sim)
    try:
        invalid: tuple[Any, ...] = (
            [0.125, 1.625],
            [False, 1],
            [0.0, 1.0, 2.0],
            [np.bool_(True)],
            [0, 0],
            [-1],
            [3],
            [],
        )
        for ids in invalid:
            actor = scene.create_actor_builder()
            with pytest.raises(ValueError, match="scene_idxs"):
                actor.set_scene_idxs(ids).build_static("bad")
            assert "bad" not in sim.actors
            robot = scene.create_articulation_builder()
            robot.create_link_builder().set_name("root").add_box_collision(
                half_size=(0.01,) * 3
            )
            with pytest.raises(ValueError, match="scene_idxs"):
                robot.set_scene_idxs(ids).build("robot")
            assert "robot" not in sim.articulations
        robot = scene.create_articulation_builder()
        robot.create_link_builder().set_name("root").add_box_collision(
            half_size=(0.01,) * 3
        )
        ids_list = [0, 1, 2]
        robot.set_scene_idxs(ids_list)
        ids_list.reverse()
        built = robot.build("robot")
        assert list(built.scene_idxs) == [0, 1, 2]
        robot.set_scene_idxs([1])
        assert list(built.scene_idxs) == [0, 1, 2]
    finally:
        sim.close()
