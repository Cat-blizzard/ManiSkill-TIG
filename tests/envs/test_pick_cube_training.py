"""Fixed-action tests of the public state-training environment on CPU."""

from typing import cast

import numpy as np
import pytest
import warp as wp
from numpy.typing import NDArray

from mani_skill.agents.robots.panda.panda import Panda
from mani_skill.envs import make
from mani_skill.envs.tasks.pick_cube import PickCube
from mani_skill.sim.core import Pose


def _make(
    *,
    obs_mode: str = "state",
    reward_mode: str = "normalized_dense",
    num_envs: int = 1,
    device: str = "cpu",
) -> PickCube:
    return cast(
        PickCube,
        make(
            "PickCube-v1",
            physics_backend=f"newton.mj_warp:{device}",
            render_backend=f"newton.warp:{device}",
            obs_mode=obs_mode,
            reward_mode=reward_mode,
            num_envs=num_envs,
        ),
    )


def _hold(env: PickCube) -> NDArray[np.float32]:
    assert isinstance(env.agent, Panda)
    qpos = env.agent.robot.get_qpos().numpy()
    return np.column_stack((qpos[:, :7], np.ones(env.num_envs, dtype=np.float32)))


def test_public_pick_cube_fixed_action_and_success() -> None:
    env = _make()
    try:
        assert isinstance(env.agent, Panda)
        np.testing.assert_allclose(env.agent.robot.pose.numpy()[0, :3], [-0.615, 0, 0])
        obs, info = env.reset(seed=17)
        assert obs.shape == env.observation_space.shape == (1, 42)
        assert obs.dtype == np.float32
        assert env.single_action_space.shape == (8,)
        assert env.single_action_space.contains(_hold(env)[0])
        np.testing.assert_array_equal(info["elapsed_steps"], [0])
        np.testing.assert_array_equal(env.reset(seed=17)[0], obs)
        assert 0.02 <= env.goal_pos[0, 2] <= 0.32

        env.goal_pos[0] = (0, 0, 0.3)
        action = _hold(env)
        next_obs, reward, terminated, truncated, info = env.step(action)
        assert next_obs.shape == (1, 42)
        assert np.isfinite(next_obs).all()
        assert reward.dtype == np.float32 and 0 < reward[0] < 1
        assert terminated.dtype == truncated.dtype == np.bool_
        assert not terminated[0] and not truncated[0]
        assert not info["is_grasped"][0]
        np.testing.assert_array_equal(info["elapsed_steps"], [1])

        env.cube.pose = Pose(env.goal_pos)
        moving = np.zeros(9, dtype=np.float32)
        moving[0] = 0.3
        env.agent.robot.set_qvel(moving)
        assert not env.evaluate()["success"][0]
        env.agent.robot.set_qvel(np.zeros_like(moving))
        assert env.evaluate()["is_obj_placed"][0]
        _, reward, terminated, truncated, info = env.step(_hold(env))
        np.testing.assert_array_equal(reward, [1])
        np.testing.assert_array_equal(terminated, [True])
        np.testing.assert_array_equal(truncated, [False])
        np.testing.assert_array_equal(info["is_robot_static"], [True])
    finally:
        env.close()


@pytest.mark.parametrize("reward_mode,maximum", [("sparse", 1.0), ("dense", 5.0)])
def test_state_dict_fields_and_rewards(reward_mode: str, maximum: float) -> None:
    env = _make(obs_mode="state_dict", reward_mode=reward_mode)
    try:
        state, _ = env.reset(seed=42)
        assert state["agent"]["qpos"].shape == (1, 9)
        assert state["agent"]["qvel"].shape == (1, 9)
        extra = state["extra"]
        np.testing.assert_array_equal(extra["goal_pos"], env.goal_pos)
        np.testing.assert_allclose(
            extra["tcp_to_obj_pos"], extra["obj_pose"][:, :3] - extra["tcp_pose"][:, :3]
        )
        np.testing.assert_allclose(
            extra["obj_to_goal_pos"], extra["goal_pos"] - extra["obj_pose"][:, :3]
        )
        env.cube.pose = Pose(env.goal_pos)
        _, reward, terminated, _, _ = env.step(_hold(env))
        np.testing.assert_array_equal(reward, [maximum])
        np.testing.assert_array_equal(terminated, [True])
    finally:
        env.close()


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu_sim)]
)
def test_vector_timeout_then_reset_only_selected_worlds(device: str) -> None:
    if device == "cuda:0" and not wp.is_cuda_available():
        pytest.skip("CUDA is not available")
    env = _make(num_envs=3, device=device)
    try:
        env.reset(seed=7)
        env.goal_pos[:] = (0.0, 0.0, 0.3)
        action = _hold(env)
        for _ in range(49):
            old_obs, _, terminated, truncated, _ = env.step(action)
            assert not terminated.any()
            assert not truncated.any()
        elapsed = env.elapsed_steps
        assert elapsed.tolist() == [49, 49, 49]
        old_goal = env.goal_pos.copy()
        old_cube = env.cube.pose.numpy().copy()
        reset_obs, info = env.reset(seed=[51, 62], options={"env_idx": [2, 0]})
        np.testing.assert_array_equal(reset_obs[1], old_obs[1])
        np.testing.assert_array_equal(env.cube.pose.numpy()[1], old_cube[1])
        np.testing.assert_array_equal(env.goal_pos[1], old_goal[1])
        assert np.all(env.goal_pos[[2, 0], 2] != old_goal[[2, 0], 2])
        np.testing.assert_array_equal(info["elapsed_steps"], [0, 49, 0])
        _, _, _, truncated, info = env.step(_hold(env))
        np.testing.assert_array_equal(truncated, [False, True, False])
        np.testing.assert_array_equal(info["elapsed_steps"], [1, 50, 1])
    finally:
        env.close()
