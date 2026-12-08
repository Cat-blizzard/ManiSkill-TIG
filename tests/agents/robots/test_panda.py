# Verifies that Panda tracks fixed joint position targets in Empty-v1 with 1 and 1024
# environments, arm and mimic gripper alike.

from typing import Any, cast

import numpy as np
import pytest
import warp as wp

from mani_skill.agents.robots import Panda
from mani_skill.envs.make import make
from mani_skill.envs.tasks.empty import EmptyEnv

ARM_OFFSET = np.array([0.3, -0.3, 0.3, -0.4, 0.3, 0.4, -0.3], dtype=np.float32)
"""Arm targets relative to the rest keyframe."""
SECONDS = 2.0
TOLERANCE = 1e-3


def _numpy(value: Any) -> np.ndarray[Any, Any]:
    return cast(np.ndarray[Any, Any], value.numpy())


def _track(num_envs: int, physics_backend: str) -> np.ndarray[Any, Any]:
    """Hold one fixed target for two seconds and return the final joint errors."""
    env = make(
        "Empty-v1",
        obs_mode="none",
        num_envs=num_envs,
        physics_backend=physics_backend,
        render_backend=physics_backend.replace("mj_warp", "warp"),
    )
    assert isinstance(env, EmptyEnv)
    agent = env.agent
    assert isinstance(agent, Panda)
    assert agent.control_mode == "pd_joint_pos"
    assert env.single_action_space.shape == (8,)
    for name in agent.arm_joint_names:
        joint = agent.robot.find_joint_by_name(name)
        np.testing.assert_array_equal(_numpy(joint.armature), np.zeros(num_envs))
    for name in agent.gripper_joint_names:
        joint = agent.robot.find_joint_by_name(name)
        np.testing.assert_allclose(_numpy(joint.armature), np.full(num_envs, 0.1))
    rest = np.asarray(Panda.keyframes["rest"].qpos, dtype=np.float32)
    np.testing.assert_allclose(
        _numpy(agent.robot.get_qpos()), np.tile(rest, (num_envs, 1)), atol=1e-6
    )

    # Gripper action 0 is the middle of [-0.01, 0.04]: both fingers go to 0.015.
    arm = rest[:7] + ARM_OFFSET
    action = np.concatenate([arm, [0.0]]).astype(np.float32)
    target = np.concatenate([arm, [0.015, 0.015]])
    steps = round(SECONDS * env.sim_config.control_freq)
    for _ in range(steps):
        env.step(action)
    error = np.abs(_numpy(agent.robot.get_qpos()) - target)
    env.scene.close()
    return error


def test_panda_tracks_fixed_targets_in_one_env() -> None:
    error = _track(1, "newton.mj_warp:cpu")
    assert error.max() < TOLERANCE, error


@pytest.mark.gpu_sim
@pytest.mark.parametrize("num_envs", [1, 1024])
def test_panda_tracks_fixed_targets_on_gpu(num_envs: int) -> None:
    if not wp.is_cuda_available():
        pytest.skip("CUDA is not available")
    error = _track(num_envs, "newton.mj_warp:cuda")
    assert error.max() < TOLERANCE, error.max(axis=0)
