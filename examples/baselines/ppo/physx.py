"""Run the shared PickCube PPO trainer in the pinned ManiSkill 3 environment.

Invoke this file directly with the Python from benchmarks/ms3-env. The
ManiSkill 4 checkout must be absent from that interpreter's import path.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
import sapien
import torch
import tyro
from ppo import Args, train

import mani_skill
import mani_skill.envs  # noqa: F401  Register PickCube-v1 with Gymnasium.


class PickCubePhysX:
    """Expose the same batched state and reset interface used by the trainer."""

    def __init__(self, args: Args, num_envs: int):
        self.num_envs = num_envs
        self._env = gym.make(
            "PickCube-v1",
            obs_mode="state_dict",
            reward_mode="normalized_dense",
            control_mode=args.control_mode,
            num_envs=num_envs,
            sim_backend=f"physx_{args.device}",
            render_backend="none",
            sim_config={"sim_freq": args.sim_freq, "control_freq": args.control_freq},
        )
        self._base: Any = self._env.unwrapped
        horizon = gym.spec("PickCube-v1").max_episode_steps
        assert horizon is not None
        self.max_episode_steps = horizon
        self.single_observation_space = gym.spaces.Box(
            -np.inf, np.inf, (42,), dtype=np.float32
        )
        self.single_action_space = self._base.single_action_space

    def _observation(self, state: dict[str, Any]) -> np.ndarray:
        agent, extra = state["agent"], state["extra"]
        # Match the field order and xyzw quaternion convention of MS4.
        pose_order = [0, 1, 2, 4, 5, 6, 3]
        return (
            torch.cat(
                (
                    agent["qpos"],
                    agent["qvel"],
                    extra["is_grasped"].reshape(self.num_envs, 1),
                    extra["tcp_pose"][:, pose_order],
                    extra["goal_pos"],
                    extra["obj_pose"][:, pose_order],
                    extra["tcp_to_obj_pos"],
                    extra["obj_to_goal_pos"],
                ),
                dim=1,
            )
            .float()
            .cpu()
            .numpy()
        )

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        settings = dict(options or {})
        if "env_idx" in settings:
            settings["env_idx"] = torch.as_tensor(
                settings["env_idx"], dtype=torch.long, device=self._base.device
            )
        obs, info = self._env.reset(seed=seed, options=settings)
        return self._observation(obs), info

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        obs, reward, terminated, truncated, info = self._env.step(action)
        return (
            self._observation(obs),
            reward.cpu().numpy(),
            terminated.cpu().numpy(),
            truncated.cpu().numpy(),
            {
                **info,
                "success": info["success"].cpu().numpy(),
                "is_grasped": info["is_grasped"].cpu().numpy(),
            },
        )

    def close(self) -> None:
        self._env.close()


if __name__ == "__main__":
    if mani_skill.__version__ != "3.0.1":
        raise RuntimeError("the PhysX comparison requires ManiSkill 3.0.1")
    args = tyro.cli(Args)
    train(
        args,
        env_factory=PickCubePhysX,
        metadata={
            "physics_backend": f"physx_{args.device}",
            "render_backend": "none",
            "maniskill": mani_skill.__version__,
            "sapien": sapien.__version__,
            "maniskill_path": mani_skill.__file__,
        },
    )
