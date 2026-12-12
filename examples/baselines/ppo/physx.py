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
from mani_skill.utils.registration import TimeLimitWrapper
from ppo import Args, train

import mani_skill
import mani_skill.envs  # noqa: F401  Register PickCube-v1 with Gymnasium.


class PickCubePhysX:
    """Expose the same batched state and reset interface used by the trainer."""

    def __init__(self, args: Args, num_envs: int):
        if args.integrator is not None:
            raise ValueError("integrator is only supported by the Newton backend")
        if args.collide_every_substep:
            raise ValueError(
                "collide_every_substep is only supported by the Newton backend"
            )
        self.num_envs = num_envs
        self._env = gym.make(
            "PickCube-v1",
            obs_mode="state_dict",
            reward_mode="normalized_dense",
            control_mode=args.control_mode,
            num_envs=num_envs,
            max_episode_steps=args.max_episode_steps,
            sim_backend=f"physx_{args.device}",
            render_backend="none",
            sim_config={"sim_freq": args.sim_freq, "control_freq": args.control_freq},
        )
        # MS3 replaces Gymnasium's TimeLimit with a per-world elapsed-step check.
        if (
            not isinstance(self._env, TimeLimitWrapper)
            or self._env._max_episode_steps is None
        ):
            self._env.close()
            raise RuntimeError("PickCube-v1 requires the ManiSkill batched time limit")
        self.max_episode_steps = int(self._env._max_episode_steps)
        self._base: Any = self._env.unwrapped
        self.sim_freq = int(self._base.sim_freq)
        self.control_freq = int(self._base.control_freq)
        self.single_observation_space = gym.spaces.Box(
            -np.inf, np.inf, (42,), dtype=np.float32
        )
        self.single_action_space = self._base.single_action_space
        self._last_observation: np.ndarray | None = None
        # The CUDA scenes share a grid. FK round-off grows with the world offset.
        grid_scale = 1.0
        if args.device == "cuda":
            grid_scale += float(self._base.scene.scene_offsets.abs().max().item())
        eps = np.finfo(np.float32).eps
        self._tcp_position_tolerance = 2 * eps * grid_scale
        self._tcp_rotation_tolerance = 8 * eps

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
        state, info = self._env.reset(seed=seed, options=settings)
        obs = self._observation(state)
        previous = self._last_observation
        indices = (options or {}).get("env_idx")
        if indices is not None and previous is not None:
            untouched = np.ones(self.num_envs, dtype=np.bool_)
            untouched[indices] = False
            # MS3 reruns GPU forward kinematics for every world on indexed reset.
            # Retain the same-time TCP observation if only float32 readback changed.
            for fields, tolerance in (
                (slice(19, 22), self._tcp_position_tolerance),
                (slice(22, 26), self._tcp_rotation_tolerance),
                (slice(36, 39), self._tcp_position_tolerance),
            ):
                before, after = previous[untouched, fields], obs[untouched, fields]
                obs[untouched, fields] = np.where(
                    np.abs(after - before) <= tolerance, before, after
                )
        self._last_observation = obs.copy()
        return obs, info

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        state, reward, terminated, truncated, info = self._env.step(action)
        obs = self._observation(state)
        self._last_observation = obs.copy()
        return (
            obs,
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
