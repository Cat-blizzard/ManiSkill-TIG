"""Run the shared PickCube PPO trainer in the pinned ManiSkill 3 environment.

Invoke this file directly with the Python from benchmarks/ms3-env. The
ManiSkill 4 checkout must be absent from that interpreter's import path.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from typing import Any, Protocol, cast

import gymnasium as gym
import numpy as np
import sapien
import torch
import tyro
from mani_skill.utils.registration import TimeLimitWrapper
from numpy.typing import NDArray
from physx_state import FloatArray, ResetAudit
from ppo import Args, train

import mani_skill
import mani_skill.envs  # noqa: F401  # pyright: ignore[reportUnusedImport]


class _TensorBatch(Protocol):
    """MS3 3.0.1 returns per-world tensors even though Gym types scalar episodes."""

    @property
    def unwrapped(self) -> Any: ...

    def reset(
        self, *, seed: int | None, options: dict[str, Any]
    ) -> tuple[dict[str, Any], dict[str, Any]]: ...

    def step(
        self, action: FloatArray
    ) -> tuple[
        dict[str, Any], torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]
    ]: ...

    def close(self) -> None: ...


class PickCubePhysX:
    """Expose the same batched state and reset interface used by the trainer."""

    def __init__(self, args: Args, num_envs: int):
        if args.solver is not None:
            raise ValueError("--solver is only supported by the Newton backend")
        if args.integrator is not None:
            raise ValueError("integrator is only supported by the Newton backend")
        if args.collide_every_substep:
            raise ValueError(
                "collide_every_substep is only supported by the Newton backend"
            )
        self.num_envs = num_envs
        options: dict[str, Any] = dict(
            obs_mode="state_dict",
            reward_mode="normalized_dense",
            control_mode=args.control_mode,
            num_envs=num_envs,
            sim_backend=f"physx_{args.device}",
            render_backend="none",
            sim_config={"sim_freq": args.sim_freq, "control_freq": args.control_freq},
        )
        if args.device == "cuda":
            from ms3_indexed import IndexedPickCube

            limit = args.max_episode_steps or gym.spec("PickCube-v1").max_episode_steps
            if limit is None:
                raise ValueError("MS3 PickCube must have a finite time limit")
            env: gym.Env[Any, Any] = TimeLimitWrapper(
                IndexedPickCube(**options), max_episode_steps=limit
            )
        else:
            env = cast(
                gym.Env[Any, Any],
                gym.make(  # pyright: ignore[reportUnknownMemberType]
                    "PickCube-v1", **options, max_episode_steps=args.max_episode_steps
                ),
            )
        # MS3 replaces Gymnasium's TimeLimit with a per-world elapsed-step check.
        horizon = getattr(env, "_max_episode_steps", None)
        if not isinstance(env, TimeLimitWrapper) or horizon is None:
            env.close()
            raise RuntimeError("PickCube-v1 requires the ManiSkill batched time limit")
        self.max_episode_steps = int(horizon)
        self._env = cast(_TensorBatch, env)
        self._base: Any = self._env.unwrapped
        self.sim_freq = int(self._base.sim_freq)
        self.control_freq = int(self._base.control_freq)
        self.single_observation_space = gym.spaces.Box(
            -np.inf, np.inf, (42,), dtype=np.float32
        )
        self.single_action_space = self._base.single_action_space
        self._last_observation: FloatArray | None = None
        self._audit = ResetAudit()
        self._audit_path = args.output_dir / "physx_reset_audit.json"
        self._offsets = (
            self._base.scene.scene_offsets.cpu().numpy().copy()
            if args.device == "cuda"
            else np.zeros((num_envs, 3), dtype=np.float32)
        )

    def _physical_state(self) -> FloatArray:
        # MS3's flattened scene state omits drive targets and its episode clock.
        robot = self._base.agent.robot
        return np.asarray(
            torch.cat(
                (
                    self._base.get_state(),
                    robot.get_drive_targets(),
                    robot.get_drive_velocities(),
                    self._base.elapsed_steps.reshape(self.num_envs, 1),
                ),
                dim=1,
            ).cpu(),
            dtype=np.float32,
        ).copy()

    def _observation(self, state: dict[str, Any]) -> FloatArray:
        agent, extra = state["agent"], state["extra"]
        # Match the field order and xyzw quaternion convention of MS4.
        pose_order = [0, 1, 2, 4, 5, 6, 3]
        return np.asarray(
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
            .cpu(),
            dtype=np.float32,
        )

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[FloatArray, dict[str, Any]]:
        settings = dict(options or {})
        if "env_idx" in settings:
            settings["env_idx"] = torch.as_tensor(
                settings["env_idx"], dtype=torch.long, device=self._base.device
            )
        previous = self._last_observation
        keep = np.zeros(self.num_envs, dtype=np.bool_)
        if options is not None and "env_idx" in options:
            keep[:] = True
            keep[options["env_idx"]] = False
        before = self._physical_state() if keep.any() and previous is not None else None
        state, info = self._env.reset(seed=seed, options=settings)
        obs = self._observation(state)
        # PhysX still exposes the last pre-reset contact impulse. As in Newton,
        # selected worlds have no force sample until the first new physics step.
        self._audit.begin_episode(obs, keep)
        info = {
            **info,
            "is_grasped": torch.as_tensor(
                obs[:, 18].astype(np.bool_), device=self._base.device
            ),
        }
        if previous is not None and before is not None:
            self._audit.reconcile(
                previous, obs, keep, before, self._physical_state(), self._offsets
            )
        self._last_observation = obs.copy()
        return obs, info

    def step(
        self, action: FloatArray
    ) -> tuple[
        FloatArray, FloatArray, NDArray[np.bool_], NDArray[np.bool_], dict[str, Any]
    ]:
        state, reward, terminated, truncated, info = self._env.step(action)
        obs = self._observation(state)
        self._last_observation = obs.copy()
        return (
            obs,
            np.asarray(reward.cpu(), dtype=np.float32),
            np.asarray(terminated.cpu(), dtype=np.bool_),
            np.asarray(truncated.cpu(), dtype=np.bool_),
            {
                **info,
                "success": info["success"].cpu().numpy(),
                "is_grasped": info["is_grasped"].cpu().numpy(),
            },
        )

    def close(self) -> None:
        self._env.close()
        if self._audit.partial_resets or self._audit.cleared_stale_grasps:
            # Training and evaluation adapters can share an output directory.
            if not self._audit.partial_resets:
                self._audit_path = self._audit_path.with_name(
                    "physx_full_reset_audit.json"
                )
            self._audit_path.write_text(
                json.dumps(asdict(self._audit), indent=2), encoding="utf-8"
            )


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
            "reset_implementation": "ms3_indexed_root_pose"
            if args.device == "cuda"
            else "ms3",
            "maniskill": mani_skill.__version__,
            "sapien": sapien.__version__,
            "maniskill_path": mani_skill.__file__,
        },
    )
