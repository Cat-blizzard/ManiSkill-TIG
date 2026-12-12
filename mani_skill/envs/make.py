# Provides a typed ManiSkill wrapper around Gymnasium style environment construction.

import importlib
from typing import TypedDict

from mani_skill.envs import BaseEnv
from mani_skill.envs.registry import REGISTERED_ENVS
from mani_skill.sim.core.base_sim import RENDER_MODES, BaseSimConfig


class _Overrides(TypedDict, total=False):
    sim_config: BaseSimConfig
    max_episode_steps: int


def make(
    env_id: str,
    *,
    obs_mode: str = "state",
    reward_mode: str = "normalized_dense",
    render_mode: RENDER_MODES | None = None,
    num_envs: int = 1,
    physics_backend: str = "newton.mj_warp:cuda",
    render_backend: str | None = None,
    robot_uids: str | None = None,
    control_mode: str | None = None,
    sim_config: BaseSimConfig | None = None,
    max_episode_steps: int | None = None,
) -> BaseEnv:
    """Create a registered ManiSkill environment.

    Args:
        env_id: ID of the registered environment to create.
        obs_mode: The mode of observation to use.
        reward_mode: The mode of reward to use.
        render_mode: The mode of rendering to use. This is the mode used when calling
            render(). Note this rendering is purely for qualitative/visualization
            purposes.
        num_envs: The number of environments to run.
        physics_backend: The backend to use for physics simulation.
        render_backend: Defaults to newton.warp on the physics device. Used
            for rendering images for both qualitative/visualization as well as for the
            observation.
        robot_uids: The uid of the registered robot to load. None loads the task's
            default robot, if it has one. Several robots (multi-agent tasks) are planned
            for milestone M3.
        control_mode: The robot's control mode. Defaults to the robot's first one.
        sim_config: Complete simulation configuration overriding the task default.
        max_episode_steps: Positive control-step horizon for an episodic task.

    Returns:
        The environment.

    Raises:
        ValueError: If no environment is registered under ``env_id``.
    """
    importlib.import_module("mani_skill.envs.tasks")  # registers the built-in tasks
    env_cls = REGISTERED_ENVS.get(env_id)
    if env_cls is None:
        raise ValueError(
            f"no environment is registered as {env_id!r}; registered: "
            f"{sorted(REGISTERED_ENVS)}"
        )
    overrides: _Overrides = {}
    if sim_config is not None:
        overrides["sim_config"] = sim_config
    if max_episode_steps is not None:
        overrides["max_episode_steps"] = max_episode_steps
    return env_cls(
        obs_mode=obs_mode,
        reward_mode=reward_mode,
        render_mode=render_mode,
        num_envs=num_envs,
        physics_backend=physics_backend,
        render_backend=render_backend,
        robot_uids=robot_uids,
        control_mode=control_mode,
        **overrides,
    )
