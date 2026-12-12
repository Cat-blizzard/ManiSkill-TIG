"""JSON-safe descriptions of the live environment, with no resets or stepping."""

from __future__ import annotations

import math
import os
import platform
from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING, Any

import numpy as np

from mani_skill import __version__

if TYPE_CHECKING:
    from mani_skill.agents.base_agent import BaseAgent
    from mani_skill.envs.base_env import BaseEnv


def _versions() -> dict[str, str | None]:
    result: dict[str, str | None] = {
        "mani_skill": __version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
    }
    for dist in ("newton", "warp-lang", "mujoco", "mujoco-warp"):
        try:
            result[dist] = version(dist)
        except PackageNotFoundError:
            result[dist] = None
    return result


def _action(agent: BaseAgent) -> dict[str, Any]:
    controller = agent.controller
    box = controller.single_action_space
    result: dict[str, Any] = {
        "controller": type(controller).__name__,
        "shape": list(box.shape),
        "dtype": str(box.dtype),
        "low": box.low.tolist(),
        "high": box.high.tolist(),
        "joint_targets": None,
    }
    table = controller.joint_target_table()
    if table is not None:
        mapping = asdict(table)
        units: list[str | None] = []
        for name in table.joint_names:
            kind = agent.robot.find_joint_by_name(name).type
            if kind == "prismatic":
                units.append("m")
            elif kind in ("continuous", "revolute", "revolute_unwrapped"):
                units.append("rad")
            else:
                units.append(None)
        mapping["target_unit"] = units
        mapping["input_unit"] = [
            "normalized" if normalized else unit
            for normalized, unit in zip(table.normalized, units, strict=True)
        ]
        result["joint_targets"] = mapping
    # A custom robot may expose unbounded controls. Never emit invalid JSON.
    for bounds in (result, result["joint_targets"]):
        if bounds is not None:
            for key in ("low", "high"):
                bounds[key] = [v if math.isfinite(v) else None for v in bounds[key]]
    return result


def describe(env: BaseEnv) -> dict[str, Any]:
    """Inspect public environment state and ask the selected backend for readback."""
    from mani_skill.envs.registry import REGISTERED_ENVS

    sim = env.scene.physics_sim
    agent = env.agent
    limit = env.max_episode_steps
    return {
        "schema_version": 1,
        "versions": _versions(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "env_id": next(
            (k for k, cls in REGISTERED_ENVS.items() if type(env) is cls), None
        ),
        "task_class": type(env).__name__,
        "num_envs": env.num_envs,
        "backend": asdict(env.backend),
        "simulation": sim.get_runtime_config(),
        "robot_uid": agent.uid if agent else None,
        "control_mode": agent.control_mode if agent else None,
        "single_action": _action(agent) if agent else None,
        "obs_mode": env.obs_mode,
        "render_mode": env.render_mode,
        "reward_mode": env.reward_mode if limit is not None else None,
        "episode": {
            "max_steps": limit,
            "seconds": None if limit is None else limit / sim.cfg.control_freq,
            "termination": "success or fail" if limit is not None else None,
            "truncation": "elapsed_steps >= max_steps" if limit is not None else None,
            "auto_reset": False,
        },
    }
