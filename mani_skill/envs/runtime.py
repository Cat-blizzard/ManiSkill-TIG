"""JSON-safe descriptions of the live environment, with no resets or stepping."""

from __future__ import annotations

import math
import os
import platform
import subprocess
from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from numpy.typing import NDArray

from mani_skill import __version__

if TYPE_CHECKING:
    from mani_skill.agents.base_agent import BaseAgent
    from mani_skill.envs.base_env import BaseEnv


def _source() -> dict[str, Any]:
    """Identify a source checkout without attributing a wheel to the caller's repo."""
    root = Path(__file__).resolve().parents[2]
    result: dict[str, Any] = {"commit": None, "package_dirty": None}
    if (root / ".git").exists():

        def git(*args: str) -> str:
            return subprocess.check_output(
                ["git", "--no-optional-locks", *args],
                cwd=root,
                text=True,
                timeout=5,
                stderr=subprocess.DEVNULL,
            ).strip()

        try:
            result["commit"] = git("rev-parse", "--verify", "HEAD")
            result["package_dirty"] = bool(
                git("status", "--porcelain", "--", "mani_skill")
            )
        except (OSError, subprocess.SubprocessError):
            pass
    return result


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


def _drive_row(values: NDArray[np.float32]) -> dict[str, float | None]:
    keys = ("lower", "upper", "stiffness", "damping", "force_limit")
    return {
        key: float(v) if math.isfinite(v) else None
        for key, v in zip(keys, values, strict=True)
    }


def _drive_settings(agent: BaseAgent, names: list[str]) -> list[dict[str, Any]]:
    """Read the live articulation. Retain per-world overrides without repeating defaults."""
    result: list[dict[str, Any]] = []
    for name in names:
        joint = agent.robot.find_joint_by_name(name)
        params = np.column_stack(
            (
                cast(NDArray[np.float32], joint.get_limits().numpy()),
                cast(NDArray[np.float32], joint.get_stiffness().numpy()),
                cast(NDArray[np.float32], joint.get_damping().numpy()),
                cast(NDArray[np.float32], joint.get_force_limit().numpy()),
            )
        )
        different = np.flatnonzero((params != params[0]).any(axis=1))
        result.append(
            {
                "joint": name,
                "type": joint.type,
                "mode": joint.drive_mode,
                "world_0": _drive_row(params[0]),
                "overrides": {str(i): _drive_row(params[i]) for i in different},
            }
        )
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
        mapping["target_clamped_to_joint_limits"] = False
        result["joint_targets"] = mapping
        result["articulation_drives"] = _drive_settings(agent, table.joint_names)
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
        "source": _source(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "env_id": next(
            (k for k, cls in REGISTERED_ENVS.items() if type(env) is cls), None
        ),
        "task_class": type(env).__name__,
        "task": env.get_task_config(),
        "num_envs": env.num_envs,
        "backend": asdict(env.backend),
        "simulation": sim.get_runtime_config(),
        "robot_uid": agent.uid if agent else None,
        "robot_description_sha256": agent.robot_description_sha256.copy()
        if agent and agent.robot_description_sha256
        else None,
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
