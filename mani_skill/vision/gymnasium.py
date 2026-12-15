"""Optional single-world Gymnasium adapter for calibrated NumPy image observations."""

from __future__ import annotations

import importlib
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .env import Observation, VisionEnv

try:
    gym: Any = importlib.import_module("gymnasium")
except ModuleNotFoundError as exc:
    if exc.name != "gymnasium":
        raise
    raise ImportError("the Gymnasium extra is required for visual spaces") from exc


def observation_space(env: VisionEnv, *, batched: bool) -> Any:
    """Describe requested channels without sampling, initializing a viewer or advancing time."""
    if env.output != "numpy":
        raise ValueError(
            "Gymnasium spaces describe host observations, use output='numpy'"
        )
    prefix = (env.num_envs,) if batched else ()
    cameras: dict[str, Any] = {}
    for camera in env.cameras:
        cal = camera.intrinsics
        image = (*prefix, cal.height, cal.width)
        spaces: dict[str, Any] = {}
        for channel in env.channels:
            if channel == "rgb":
                box = gym.spaces.Box(0, 255, shape=(*image, 3), dtype=np.uint8)
            elif channel == "depth":
                box = gym.spaces.Box(0.0, cal.far, shape=(*image, 1), dtype=np.float32)
            elif channel == "segmentation":
                box = gym.spaces.Box(
                    0, np.iinfo(np.int32).max, shape=(*image, 1), dtype=np.int32
                )
            else:
                box = gym.spaces.Box(
                    -np.inf, np.inf, shape=(*image, 3), dtype=np.float32
                )
            spaces[channel] = box
        cameras[camera.name] = gym.spaces.Dict(spaces)
    return gym.spaces.Dict({"sensor_data": gym.spaces.Dict(cameras)})


def _single(batch: Observation) -> Observation:
    """Remove only the world axis of detached images. Preserve singleton channels."""
    return {
        "sensor_data": {
            name: {key: value[0] for key, value in channels.items()}
            for name, channels in batch["sensor_data"].items()
        }
    }


def _info(info: dict[str, NDArray[Any]]) -> dict[str, Any]:
    """Adapt each native per-world info field to its single-episode value."""
    return {k: v[0].item() if v.ndim == 1 else v[0].copy() for k, v in info.items()}


class VisionGymnasiumEnv(gym.Env):
    """Own a single episodic visual environment without changing the global registry.

    Supply an unbatched float32 action inside the declared bounds. Invalid
    actions fail before control. Once control starts, an exception requires
    reset before another action. Each host image uses the pose from its draw.
    """

    def __init__(self, env: VisionEnv) -> None:
        """Check host output and prepare spaces without taking an extra observation."""
        if (
            env.num_envs != 1
            or env.env.max_episode_steps is None
            or env.output != "numpy"
        ):
            raise ValueError("require one episodic visual world with output='numpy'")
        self.env = env
        self.action_space = env.single_action_space.to_gymnasium()
        self.observation_space = env.single_observation_space
        self.render_mode = env.render_mode
        self.metadata = {
            "render_modes": ["rgb_array"],
            "render_fps": env.env.sim_config.control_freq,
        }
        self._needs_reset = True

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Observation, dict[str, Any]]:
        """Start one episode using the native sampler and Gymnasium seeding convention."""
        if options and ("env_idx" in options or "reset_mask" in options):
            raise ValueError("indexed resets require the native batched environment")
        self._needs_reset = True
        gym.Env.reset(self, seed=seed)
        obs, info = self.env.reset(seed=seed, options=options, validate_poses=True)
        result = _single(obs), _info(info)
        self._needs_reset = False
        return result

    def step(
        self, action: NDArray[np.float32]
    ) -> tuple[Observation, float, bool, bool, dict[str, Any]]:
        """Pass through rewards and both boundary flags without automatically resetting."""
        if self._needs_reset:
            raise gym.error.ResetNeeded("call reset() before step()")
        if not self.action_space.contains(action):
            raise ValueError(
                "expected an unbatched action within action_space "
                f"(shape {self.action_space.shape}, dtype {self.action_space.dtype})"
            )
        # Control may commit before image capture or conversion fails. A caller
        # retrying an interrupted step must not apply the same action twice.
        self._needs_reset = True
        obs, reward, terminated, truncated, info = self.env.step(
            action, validate_poses=True
        )
        result = (
            _single(obs),
            float(reward[0]),
            bool(terminated[0]),
            bool(truncated[0]),
            _info(info),
        )
        self._needs_reset = result[2] or result[3]
        return result

    def render(self) -> NDArray[np.uint8] | None:
        """Return an HWC recording for Gymnasium video tools when RGB recording is enabled."""
        images = self.env.render(validate_poses=True)
        return images[0] if images is not None else None

    def close(self) -> None:
        """Release the wrapped environment and require reset before any later step."""
        self._needs_reset = True
        self.env.close()
