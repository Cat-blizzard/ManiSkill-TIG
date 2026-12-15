"""Optional Gymnasium interface for a single episodic state environment.

Import this submodule explicitly when the gymnasium extra is installed. The
native batched API remains independent of Gymnasium and its global registry.
"""

import importlib
from typing import Any

import numpy as np
from numpy.typing import NDArray

from mani_skill.envs import BaseEnv

try:
    gym: Any = importlib.import_module("gymnasium")
except ModuleNotFoundError as error:
    if error.name != "gymnasium":
        raise
    raise ImportError("Install the gymnasium extra to use GymnasiumEnv") from error


def _single_info(info: dict[str, NDArray[Any]]) -> dict[str, Any]:
    return {k: v[0].item() if v.ndim == 1 else v[0].copy() for k, v in info.items()}


class GymnasiumEnv(gym.Env):
    """Adapt one existing world to scalar rewards, flags and unbatched spaces.

    The adapter owns the environment after construction. Use reset() before
    stepping, including after termination, truncation or close(). Do not
    change the underlying control mode while the adapter is in use.

    Supply one action accepted by the declared Box. Use float32 NumPy arrays
    within the displayed bounds. The wrapper checks the original array before
    stepping, so an incompatible dtype or out-of-range value cannot be hidden
    by conversion or clipping.
    """

    def __init__(self, env: BaseEnv):
        if (
            env.num_envs != 1
            or env.max_episode_steps is None
            or env.obs_mode != "state"
        ):
            raise ValueError(
                "GymnasiumEnv requires one episodic world with obs_mode='state'"
            )
        self.env = env
        self.render_mode = env.render_mode
        self.metadata = {
            "render_modes": ["human"],
            "render_fps": env.sim_config.control_freq,
        }
        self.action_space = env.single_action_space.to_gymnasium()
        self.observation_space = env.single_observation_space.to_gymnasium()
        self._needs_reset = True

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[NDArray[np.float32], dict[str, Any]]:
        if options and ("env_idx" in options or "reset_mask" in options):
            raise ValueError("indexed resets require the native batched environment")
        self._needs_reset = True
        gym.Env.reset(self, seed=seed)
        obs, info = self.env.reset(seed=seed, options=options)
        self._needs_reset = False
        return obs[0], _single_info(info)

    def step(
        self, action: NDArray[np.float32]
    ) -> tuple[NDArray[np.float32], float, bool, bool, dict[str, Any]]:
        if self._needs_reset:
            raise gym.error.ResetNeeded("call reset() before step()")
        if not self.action_space.contains(action):
            raise ValueError(
                "expected an unbatched action within action_space "
                f"(shape {self.action_space.shape}, dtype {self.action_space.dtype})"
            )
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._needs_reset = bool(terminated[0] or truncated[0])
        return (
            obs[0],
            float(reward[0]),
            bool(terminated[0]),
            bool(truncated[0]),
            _single_info(info),
        )

    def render(self) -> Any:
        return self.env.render()

    def close(self) -> None:
        self._needs_reset = True
        self.env.close()
