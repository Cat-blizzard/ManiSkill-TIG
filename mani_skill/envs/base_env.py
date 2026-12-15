# Defines the base class and common construction options for ManiSkill envs, based on Gymnasium

import importlib
import inspect
from copy import deepcopy
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, Literal, Sequence, cast

import numpy as np
from numpy.typing import NDArray

from mani_skill.agents.spaces import BoxSpec
from mani_skill.envs.scene import ManiSkillScene
from mani_skill.sim.core.base_sim import RENDER_MODES, BaseSim, BaseSimConfig
from mani_skill.sim.core.utils.backend import BackendInfo, parse_sim_and_render_backend
from mani_skill.sim.core.utils.worlds import world_indices
from mani_skill.sim.factory import build_simulators

if TYPE_CHECKING:
    from mani_skill.agents.base_agent import BaseAgent

StateDict = dict[str, dict[str, NDArray[Any]]]
StateObservation = NDArray[np.float32] | StateDict | None
EpisodeInfo = dict[str, NDArray[Any]]


@dataclass(frozen=True, eq=False)
class EpisodeSnapshot:
    """In-memory snapshot of all worlds. Treat its contents as read-only."""

    physics: object
    elapsed: NDArray[np.int64]
    rngs: list[np.random.Generator]
    task: dict[str, NDArray[Any]]
    horizon: int | None


def no_reset_options(hook: Any) -> Any:
    """Reject leftover options before running this hook, without limiting overrides."""
    hook.no_reset_options = True
    return hook


class BaseEnv:
    obs_mode: str
    reward_mode: str
    render_mode: Literal["human", "rgb_array"] | None
    num_envs: int = 1
    _physics_sim: BaseSim
    _render_sim: BaseSim
    scene: ManiSkillScene
    agent: "BaseAgent | None"
    """The robot of the task, or None for a task without robot."""
    default_robot_uids: str | None = None
    """The robot the task loads when ``robot_uids`` is None."""
    max_episode_steps: int | None = None
    """Control-step horizon for episodic tasks."""

    def __init__(
        self,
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
    ):
        """Initialize a ManiSkill environment.

        Args:
            obs_mode: The mode of observation to use.
            reward_mode: The mode of reward to use.
            render_mode: The mode of rendering to use. This is the mode used when calling render().
                Note this rendering is purely for qualitative/visualization purposes.
            num_envs: The number of environments to run.
            physics_backend: The backend to use for physics simulation.
            render_backend: Defaults to newton.warp on the physics device. Used for
                rendering images for both qualitative/visualization as well as for the observation.
            robot_uids: The uid of the registered robot to load. None loads the task's
                default robot, if it has one. Several robots (multi-agent tasks) are
                planned for milestone M3.
            control_mode: The robot's control mode. Defaults to the robot's first one.
            sim_config: Complete simulation configuration overriding the task default.
            max_episode_steps: Positive control-step horizon for an episodic task.
        """
        self._requested = {
            "physics_backend": physics_backend,
            "render_backend": render_backend,
            "robot_uids": robot_uids,
            "control_mode": control_mode,
            "obs_mode": obs_mode,
            "reward_mode": reward_mode,
            "render_mode": render_mode,
            "num_envs": num_envs,
            "sim_config": asdict(sim_config) if sim_config is not None else None,
            "initial_max_episode_steps": self.max_episode_steps,
            "max_episode_steps": max_episode_steps,
        }
        if max_episode_steps is not None:
            if self.max_episode_steps is None:
                raise ValueError("max_episode_steps requires an episodic task")
            if type(max_episode_steps) is not int or max_episode_steps < 1:
                raise ValueError("max_episode_steps must be a positive integer")
            self.max_episode_steps = max_episode_steps
        self.obs_mode = obs_mode
        self.reward_mode = reward_mode
        self.render_mode = render_mode
        if type(num_envs) is not int or num_envs < 1:
            raise ValueError("num_envs must be positive")
        self.num_envs = num_envs
        self._closed = False
        self._scene_generation = 0
        self._elapsed_steps = np.zeros(num_envs, dtype=np.int64)
        self._batched_episode_rng: list[np.random.Generator] = []
        if self.max_episode_steps is not None:
            if obs_mode not in ("state", "state_dict", "none"):
                raise ValueError(f"unsupported observation mode {obs_mode!r}")
            if reward_mode not in ("dense", "normalized_dense", "sparse", "none"):
                raise ValueError(f"unsupported reward mode {reward_mode!r}")
        self._backend = parse_sim_and_render_backend(physics_backend, render_backend)
        if robot_uids is not None and not isinstance(robot_uids, str):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise NotImplementedError(
                "Several robots (multi-agent tasks) are planned for milestone M3."
            )
        self.robot_uids = (
            robot_uids if robot_uids is not None else self.default_robot_uids
        )
        self._control_mode = control_mode
        self.agent = None
        self._sim_config = (
            self._default_sim_config if sim_config is None else sim_config
        )
        self.scene = None  # type: ignore
        self.reset(seed=2026, reconfigure=True)

    @property
    def backend(self) -> BackendInfo:
        """Resolved backend names and devices for the lifetime of the environment."""
        return self._backend

    @property
    def sim_config(self) -> BaseSimConfig:
        """Options bound to the live simulation. Create a new env to change them."""
        return self._sim_config

    @property
    def _default_sim_config(self) -> BaseSimConfig:
        """Return the default simulation configuration for this environment."""
        return BaseSimConfig()

    # ------------------------------------------------------------
    # Gymnasium style methods for env life-cycle
    # ------------------------------------------------------------

    def capture_episode(self) -> EpisodeSnapshot:
        """Capture all worlds between steps, including drive targets and RNGs.

        Tasks must opt in by listing all episode-local arrays on the concrete
        class. This requires stateless controllers. Rebuilding or editing the
        model invalidates the snapshot. GPU contact solves can vary on replay.
        """
        self._require_open()
        fields: tuple[str, ...] | None = vars(type(self)).get("_episode_arrays")
        if fields is None:
            raise NotImplementedError(
                f"{type(self).__name__} has no episode snapshot contract"
            )
        return EpisodeSnapshot(
            self.scene.physics_sim.capture_state(),
            self.elapsed_steps,
            deepcopy(self._batched_episode_rng),
            {name: getattr(self, name).copy() for name in fields},
            self.max_episode_steps,
        )

    def restore_episode(self, snapshot: EpisodeSnapshot) -> None:
        """Restore a snapshot of this environment without advancing its RNGs."""
        self._require_open()
        if snapshot.horizon != self.max_episode_steps:
            raise ValueError("cannot restore after changing the episode horizon")
        self.scene.physics_sim.restore_state(snapshot.physics)
        for name, value in snapshot.task.items():
            getattr(self, name)[:] = value
        self._elapsed_steps[:] = snapshot.elapsed
        self._batched_episode_rng = deepcopy(snapshot.rngs)

    def get_task_config(self) -> dict[str, Any]:
        """Task-defined success, observation and reward settings, if available."""
        return {}

    def get_observation_clock(self) -> dict[str, int | float | list[int]]:
        """Return detached timing metadata at an observation boundary.

        Scene generations are local to this environment and start at 1.
        Resetting selected worlds changes their episode clocks only. An
        episode restore can rewind time. Direct pose writes need not advance
        any clock, so never use these values alone to cache observations.
        """
        self._require_open()
        sim = self.scene.physics_sim
        sim.check_observation_boundary()
        return {
            "scene_generation": self._scene_generation,
            "physics_steps": sim.physics_steps,
            "sim_time_seconds": sim.sim_time,
            "elapsed_steps": self._elapsed_steps.tolist(),
        }

    def get_runtime_config(self) -> dict[str, Any]:
        """Return a detached configuration report, including the compiled solver.

        This is not an episode snapshot. Reading it does not step or reset the task.
        """
        from mani_skill.envs.runtime import describe

        if self._closed:
            raise RuntimeError("environment closed, call reset() first")
        return {"requested": deepcopy(self._requested), **describe(self)}

    def step(self, action: Any) -> tuple[Any, Any, Any, Any, Any]:
        """Run one control step.

        Args:
            action: The robot's action, shape ``(N, dim)`` or ``(dim,)``. None keeps the
                previous targets.
        """
        self._require_open()
        self.scene.physics_sim.check_observation_boundary()
        if action is not None and self.agent is not None:
            self.agent.set_action(action)
        self.step_action()
        if self.max_episode_steps is None:
            return None, None, None, None, None
        self._elapsed_steps += 1
        info = self.get_info()
        state = self._get_state_dict(info)
        reward = self.get_reward(state, info)
        terminated = np.logical_or(info.get("success", False), info.get("fail", False))
        terminated = np.broadcast_to(terminated, (self.num_envs,)).copy()
        truncated = self._elapsed_steps >= self.max_episode_steps
        return self._format_observation(state), reward, terminated, truncated, info

    @property
    def elapsed_steps(self) -> NDArray[np.int64]:
        """The number of control steps in each world's current episode."""
        return self._elapsed_steps.copy()

    def evaluate(self) -> EpisodeInfo:
        """Compute task conditions for the current state."""
        return {}

    def get_info(self) -> EpisodeInfo:
        self._require_open()
        self.scene.physics_sim.check_observation_boundary()
        return {**self.evaluate(), "elapsed_steps": self.elapsed_steps}

    def _get_obs_extra(self, info: EpisodeInfo) -> dict[str, NDArray[Any]]:
        return {}

    def _get_state_dict(self, info: EpisodeInfo) -> StateDict:
        proprioception: dict[str, NDArray[Any]] = {}
        if self.agent is not None:
            proprioception = {
                name: cast(NDArray[Any], value.numpy())
                for name, value in self.agent.get_proprioception().items()
            }
        return {"agent": proprioception, "extra": self._get_obs_extra(info)}

    def _format_observation(self, state: StateDict) -> StateObservation:
        if self.obs_mode == "state":
            fields = [
                value.reshape(self.num_envs, -1)
                for group in state.values()
                for value in group.values()
            ]
            if not fields:
                return np.empty((self.num_envs, 0), dtype=np.float32)
            return np.concatenate(fields, axis=1, dtype=np.float32)
        if self.obs_mode == "state_dict":
            return state
        return None

    def get_obs(self, info: EpisodeInfo | None = None) -> StateObservation:
        """Return the current observations for all worlds."""
        self._require_open()
        self.scene.physics_sim.check_observation_boundary()
        if self.obs_mode == "none":
            return None
        state = self._get_state_dict(self.get_info() if info is None else info)
        return self._format_observation(state)

    @property
    def single_observation_space(self) -> BoxSpec:
        """The flat state space for one world."""
        if self.obs_mode != "state":
            raise ValueError("a flat observation space requires obs_mode='state'")
        obs = self.get_obs()
        assert isinstance(obs, np.ndarray)
        return BoxSpec.create(-np.inf, np.inf, obs.shape[1:])

    @property
    def observation_space(self) -> BoxSpec:
        """The flat state space including the leading world axis."""
        return self.single_observation_space.batched(self.num_envs)

    def get_reward(self, state: StateDict, info: EpisodeInfo) -> NDArray[np.float32]:
        """Compute the configured reward for each world."""
        if self.reward_mode == "sparse":
            return info["success"].astype(np.float32)
        if self.reward_mode == "dense":
            return self.compute_dense_reward(state, info)
        if self.reward_mode == "normalized_dense":
            return self.compute_normalized_dense_reward(state, info)
        return np.zeros(self.num_envs, dtype=np.float32)

    def compute_dense_reward(
        self, state: StateDict, info: EpisodeInfo
    ) -> NDArray[np.float32]:
        raise NotImplementedError

    def compute_normalized_dense_reward(
        self, state: StateDict, info: EpisodeInfo
    ) -> NDArray[np.float32]:
        raise NotImplementedError

    @property
    def single_action_space(self) -> "BoxSpec":
        """The robot's action space for one environment."""
        if self.agent is None:
            raise RuntimeError("this environment has no robot")
        return self.agent.single_action_space

    @property
    def action_space(self) -> "BoxSpec":
        """The robot's action space for all environments, shape ``(N, dim)``."""
        if self.agent is None:
            raise RuntimeError("this environment has no robot")
        return self.agent.action_space

    def reset(
        self,
        *,
        seed: int | Sequence[int] | None = None,
        reconfigure: bool = False,
        env_idx: Sequence[int] | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[Any, Any]:
        """
        Resets the environment to an initial state. Initial state is defined by the task's
        initialize_episode function.

        Args:
            seed: The seed for the environment. If a single integer is provided, it will be used
                to seed all parallel environment RNG sequences. If a sequence/list of integers is
                provided, each parallel environment's RNG sequence will be seeded with a different
                integer. Default is None, in which we use the seed 2026 to seed all environment's
                upon initial creation of the environment.
            reconfigure: Whether to reconfigure the environment. Reconfiguration essentially means
                the simulation is deleted, and a new one is created permitting scene recompilation.
                Useful if you want to randomize assets.
            env_idx: The indices of the environment to reset. If None, all environments are reset.
            options: Additional options to pass to the environment's reset function. Used by custom
                environments to pass in additional information.
        """
        settings = dict(options or {})
        if "env_idx" in settings:
            if env_idx is not None:
                raise ValueError("pass env_idx either directly or in options")
            env_idx = settings.pop("env_idx")
        rebuild = settings.pop("reconfigure", False)
        if type(rebuild) is not bool or type(reconfigure) is not bool:
            raise ValueError("reconfigure must be a boolean")
        reconfigure = reconfigure or rebuild or self._closed
        if "reset_mask" in settings:
            if env_idx is not None:
                raise ValueError("reset_mask and env_idx are mutually exclusive")
            mask = np.asarray(settings.pop("reset_mask"))
            if mask.dtype.kind != "b" or mask.shape != (self.num_envs,):
                raise ValueError("reset_mask must have one boolean per environment")
            env_idx = np.flatnonzero(mask).tolist()
        if settings and getattr(self._initialize_episode, "no_reset_options", False):
            raise ValueError(f"unsupported reset options: {list(settings)}")
        selected: list[int] = (
            list(range(self.num_envs))
            if env_idx is None
            else world_indices(env_idx, self.num_envs).tolist()
        )
        full = len(selected) == self.num_envs
        if reconfigure and not full:
            raise ValueError("rebuilding the scene requires resetting all environments")
        if self._scene_generation and not self._closed:
            # Rejection here leaves the original scene and RNG streams available
            # for recovery. A failure after a reset starts still requires closing.
            self.scene.physics_sim.check_reset_boundary(
                selected, reconfigure=reconfigure
            )
        # Keep full resets working for tasks written for the original no-argument hook.
        legacy = not inspect.signature(self._initialize_episode).parameters
        if legacy and (not full or settings):
            raise NotImplementedError(
                "this task's reset hook does not accept env_idx or options"
            )
        if seed is not None:
            if isinstance(seed, (bool, np.bool_)):
                raise ValueError("seed must be an integer or sequence of integers")
            if isinstance(seed, (int, np.integer)):
                # A world's stream is independent of which other worlds are selected.
                generators = [
                    np.random.default_rng(
                        np.random.SeedSequence(int(seed), spawn_key=(i,))
                    )
                    for i in selected
                ]
            else:
                seeds: list[object] = list(seed)
                if len(seeds) != len(selected):
                    raise ValueError("provide one seed per selected environment")
                if any(
                    isinstance(v, (bool, np.bool_))
                    or not isinstance(v, (int, np.integer))
                    for v in seeds
                ):
                    raise ValueError("seeds must be integers")
                generators = [
                    np.random.default_rng(cast(int, value)) for value in seeds
                ]
            if not self._batched_episode_rng:
                # Construction always performs a full reset in world order.
                self._batched_episode_rng = generators
            else:
                for index, generator in zip(selected, generators, strict=True):
                    self._batched_episode_rng[index] = generator
        if reconfigure:
            try:
                self._reconfigure()
            except BaseException:
                self._closed = True
                if self.scene is not None:  # pyright: ignore[reportUnnecessaryComparison]
                    self.scene.close()
                raise
            self._scene_generation += 1
            self._closed = False
        try:
            if selected:
                if not reconfigure:
                    self.scene.physics_sim.reset_episode(selected)
                if legacy:
                    self._initialize_episode()
                else:
                    self._initialize_episode(selected, settings)
                self._elapsed_steps[selected] = 0
            if self.max_episode_steps is None:
                return None, None
            info = self.get_info()
            return self.get_obs(info), info
        except BaseException:
            # Task hooks may have modified arbitrary state. Never continue an
            # episode after a partial initialization. A full reset can rebuild it.
            self.close()
            raise

    def render(self) -> Any:
        """Render the selected mode. Headless environments produce no image."""
        if self.render_mode == "human":
            return self.render_human()
        return None

    def close(self) -> None:
        """Release the shared scene and its backend resources once."""
        if not self._closed:
            self._closed = True
            self.scene.close()

    # ------------------------------------------------------------
    # Physics/stepping methods
    # ------------------------------------------------------------
    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("environment closed, call reset() before stepping")

    def step_action(self) -> None:
        self._require_open()
        self.scene.physics_sim.control_step()

    # ------------------------------------------------------------
    # Rendering methods
    # ------------------------------------------------------------

    def render_human(self) -> Any:
        assert self.scene is not None
        return self.scene.render_sim.render_human()

    # ------------------------------------------------------------
    # Environment management methods
    # ------------------------------------------------------------

    def _reconfigure(self) -> None:
        """Retire the previous scene before acquiring resources for its replacement."""
        previous, self.scene = self.scene, None  # type: ignore
        if previous is not None and not self._closed:  # pyright: ignore[reportUnnecessaryComparison]
            previous.close()

        self._physics_sim, self._render_sim = build_simulators(
            self.backend,
            num_envs=self.num_envs,
            cfg=self.sim_config,
            render_mode=self.render_mode,
        )
        # A generic config acquires the chosen backend's defaults during binding.
        self._sim_config = self._physics_sim.cfg
        self.scene = ManiSkillScene(
            physics_sim=self._physics_sim,
            render_sim=self._render_sim,
        )
        self._load_agent()
        self._load_scene()

        self.scene.physics_sim.compile_physical_scene()
        self.scene.render_sim.compile_render_scene()
        if self.agent is not None:
            self.agent.initialize()

    # ------------------------------------------------------------
    # Task-specific methods
    # ------------------------------------------------------------
    def _load_agent(self, initial_agent_poses: Any = None) -> None:
        """Build the robot named by ``robot_uids`` before the scene is compiled.

        Args:
            initial_agent_poses: Root pose of the robot (a ``Pose``), or None.

        Raises:
            ValueError: If no robot is registered under ``robot_uids``.
        """
        self.agent = None
        if self.robot_uids is None:
            return
        from mani_skill.agents.registration import REGISTERED_AGENTS

        importlib.import_module("mani_skill.agents.robots")  # registers built-in robots

        spec = REGISTERED_AGENTS.get(self.robot_uids)
        if spec is None:
            raise ValueError(
                f"no robot is registered as {self.robot_uids!r}; registered: "
                f"{sorted(REGISTERED_AGENTS)}"
            )
        self.agent = spec.agent_cls(
            self.scene,
            control_freq=self.sim_config.control_freq,
            control_mode=self._control_mode,
            initial_pose=initial_agent_poses,
        )

    def _load_scene(self) -> None:
        pass

    def _initialize_episode(
        self,
        env_idx: Sequence[int] | None = None,
        options: dict[str, Any] | None = None,
    ) -> None:
        """Set episode state in the selected worlds. Tasks may read per-world RNGs here."""
