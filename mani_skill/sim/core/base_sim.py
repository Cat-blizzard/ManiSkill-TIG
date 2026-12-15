# Defines the shared configuration and interface for simulation backends.

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, Literal, Sequence

import numpy as np
from numpy.typing import NDArray

from mani_skill.sim.core.entities.actor import Actor
from mani_skill.sim.core.entities.articulation import Articulation

if TYPE_CHECKING:
    from mani_skill.sim.core.builders.actor import ActorBuilder
    from mani_skill.sim.core.builders.articulation import ArticulationBuilder
    from mani_skill.sim.core.entities.link import Link

RENDER_MODES = Literal["human", "rgb_array"]
"""The modes of rendering to use that are available."""


@dataclass(frozen=True, slots=True, kw_only=True)
class GeometrySource:
    """One geometry input as accepted by the scene compiler.

    Identify a part by instance, optional link, role and ordinal within that
    role, scoped to this scene. World membership is either shared, replicated
    in all worlds, or an ordered subset. An input may yield several shapes.
    A filename is local join information only. It does not prove that bytes
    were read or identify which primitives survived conversion.
    """

    instance: str
    link: str | None
    worlds: Literal["all", "shared"] | tuple[int, ...]
    role: Literal["visual", "collision"]
    part: int
    record_type: str
    name: str | None
    filename: str | None


@dataclass(frozen=True)
class BaseSimConfig:
    """
    Base configuration dataclass for the simulation backends.
    """

    spacing: float = 2.0
    """Viewer spacing in meters. Newton keeps independent simulation worlds at the origin."""
    sim_freq: int = 240
    """simulation frequency (Hz)."""
    control_freq: int = 60
    """control frequency (Hz). Every control step (e.g. env.step) contains
    (sim_freq / control_freq) physics steps."""

    def __post_init__(self) -> None:
        """Require a whole, positive number of physics steps per control interval."""
        if (
            type(self.spacing) not in (int, float)
            or not math.isfinite(self.spacing)
            or self.spacing < 0
        ):
            raise ValueError("spacing must be finite and non-negative")
        if (
            type(self.sim_freq) is not int
            or type(self.control_freq) is not int
            or self.sim_freq <= 0
            or self.control_freq <= 0
            or self.sim_freq % self.control_freq
        ):
            raise ValueError(
                "sim_freq and control_freq must be positive, with sim_freq an integer "
                "multiple of control_freq"
            )


class BaseSim(ABC):
    """
    Base class for all simulation backends.

    A simulation backend consists of primarily a physics engine and a renderer. It is possible
    for a simulation backend to only have one or the other as well activated.

    Args:
        num_envs: The number of environments to simulate.
        cfg: The configuration for the simulation backend.
        sim_device_torch: The torch device that physics engine returns data on. If none,
            this sim object is not performing any physics simulation.
        render_device_torch: The torch device that the renderer returns data on. If none,
            this sim object is not performing any rendering.
    """

    id: str
    """The id of the simulation backend."""
    physics_device: Any
    """The torch device that the physics engine returns data on."""
    render_device: Any
    """The torch device that the renderer returns data on."""
    render_mode: RENDER_MODES | None
    """The mode of rendering to use."""
    num_envs: int
    """The number of environments to simulate."""
    batch_sim_enabled: bool
    """Whether the simulation backend is batched. Usually this refers to a parallelized simulation
    like a GPU simulation."""
    actors: dict[str, Any]
    """The dictionary of backend-specific actors in the simulation backend."""
    articulations: dict[str, Any]
    """The dictionary of backend-specific articulations in the simulation backend."""
    _gpu_sim_initialized: bool
    """whether the GPU simulation has been initialized"""
    _physics_steps: int
    """The number of physics steps taken."""
    _viewer: Any | None
    """The viewer for the scene."""

    def __init__(
        self,
        num_envs: int = 1,
        cfg: BaseSimConfig | None = None,
        render_mode: RENDER_MODES | None = None,
        physics_device: Any = None,
        render_device: Any = None,
    ):
        if type(num_envs) is not int or num_envs <= 0:
            raise ValueError("num_envs must be a positive integer")
        if physics_device is None:
            physics_device = "cpu"
        if render_device is None:
            render_device = "cpu"
        self.num_envs = num_envs
        self._cfg = cfg or BaseSimConfig()
        self.render_mode = render_mode
        self.physics_device = physics_device
        self.render_device = render_device
        self.batch_sim_enabled = num_envs > 1
        self.actors = dict()
        self.articulations = dict()
        self._gpu_sim_initialized = False
        self._physics_steps = 0
        self._viewer = None

    # ---------------------------------------------------------------------------- #
    # Shared derived properties
    # ---------------------------------------------------------------------------- #
    @property
    def cfg(self) -> BaseSimConfig:
        """The configuration used by the compiled model, step clock and graphs."""
        return self._cfg

    @property
    def timestep(self) -> float:
        """The physics timestep (dt) of the simulation in seconds."""
        return 1.0 / self.cfg.sim_freq

    @property
    def sim_time(self) -> float:
        """The total simulation time passed in seconds. Equal to physics_steps * timestep."""
        return self._physics_steps * self.timestep

    @property
    def physics_steps(self) -> int:
        """Completed ticks on this scene's clock, including standalone physics steps."""
        return self._physics_steps

    def check_observation_boundary(self) -> None:
        """Reject reads of an unfinished step before sampling a sensor or clock.

        A synchronous backend with no externally visible intermediate state
        needs no additional guard. This does not synchronize device streams.
        """
        return None

    def check_reset_boundary(
        self, env_idx: Sequence[int], *, reconfigure: bool = False
    ) -> None:
        """Reject an unsafe reset before changing the scene or episode RNGs.

        The selection has already been validated by the environment. A rebuild
        can recover an interrupted step, but a backend may still need to report
        errors that would be lost when releasing its resources.
        """
        if not reconfigure:
            self.check_observation_boundary()

    def get_geometry_sources(self) -> tuple[GeometrySource, ...]:
        """Read immutable input identities for the current compiled scene.

        Re-read after a rebuild. Backends without this correspondence raise
        NotImplementedError. This interface describes neither live vertex
        buffers nor a universal mapping to solver or renderer indices.
        """
        raise NotImplementedError("this backend does not expose geometry sources")

    def get_runtime_config(self) -> dict[str, Any]:
        """Describe resolved settings separately from backend-specific readback."""
        return {
            "implementation": type(self).__name__,
            "config": asdict(self.cfg),
            "physics_dt_seconds": self.timestep,
            "physics_steps_per_control": self.cfg.sim_freq // self.cfg.control_freq,
            "compiled": {},
        }

    def capture_state(self) -> object:
        """Capture dynamic state at a control boundary, if supported."""
        raise NotImplementedError("this backend has no state capture implementation")

    def restore_state(self, snapshot: object) -> None:
        """Restore a snapshot in its original compiled scene."""
        raise NotImplementedError("this backend has no state restore implementation")

    def remove_actor(self, actor: Actor) -> None:
        """
        Removes an actor from the simulation scene.
        """
        raise NotImplementedError()

    def remove_articulation(self, articulation: Articulation) -> None:
        """
        Removes an articulation from the simulation scene.
        """
        raise NotImplementedError()

    def close(self) -> None:
        """
        Closes the simulation backend.
        """
        raise NotImplementedError()

    def reset_episode(self, env_idx: Sequence[int]) -> None:
        """Discard the selected worlds' solver history and restore initial controls."""
        raise NotImplementedError()

    def get_pairwise_contact_forces(
        self, first: Actor | Link, second: Actor | Link
    ) -> NDArray[np.float32]:
        """Return the latest world-frame force on the first entity from the second.

        Each row corresponds to a simulation world. Worlds with no active contact
        between the pair have zero force.
        """
        raise NotImplementedError()

    def add_actor_builder(
        self,
        builder: ActorBuilder,
        *,
        build_physics: bool = True,
        build_render: bool = True,
    ) -> Any:
        """Compile an actor description into this simulation backend.

        Args:
            builder: Backend-neutral actor description to compile.
            build_physics: Whether to compile collision and physical data.
            build_render: Whether to compile visual data.

        Returns:
            The backend-specific actor bound to the compiled data.
        """
        raise NotImplementedError()

    def add_articulation_builder(
        self,
        builder: ArticulationBuilder,
        *,
        fix_root_link: bool,
        build_mimic_joints: bool = True,
        build_physics: bool = True,
        build_render: bool = True,
    ) -> Any:
        """Compile an articulation description into this simulation backend.

        Args:
            builder: Validated backend-neutral articulation description.
            fix_root_link: Whether the root link is fixed to the world.
            build_mimic_joints: Whether to compile the recorded mimic relationships.
            build_physics: Whether to compile collision and physical data.
            build_render: Whether to compile visual data.

        Returns:
            The backend-specific articulation bound to the compiled data.
        """
        raise NotImplementedError()

    # ---------------------------------------------------------------------------- #
    # Code for working with cameras and sensors
    # ---------------------------------------------------------------------------- #

    # ---------------------------------------------------------------------------- #
    # Code for lighting
    # ---------------------------------------------------------------------------- #
    @property
    def ambient_light(self) -> tuple[float, float, float]:
        """
        The ambient light of the simulation scene.
        """
        raise NotImplementedError()

    @ambient_light.setter
    def ambient_light(self, color: tuple[float, float, float]) -> None:
        """
        Sets the ambient light of the simulation scene.
        """
        raise NotImplementedError()

    # ---------------------------------------------------------------------------- #
    # Code for compiling simulator scene for rendering
    # ---------------------------------------------------------------------------- #
    @abstractmethod
    def compile_render_scene(self):
        """
        Compiles the simulation scene for rendering.
        """

    # ---------------------------------------------------------------------------- #
    # Rendering code
    # ---------------------------------------------------------------------------- #
    @abstractmethod
    def can_render(self) -> bool:
        """
        Whether the simulation backend can render.
        """

    def update_sensors(
        self,
        update_sensors: bool = True,
        update_human_render_cameras: bool = True,
        update_viewer_cameras: bool = True,
    ) -> None:
        """
        Updates all sensors such as cameras. ManiSkill further groups sensors into three categories:

        1. Sensors for actual observations to be fed into policies.
        2. Human render cameras for (high-quality) video capture for qualitative review.
        3. Viewer cameras for any GUI based applications.

        Args:
            update_sensors: Whether to update the sensors for actual observations to be fed into
            policies.
            update_human_render_cameras: Whether to update the human render cameras for
            (high-quality) video capture for qualitative review.
            update_viewer_cameras: Whether to update the viewer cameras for any GUI based
            applications.
        """
        raise NotImplementedError()

    def render(self) -> None:
        if self.render_mode == "human":
            self.render_human()
        elif self.render_mode == "rgb_array":
            self.render_rgb_array()

    def render_rgb_array(self) -> Any:
        """
        Renders the simulation scene and returns an RGB array for
        qualitative/visualization purposes.
        """
        raise NotImplementedError()

    def render_human(self) -> Any:
        """
        Renders the simulation scene for human viewing. Usually this should open a GUI.
        """
        raise NotImplementedError()

    # ---------------------------------------------------------------------------- #
    # Code for compiling simulator scene for physical simulation
    # ---------------------------------------------------------------------------- #
    @abstractmethod
    def compile_physical_scene(self):
        """
        Compiles the simulation scene for physical simulation. Usually necessary to have an
        explicit compilation stage for simulators with GPU parallelization, but some
        simulation backends permit larger changes to the physical scene at runtime.
        """

    # ---------------------------------------------------------------------------- #
    # Physical simulation code
    # ---------------------------------------------------------------------------- #

    @abstractmethod
    def control_step(self) -> None:
        """
        Steps the simulation forward by one control step, which contains (sim_freq / control_freq)
        physics steps.
        """

    @abstractmethod
    def physics_step(self):
        """
        Runs a single physics step at dt = 1 / self.cfg.sim_freq seconds.
        """

    @abstractmethod
    def can_physics(self) -> bool:
        """
        Whether the simulation backend can run physical simulation.
        """
