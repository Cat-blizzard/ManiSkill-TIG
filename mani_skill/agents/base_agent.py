# Defines the base class of robots (agents) loaded from URDF files and driven by controllers.

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import warp as wp

from mani_skill.agents.controllers.base_controller import (
    ActionLike,
    BaseController,
    CombinedController,
    ControllerConfig,
)
from mani_skill.agents.controllers.pd_joint_pos import PDJointPosControllerConfig
from mani_skill.agents.spaces import BoxSpec
from mani_skill.sim.core.builders.articulation import ArticulationBuilder
from mani_skill.sim.core.builders.records import (
    DriveRecord,
    PhysicalMaterialRecord,
    PoseRecord,
)
from mani_skill.sim.core.entities.articulation import Articulation
from mani_skill.sim.core.pose import Pose
from mani_skill.sim.core.types import ArrayLike

if TYPE_CHECKING:
    from mani_skill.envs.scene import ManiSkillScene

ControllerConfigs = ControllerConfig | dict[str, ControllerConfig]
"""A control mode: one controller, or several combined into one flat action."""

_URDF_CONFIG_KEYS = {"_materials", "link"}
_LINK_CONFIG_KEYS = {"material", "patch_radius", "min_patch_radius", "density"}


@dataclass
class Keyframe:
    """A predefined robot state, like a MuJoCo keyframe."""

    pose: PoseRecord
    """Root pose of the robot."""
    qpos: np.ndarray[Any, Any] | None = None
    """Joint positions."""
    qvel: np.ndarray[Any, Any] | None = None
    """Joint velocities."""


class BaseAgent:
    """A robot loaded from a URDF file and driven by controllers, as in ManiSkill 3.

    Lifecycle:

    1. ``__init__`` loads the URDF, applies ``urdf_config``, gives every joint driven by
       a controller of any control mode a position drive with the gains of the default
       mode's controller (MuJoCo Warp creates actuators at compile time, so drive modes
       are fixed before building), turns off gravity on every link when
       ``balance_passive_force`` is set, and builds the articulation.
    2. After the scene is compiled, :meth:`initialize` creates the controller of the
       default control mode and writes its drive gains, force limits and friction.
    3. :meth:`reset` sets the joint state and holds it; :meth:`set_action` sets the
       targets of the next control step.

    Only controllers whose joints use position drives (the ``pd_joint_pos`` family) are
    implemented; the other controllers come with milestone M3.
    """

    uid: str
    """Unique identifier of the robot."""
    urdf_path: str | None = None
    """URDF file of the robot."""
    mjcf_path: str | None = None
    """MJCF file of the robot, used when there is no ``urdf_path``. The file must hold
    exactly one articulation; its actuators give the joints' drives."""
    usd_path: str | None = None
    """USD file of the robot, used when there is no ``urdf_path`` or ``mjcf_path``.
    The file must hold exactly one articulation; whether its root is fixed is read from
    the file. Needs usd-core (``pip install 'mani-skill[usd]'``)."""
    urdf_config: dict[str, Any] | None = None
    """Materials of the robot's links, in ManiSkill 3's format. ``patch_radius`` and
    ``min_patch_radius`` have no counterpart yet and are ignored."""
    fix_root_link: bool = True
    """Whether the root link is fixed to the world."""
    load_multiple_collisions: bool = False
    """Whether collision meshes are loaded as several convex pieces."""
    disable_self_collisions: bool = False
    """Whether links of the robot never collide with each other."""
    balance_passive_force: bool = True
    """Whether gravity is turned off on the robot's links, as ManiSkill 3 does by default
    to balance passive forces."""
    keyframes: dict[str, Keyframe] = {}
    """Predefined robot states."""

    robot: Articulation
    """The robot's articulation."""

    def __init__(
        self,
        scene: ManiSkillScene,
        control_freq: int,
        control_mode: str | None = None,
        agent_idx: int | None = None,
        initial_pose: Pose | None = None,
    ) -> None:
        """Load and build the robot in a scene that is not compiled yet.

        Args:
            scene: Scene in which the robot is built.
            control_freq: Control frequency [Hz].
            control_mode: Default control mode. Defaults to the first one.
            agent_idx: Index of the agent in a multi-agent task, or None.
            initial_pose: Root pose of the robot.

        Raises:
            ValueError: If the control mode is unknown.
        """
        self.scene = scene
        self._control_freq = control_freq
        self._agent_idx = agent_idx
        self.robot_description_sha256: dict[str, str] | None = None
        self.controllers: dict[str, BaseController] = {}
        """Controllers created so far, by control mode."""
        self._control_mode: str | None = None
        self._initialized = False

        builder = self._load_articulation_builder(initial_pose)
        self._builder = builder
        self.supported_control_modes = list(self._controller_configs.keys())
        """Control modes of the robot."""
        if control_mode is None:
            control_mode = self.supported_control_modes[0]
        if control_mode not in self.supported_control_modes:
            raise ValueError(
                f"{control_mode!r} is not a control mode of {self.uid!r}; "
                f"supported: {self.supported_control_modes}"
            )
        self._default_control_mode = control_mode
        self._set_drives(builder)
        if self.balance_passive_force:
            for link in builder.link_builders:
                link.set_disable_gravity(True)
        self.robot = builder.build(fix_root_link=self.fix_root_link)
        self.robot_link_names = [link.name for link in self.robot.links]
        self._after_loading_articulation()

    # ------------------------------------------------------------------------ #
    # Loading
    # ------------------------------------------------------------------------ #
    @property
    def name(self) -> str:
        """Name of the robot's articulation."""
        if self._agent_idx is None:
            return self.uid
        return f"{self.uid}-agent-{self._agent_idx}"

    def _load_articulation_builder(
        self, initial_pose: Pose | None
    ) -> ArticulationBuilder:
        """Load the URDF, MJCF or USD file into an articulation builder and apply
        ``urdf_config``."""
        if self.urdf_path is not None:
            loader = self.scene.create_urdf_loader()
            loader.name = self.name
            loader.fix_root_link = self.fix_root_link
            loader.load_multiple_collisions_from_file = self.load_multiple_collisions
            loader.disable_self_collisions = self.disable_self_collisions
            builder = loader.load_file_as_articulation_builder(self.urdf_path)
            self.robot_description_sha256 = loader.source_sha256.copy()
        elif self.mjcf_path is not None:
            mjcf_loader = self.scene.create_mjcf_loader()
            mjcf_loader.name = self.name
            builder = mjcf_loader.load_file_as_articulation_builder(self.mjcf_path)
            builder.disable_self_collisions = self.disable_self_collisions
        elif self.usd_path is not None:
            usd_loader = self.scene.create_usd_loader()
            usd_loader.name = self.name
            builder = usd_loader.load_file_as_articulation_builder(self.usd_path)
            # The file can turn self collisions off; the agent can only add to that.
            if self.disable_self_collisions:
                builder.disable_self_collisions = True
        else:
            raise ValueError(
                f"agent {type(self).__name__} has no urdf_path, mjcf_path or usd_path"
            )
        if self.urdf_config is not None:
            self._apply_urdf_config(builder, self.urdf_config)
        if initial_pose is not None:
            builder.set_initial_pose(initial_pose)
        return builder

    @staticmethod
    def _apply_urdf_config(
        builder: ArticulationBuilder, config: dict[str, Any]
    ) -> None:
        """Apply the link materials of a ManiSkill 3 ``urdf_config``.

        Raises:
            ValueError: If the config has unknown keys, names an unknown link or an
                undefined material.
        """
        unknown = set(config) - _URDF_CONFIG_KEYS
        if unknown:
            raise ValueError(f"unknown urdf_config keys: {sorted(unknown)}")
        materials: dict[str, PhysicalMaterialRecord] = {
            name: PhysicalMaterialRecord(
                static_friction=float(values.get("static_friction", 0.3)),
                dynamic_friction=float(values.get("dynamic_friction", 0.3)),
                restitution=float(values.get("restitution", 0.0)),
            )
            for name, values in cast(
                dict[str, dict[str, float]], config.get("_materials", {})
            ).items()
        }
        links = {link.link_name: link for link in builder.link_builders}
        for link_name, link_config in cast(
            dict[str, dict[str, Any]], config.get("link", {})
        ).items():
            unknown = set(link_config) - _LINK_CONFIG_KEYS
            if unknown:
                raise ValueError(
                    f"unknown urdf_config keys of {link_name!r}: {sorted(unknown)}"
                )
            if link_name not in links:
                raise ValueError(f"urdf_config names an unknown link {link_name!r}")
            link = links[link_name]
            material_name = link_config.get("material")
            if material_name is not None:
                if material_name not in materials:
                    raise ValueError(
                        f"urdf_config uses undefined material {material_name!r}"
                    )
                material = materials[material_name]
                link.collision_records = [
                    replace(record, material=material)
                    for record in link.collision_records
                ]
            if "density" in link_config:
                density = float(link_config["density"])
                link.collision_records = [
                    replace(record, density=density)  # pyright: ignore[reportCallIssue]
                    if hasattr(record, "density")
                    else record
                    for record in link.collision_records
                ]

    def _set_drives(self, builder: ArticulationBuilder) -> None:
        """Give each joint the drive its controllers need, before building.

        A joint driven in several control modes takes the gains of the default mode's
        controller, or else of the first mode that drives it. Joints that no controller
        drives get no drive.

        Raises:
            NotImplementedError: If a controller needs another drive mode than position.
        """
        modes = [self._default_control_mode] + [
            mode
            for mode in self.supported_control_modes
            if mode != self._default_control_mode
        ]
        drives: dict[str, DriveRecord] = {}
        for mode in modes:
            for config in self._configs_of(mode).values():
                for name, drive in config.drive_records().items():
                    if name in drives and drives[name].mode != drive.mode:
                        raise NotImplementedError(
                            f"joint {name!r} needs drive modes {drives[name].mode!r} and "
                            f"{drive.mode!r} in different control modes; switching drive "
                            "modes is planned for milestone M3"
                        )
                    drives.setdefault(name, drive)
        for name in builder.movable_joint_names:
            builder.set_joint_drive(name, drives.get(name))

    def _after_loading_articulation(self) -> None:
        """Called after building the articulation, before the scene is compiled."""

    def _after_init(self) -> None:
        """Called at the end of :meth:`initialize`, for example to cache special links."""

    # ------------------------------------------------------------------------ #
    # Controllers
    # ------------------------------------------------------------------------ #
    @property
    def _controller_configs(self) -> dict[str, ControllerConfigs]:
        """Controller configurations by control mode. Defaults to a PD joint position
        controller of every movable joint, as in ManiSkill 3."""
        return dict(
            pd_joint_pos=PDJointPosControllerConfig(
                self.movable_joint_names,
                lower=None,
                upper=None,
                stiffness=100,
                damping=10,
                normalize_action=False,
            )
        )

    @property
    def movable_joint_names(self) -> list[str]:
        """Names of the robot's movable joints, in qpos order."""
        return self._builder.movable_joint_names

    def _configs_of(self, control_mode: str) -> dict[str, ControllerConfig]:
        """Return the controller configurations of a control mode by name."""
        configs = self._controller_configs[control_mode]
        if isinstance(configs, dict):
            return configs
        return {"": configs}

    def initialize(self) -> None:
        """Create the default controller and write its drive properties.

        Call this once the scene is compiled.
        """
        self._initialized = True
        self.set_control_mode()
        self._after_init()

    def _require_initialized(self) -> None:
        if not self._initialized:
            raise RuntimeError(
                f"agent {self.uid!r} is not initialized; compile the scene and call "
                "initialize() first"
            )

    @property
    def num_envs(self) -> int:
        """Number of environments."""
        return self.scene.physics_sim.num_envs

    @property
    def control_mode(self) -> str | None:
        """The active control mode."""
        return self._control_mode

    def set_control_mode(self, control_mode: str | None = None) -> None:
        """Activate a control mode, creating its controller and writing its drive
        properties. None activates the default mode.

        Raises:
            ValueError: If the control mode is unknown.
        """
        self._require_initialized()
        if control_mode is None:
            control_mode = self._default_control_mode
        if control_mode not in self.supported_control_modes:
            raise ValueError(
                f"{control_mode!r} is not a control mode of {self.uid!r}; "
                f"supported: {self.supported_control_modes}"
            )
        self._control_mode = control_mode
        if control_mode not in self.controllers:
            configs = self._controller_configs[control_mode]
            sim_freq = self.scene.physics_sim.cfg.sim_freq
            if isinstance(configs, dict):
                controller: BaseController = CombinedController(
                    configs, self.robot, self.num_envs, self._control_freq, sim_freq
                )
            else:
                controller = configs.controller_cls(
                    configs, self.robot, self.num_envs, self._control_freq, sim_freq
                )
            self.controllers[control_mode] = controller
        self.controllers[control_mode].set_drive_property()

    @property
    def controller(self) -> BaseController:
        """The controller of the active control mode."""
        self._require_initialized()
        assert self._control_mode is not None
        return self.controllers[self._control_mode]

    @property
    def single_action_space(self) -> BoxSpec:
        """Action space of one environment."""
        return self.controller.single_action_space

    @property
    def action_space(self) -> BoxSpec:
        """Action space of all environments, shape ``(N, dim)``."""
        return self.controller.action_space

    def set_action(self, action: ActionLike) -> None:
        """Set the action to execute in the next control step.

        Args:
            action: Shape ``(N, dim)``, or ``(dim,)`` for the same action everywhere.
        """
        self.controller.set_action(action)

    def before_simulation_step(self) -> None:
        """Called before each physics step of a control step."""
        self.controller.before_simulation_step()

    # ------------------------------------------------------------------------ #
    # State
    # ------------------------------------------------------------------------ #
    def reset(
        self, init_qpos: ArrayLike | None = None, env_idx: ArrayLike | None = None
    ) -> None:
        """Reset the robot to rest with zero velocity and joint forces, and hold it there.

        Unlike ManiSkill 3, which leaves the drive targets until the next action, the
        targets of the controlled joints are set to the new joint positions, so the
        robot holds still.

        Args:
            init_qpos: Joint positions, shape ``(dof,)`` or one row per selected
                environment. None keeps the current positions.
            env_idx: Environments to reset. Defaults to every environment.
        """
        self._require_initialized()
        dof = self.robot.dof
        if init_qpos is not None:
            self.robot.set_qpos(init_qpos, env_idx)
        self.robot.set_qvel(np.zeros(dof, dtype=np.float32), env_idx)
        self.robot.set_qf(np.zeros(dof, dtype=np.float32), env_idx)
        self.controller.reset(env_idx)

    def get_proprioception(self) -> dict[str, wp.array[Any]]:
        """Return the joint positions and velocities."""
        return dict(qpos=self.robot.get_qpos(), qvel=self.robot.get_qvel())

    def __repr__(self) -> str:
        return f"{type(self).__name__}(uid={self.uid!r}, control_mode={self._control_mode!r})"
