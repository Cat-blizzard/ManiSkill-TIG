# Defines the backend-neutral articulation joint interface.

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Literal, TypeAlias

import warp as wp

from mani_skill.sim.core.entities.base_entity import BaseEntity
from mani_skill.sim.core.types import ArrayLike

if TYPE_CHECKING:
    from mani_skill.sim.core.builders.records import DriveMode
    from mani_skill.sim.core.pose import Pose

JointType: TypeAlias = Literal[
    "fixed", "free", "revolute", "revolute_unwrapped", "continuous", "prismatic"
]
"""Type of an articulation joint. ``free`` is only used by a floating root."""

ValuesLike: TypeAlias = ArrayLike | float
"""One value for every environment, or a single value applied to every environment."""


class ArticulationJoint(BaseEntity, ABC):
    """One joint of an articulation, batched over the parallel environments.

    Every link has one incoming joint, except a link with a multi-axis joint record,
    which has one joint per axis. Joints are listed in link order and, within a link, in
    axis order; the root link's joint connects it to the world. Every movable joint has
    one degree of freedom and moves along or about the x-axis of its joint frame.
    """

    # ---------------------------------------------------------------------------- #
    # Structure, fixed at build time
    # ---------------------------------------------------------------------------- #
    @property
    @abstractmethod
    def index(self) -> int:
        """Index of the joint in its articulation's joints. It equals the child link index
        only when no link has a multi-axis joint record."""

    @property
    @abstractmethod
    def active_index(self) -> int | None:
        """Column of this joint in the articulation's qpos, or None if it has no DOF."""

    @property
    @abstractmethod
    def type(self) -> JointType:
        """Joint type."""

    @property
    def dof(self) -> int:
        """Number of degrees of freedom counted in the articulation's qpos."""
        return 0 if self.active_index is None else 1

    @property
    @abstractmethod
    def parent_link_index(self) -> int:
        """Index of the parent link, or -1 for a joint to the world."""

    @property
    @abstractmethod
    def child_link_index(self) -> int:
        """Index of the child link."""

    @property
    @abstractmethod
    def pose_in_parent(self) -> Pose:
        """Joint frame in the parent link frame (a single pose).

        For an axis of a multi-axis joint, the shared joint frame turned so that its
        x-axis points along the axis, at the zero position of the axes before it.
        """

    @property
    @abstractmethod
    def pose_in_child(self) -> Pose:
        """Joint frame in the child link frame (a single pose)."""

    @property
    @abstractmethod
    def drive_mode(self) -> DriveMode:
        """Drive mode chosen when the articulation was built."""

    # ---------------------------------------------------------------------------- #
    # State and targets
    # ---------------------------------------------------------------------------- #
    @abstractmethod
    def get_qpos(self) -> wp.array[Any]:
        """Return the joint position in every environment, shape ``(N,)``."""

    @abstractmethod
    def set_qpos(self, values: ValuesLike, env_idx: ArrayLike | None = None) -> None:
        """Set the joint position in every (or the selected) environment."""

    @abstractmethod
    def get_qvel(self) -> wp.array[Any]:
        """Return the joint velocity in every environment, shape ``(N,)``."""

    @abstractmethod
    def set_qvel(self, values: ValuesLike, env_idx: ArrayLike | None = None) -> None:
        """Set the joint velocity in every (or the selected) environment."""

    @abstractmethod
    def get_drive_target(self) -> wp.array[Any]:
        """Return the position target, shape ``(N,)``."""

    @abstractmethod
    def set_drive_target(
        self, values: ValuesLike, env_idx: ArrayLike | None = None
    ) -> None:
        """Set the position target."""

    @abstractmethod
    def get_drive_velocity_target(self) -> wp.array[Any]:
        """Return the velocity target, shape ``(N,)``."""

    @abstractmethod
    def set_drive_velocity_target(
        self, values: ValuesLike, env_idx: ArrayLike | None = None
    ) -> None:
        """Set the velocity target. Requires a velocity-capable drive mode."""

    # ---------------------------------------------------------------------------- #
    # Per-environment joint parameters
    # ---------------------------------------------------------------------------- #
    @abstractmethod
    def get_limits(self) -> wp.array[Any]:
        """Return the lower and upper limit in every environment, shape ``(N, 2)``."""

    @abstractmethod
    def set_limits(self, values: ArrayLike, env_idx: ArrayLike | None = None) -> None:
        """Set the limits from ``(2,)`` or ``(N, 2)`` values."""

    @abstractmethod
    def get_stiffness(self) -> wp.array[Any]:
        """Return the drive stiffness, shape ``(N,)``."""

    @abstractmethod
    def get_damping(self) -> wp.array[Any]:
        """Return the drive damping, shape ``(N,)``."""

    @abstractmethod
    def get_force_limit(self) -> wp.array[Any]:
        """Return the drive force limit, shape ``(N,)``."""

    @abstractmethod
    def get_friction(self) -> wp.array[Any]:
        """Return the joint friction, shape ``(N,)``."""

    @abstractmethod
    def set_friction(
        self, values: ValuesLike, env_idx: ArrayLike | None = None
    ) -> None:
        """Set the joint friction."""

    @abstractmethod
    def get_armature(self) -> wp.array[Any]:
        """Return the joint armature, shape ``(N,)``."""

    @abstractmethod
    def set_armature(
        self, values: ValuesLike, env_idx: ArrayLike | None = None
    ) -> None:
        """Set the joint armature. This may be expensive; prefer calling it at reset."""

    @abstractmethod
    def set_drive_properties(
        self,
        stiffness: ValuesLike,
        damping: ValuesLike,
        force_limit: ValuesLike | None = None,
        mode: DriveMode | None = None,
        env_idx: ArrayLike | None = None,
    ) -> None:
        """Set the drive gains and force limit.

        Args:
            stiffness: Drive stiffness.
            damping: Drive damping.
            force_limit: Drive force limit. None keeps the current limit.
            mode: Expected drive mode. The mode cannot change after the build, so a
                different mode raises an error.
            env_idx: Environments to change. Defaults to every environment.
        """

    # ---------------------------------------------------------------------------- #
    # Properties
    # ---------------------------------------------------------------------------- #
    @property
    def qpos(self) -> wp.array[Any]:
        """Joint position in every environment."""
        return self.get_qpos()

    @qpos.setter
    def qpos(self, values: ValuesLike) -> None:
        self.set_qpos(values)

    @property
    def qvel(self) -> wp.array[Any]:
        """Joint velocity in every environment."""
        return self.get_qvel()

    @qvel.setter
    def qvel(self, values: ValuesLike) -> None:
        self.set_qvel(values)

    @property
    def drive_target(self) -> wp.array[Any]:
        """Position target in every environment."""
        return self.get_drive_target()

    @drive_target.setter
    def drive_target(self, values: ValuesLike) -> None:
        self.set_drive_target(values)

    @property
    def drive_velocity_target(self) -> wp.array[Any]:
        """Velocity target in every environment."""
        return self.get_drive_velocity_target()

    @drive_velocity_target.setter
    def drive_velocity_target(self, values: ValuesLike) -> None:
        self.set_drive_velocity_target(values)

    @property
    def limits(self) -> wp.array[Any]:
        """Lower and upper limit in every environment, shape ``(N, 2)``."""
        return self.get_limits()

    @limits.setter
    def limits(self, values: ArrayLike) -> None:
        self.set_limits(values)

    @property
    def stiffness(self) -> wp.array[Any]:
        """Drive stiffness in every environment."""
        return self.get_stiffness()

    @property
    def damping(self) -> wp.array[Any]:
        """Drive damping in every environment."""
        return self.get_damping()

    @property
    def force_limit(self) -> wp.array[Any]:
        """Drive force limit in every environment."""
        return self.get_force_limit()

    @property
    def friction(self) -> wp.array[Any]:
        """Joint friction in every environment."""
        return self.get_friction()

    @friction.setter
    def friction(self, values: ValuesLike) -> None:
        self.set_friction(values)

    @property
    def armature(self) -> wp.array[Any]:
        """Joint armature in every environment."""
        return self.get_armature()

    @armature.setter
    def armature(self, values: ValuesLike) -> None:
        self.set_armature(values)
