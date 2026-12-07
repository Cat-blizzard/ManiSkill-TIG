# Defines the backend-neutral articulation interface exposed to tasks and environments.

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import warp as wp

from mani_skill.sim.core.entities.articulation_joint import ArticulationJoint
from mani_skill.sim.core.entities.base_entity import BaseEntity
from mani_skill.sim.core.entities.link import Link
from mani_skill.sim.core.pose import Pose
from mani_skill.sim.core.types import ArrayLike

if TYPE_CHECKING:
    from mani_skill.sim.core.base_sim import BaseSim


class ArticulationAPI(BaseEntity, ABC):
    """Batched access to one articulation in every parallel environment.

    ``qpos``, ``qvel``, ``qf`` and the drive targets have one column per active joint, in
    the order of :attr:`active_joints`. A floating root is not part of ``qpos``; use the
    root pose and root velocities instead. Batched getters return Warp arrays on the
    physics device with the environments along the first axis. Setters accept one row
    per environment or a single row for every environment, and an optional ``env_idx``
    to change only some environments.
    """

    # ---------------------------------------------------------------------------- #
    # Structure
    # ---------------------------------------------------------------------------- #
    @property
    @abstractmethod
    def links(self) -> Sequence[Link]:
        """Links in build order; the first one is the root."""

    @property
    @abstractmethod
    def joints(self) -> Sequence[ArticulationJoint]:
        """Joints in build order; joint ``i`` is the incoming joint of link ``i``."""

    @property
    @abstractmethod
    def fixed_root_link(self) -> bool:
        """Whether the root link is fixed to the world."""

    @property
    def root(self) -> Link:
        """The root link."""
        return self.links[0]

    @property
    def active_joints(self) -> list[ArticulationJoint]:
        """Joints with a degree of freedom, in qpos order."""
        active = [joint for joint in self.joints if joint.active_index is not None]
        return sorted(active, key=lambda joint: joint.active_index or 0)

    @property
    def dof(self) -> int:
        """Number of columns of qpos."""
        return len(self.active_joints)

    @property
    def links_map(self) -> dict[str, Link]:
        """Links by name."""
        return {link.name: link for link in self.links}

    @property
    def joints_map(self) -> dict[str, ArticulationJoint]:
        """Joints by name."""
        return {joint.name: joint for joint in self.joints}

    @property
    def active_joints_map(self) -> dict[str, ArticulationJoint]:
        """Active joints by name."""
        return {joint.name: joint for joint in self.active_joints}

    def find_link_by_name(self, name: str) -> Link:
        """Return the link with the given name."""
        return self.links_map[name]

    def find_joint_by_name(self, name: str) -> ArticulationJoint:
        """Return the joint with the given name."""
        return self.joints_map[name]

    # ---------------------------------------------------------------------------- #
    # Batched state, targets and forces
    # ---------------------------------------------------------------------------- #
    @abstractmethod
    def get_qpos(self) -> wp.array[Any]:
        """Return the joint positions, shape ``(N, dof)``."""

    @abstractmethod
    def set_qpos(self, values: ArrayLike, env_idx: ArrayLike | None = None) -> None:
        """Set the joint positions and update the link poses immediately."""

    @abstractmethod
    def get_qvel(self) -> wp.array[Any]:
        """Return the joint velocities, shape ``(N, dof)``."""

    @abstractmethod
    def set_qvel(self, values: ArrayLike, env_idx: ArrayLike | None = None) -> None:
        """Set the joint velocities and update the link velocities immediately."""

    @abstractmethod
    def get_qf(self) -> wp.array[Any]:
        """Return the applied joint forces, shape ``(N, dof)``."""

    @abstractmethod
    def set_qf(self, values: ArrayLike, env_idx: ArrayLike | None = None) -> None:
        """Set the joint forces applied in every following step."""

    @abstractmethod
    def get_qlimits(self) -> wp.array[Any]:
        """Return the joint limits, shape ``(N, dof, 2)``."""

    @abstractmethod
    def get_root_pose(self) -> Pose:
        """Return the root link pose in every environment."""

    @abstractmethod
    def set_root_pose(self, pose: Pose, env_idx: ArrayLike | None = None) -> None:
        """Set the root pose; for a fixed root this moves its anchor to the world."""

    @abstractmethod
    def get_root_linear_velocity(self) -> wp.array[wp.vec3f]:
        """Return the root link's center-of-mass velocity in the world frame."""

    @abstractmethod
    def set_root_linear_velocity(
        self, values: ArrayLike, env_idx: ArrayLike | None = None
    ) -> None:
        """Set the root linear velocity. Only a floating root can move."""

    @abstractmethod
    def get_root_angular_velocity(self) -> wp.array[wp.vec3f]:
        """Return the root link's angular velocity in the world frame."""

    @abstractmethod
    def set_root_angular_velocity(
        self, values: ArrayLike, env_idx: ArrayLike | None = None
    ) -> None:
        """Set the root angular velocity. Only a floating root can move."""

    @abstractmethod
    def get_drive_targets(self, joints: Sequence[str] | None = None) -> wp.array[Any]:
        """Return the position targets of the given (default: all) active joints."""

    @abstractmethod
    def set_joint_drive_targets(
        self,
        targets: ArrayLike,
        joints: Sequence[str] | None = None,
        env_idx: ArrayLike | None = None,
    ) -> None:
        """Set the position targets of the given (default: all) active joints."""

    @abstractmethod
    def get_drive_velocities(
        self, joints: Sequence[str] | None = None
    ) -> wp.array[Any]:
        """Return the velocity targets of the given (default: all) active joints."""

    @abstractmethod
    def set_joint_drive_velocity_targets(
        self,
        targets: ArrayLike,
        joints: Sequence[str] | None = None,
        env_idx: ArrayLike | None = None,
    ) -> None:
        """Set the velocity targets of the given (default: all) active joints."""

    # ---------------------------------------------------------------------------- #
    # Properties
    # ---------------------------------------------------------------------------- #
    @property
    def qpos(self) -> wp.array[Any]:
        """Joint positions, shape ``(N, dof)``."""
        return self.get_qpos()

    @qpos.setter
    def qpos(self, values: ArrayLike) -> None:
        self.set_qpos(values)

    @property
    def qvel(self) -> wp.array[Any]:
        """Joint velocities, shape ``(N, dof)``."""
        return self.get_qvel()

    @qvel.setter
    def qvel(self, values: ArrayLike) -> None:
        self.set_qvel(values)

    @property
    def qf(self) -> wp.array[Any]:
        """Applied joint forces, shape ``(N, dof)``."""
        return self.get_qf()

    @qf.setter
    def qf(self, values: ArrayLike) -> None:
        self.set_qf(values)

    @property
    def qlimits(self) -> wp.array[Any]:
        """Joint limits, shape ``(N, dof, 2)``."""
        return self.get_qlimits()

    @property
    def root_pose(self) -> Pose:
        """Root link pose in every environment."""
        return self.get_root_pose()

    @root_pose.setter
    def root_pose(self, pose: Pose) -> None:
        self.set_root_pose(pose)

    @property
    def pose(self) -> Pose:
        """Alias of :attr:`root_pose`."""
        return self.get_root_pose()

    @pose.setter
    def pose(self, pose: Pose) -> None:
        self.set_root_pose(pose)

    @property
    def root_linear_velocity(self) -> wp.array[wp.vec3f]:
        """Root link center-of-mass velocity in the world frame."""
        return self.get_root_linear_velocity()

    @root_linear_velocity.setter
    def root_linear_velocity(self, values: ArrayLike) -> None:
        self.set_root_linear_velocity(values)

    @property
    def root_angular_velocity(self) -> wp.array[wp.vec3f]:
        """Root link angular velocity in the world frame."""
        return self.get_root_angular_velocity()

    @root_angular_velocity.setter
    def root_angular_velocity(self, values: ArrayLike) -> None:
        self.set_root_angular_velocity(values)

    @property
    def drive_targets(self) -> wp.array[Any]:
        """Position targets of every active joint, shape ``(N, dof)``."""
        return self.get_drive_targets()

    @property
    def drive_velocities(self) -> wp.array[Any]:
        """Velocity targets of every active joint, shape ``(N, dof)``."""
        return self.get_drive_velocities()


class Articulation(ArticulationAPI):
    """Delegate articulation access to backend-specific articulations.

    Physical state is read from and written to the physics backend.
    """

    def __init__(
        self,
        *,
        name: str,
        physics_sim: BaseSim,
        render_sim: BaseSim,
        physics_articulation: ArticulationAPI,
        render_articulation: ArticulationAPI,
    ) -> None:
        """Create an articulation spanning its physics and rendering backends.

        Args:
            name: Articulation name.
            physics_sim: Simulation backend that owns physical state.
            render_sim: Simulation backend that owns rendering state.
            physics_articulation: Backend-specific physical articulation.
            render_articulation: Backend-specific rendering articulation.
        """
        self.name = name
        self.physics_sim = physics_sim
        self.render_sim = render_sim
        self.physics_articulation = physics_articulation
        self.render_articulation = render_articulation
        self.scene_idxs = range(physics_sim.num_envs)

    @property
    def links(self) -> Sequence[Link]:
        return self.physics_articulation.links

    @property
    def joints(self) -> Sequence[ArticulationJoint]:
        return self.physics_articulation.joints

    @property
    def fixed_root_link(self) -> bool:
        return self.physics_articulation.fixed_root_link

    def get_qpos(self) -> wp.array[Any]:
        return self.physics_articulation.get_qpos()

    def set_qpos(self, values: ArrayLike, env_idx: ArrayLike | None = None) -> None:
        self.physics_articulation.set_qpos(values, env_idx)

    def get_qvel(self) -> wp.array[Any]:
        return self.physics_articulation.get_qvel()

    def set_qvel(self, values: ArrayLike, env_idx: ArrayLike | None = None) -> None:
        self.physics_articulation.set_qvel(values, env_idx)

    def get_qf(self) -> wp.array[Any]:
        return self.physics_articulation.get_qf()

    def set_qf(self, values: ArrayLike, env_idx: ArrayLike | None = None) -> None:
        self.physics_articulation.set_qf(values, env_idx)

    def get_qlimits(self) -> wp.array[Any]:
        return self.physics_articulation.get_qlimits()

    def get_root_pose(self) -> Pose:
        return self.physics_articulation.get_root_pose()

    def set_root_pose(self, pose: Pose, env_idx: ArrayLike | None = None) -> None:
        self.physics_articulation.set_root_pose(pose, env_idx)

    def get_root_linear_velocity(self) -> wp.array[wp.vec3f]:
        return self.physics_articulation.get_root_linear_velocity()

    def set_root_linear_velocity(
        self, values: ArrayLike, env_idx: ArrayLike | None = None
    ) -> None:
        self.physics_articulation.set_root_linear_velocity(values, env_idx)

    def get_root_angular_velocity(self) -> wp.array[wp.vec3f]:
        return self.physics_articulation.get_root_angular_velocity()

    def set_root_angular_velocity(
        self, values: ArrayLike, env_idx: ArrayLike | None = None
    ) -> None:
        self.physics_articulation.set_root_angular_velocity(values, env_idx)

    def get_drive_targets(self, joints: Sequence[str] | None = None) -> wp.array[Any]:
        return self.physics_articulation.get_drive_targets(joints)

    def set_joint_drive_targets(
        self,
        targets: ArrayLike,
        joints: Sequence[str] | None = None,
        env_idx: ArrayLike | None = None,
    ) -> None:
        self.physics_articulation.set_joint_drive_targets(targets, joints, env_idx)

    def get_drive_velocities(
        self, joints: Sequence[str] | None = None
    ) -> wp.array[Any]:
        return self.physics_articulation.get_drive_velocities(joints)

    def set_joint_drive_velocity_targets(
        self,
        targets: ArrayLike,
        joints: Sequence[str] | None = None,
        env_idx: ArrayLike | None = None,
    ) -> None:
        self.physics_articulation.set_joint_drive_velocity_targets(
            targets, joints, env_idx
        )


__all__ = ["Articulation", "ArticulationAPI"]
