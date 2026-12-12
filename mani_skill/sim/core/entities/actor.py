# Defines the backend-neutral actor interface exposed to tasks and environments.

from __future__ import annotations

from typing import TYPE_CHECKING

import warp as wp

from mani_skill.sim.core.entities.base_entity import BaseEntity
from mani_skill.sim.core.pose import Pose
from mani_skill.sim.core.types import ArrayLike

if TYPE_CHECKING:
    from mani_skill.sim.core.base_sim import BaseSim


class Actor(BaseEntity):
    """Delegate actor state access to backend-specific actor objects."""

    def __init__(
        self,
        *,
        name: str,
        physics_sim: BaseSim,
        render_sim: BaseSim,
        physics_actor: Actor,
        render_actor: Actor,
    ) -> None:
        """Create an actor spanning its physics and rendering backends.

        Args:
            name: Actor name.
            physics_sim: Simulation backend that owns physical state.
            render_sim: Simulation backend that owns rendering state.
            physics_actor: Backend-specific physical actor.
            render_actor: Backend-specific rendering actor.
        """
        self.name = name
        self.physics_sim = physics_sim
        self.render_sim = render_sim
        self.physics_actor = physics_actor
        self.render_actor = render_actor
        self.scene_idxs = range(physics_sim.num_envs)

    @property
    def pose(self) -> Pose:
        """Return the batched pose from the physics backend."""
        return self.physics_actor.pose

    @pose.setter
    def pose(self, value: Pose) -> None:
        """Set the batched pose on the authoritative physics backend."""
        self.set_pose(value)

    def set_pose(self, value: Pose, env_idx: ArrayLike | None = None) -> None:
        """Set the pose in the selected environments on the physics backend.

        A static actor is teleported. It has no simulated state to copy to a separate
        rendering backend later, so its rendering copy is moved here too.

        Args:
            value: One pose per selected environment, or a single pose for all of them.
            env_idx: World IDs to write (default: all). A shared static actor
                has one global pose and cannot be moved in a subset of worlds.
        """
        self.physics_actor.set_pose(value, env_idx)
        if self.render_actor is not self.physics_actor and getattr(
            self.render_actor, "is_static", False
        ):
            self.render_actor.set_pose(value, env_idx)

    @property
    def linear_velocity(self) -> wp.array[wp.vec3f]:
        """Return the batched linear velocity from the physics backend."""
        return self.physics_actor.linear_velocity

    @linear_velocity.setter
    def linear_velocity(self, value: wp.array[wp.vec3f]) -> None:
        """Set the batched linear velocity on the physics backend."""
        self.set_linear_velocity(value)

    def set_linear_velocity(
        self, value: wp.array[wp.vec3f], env_idx: ArrayLike | None = None
    ) -> None:
        """Set linear velocity in the selected copies."""
        self.physics_actor.set_linear_velocity(value, env_idx)

    @property
    def angular_velocity(self) -> wp.array[wp.vec3f]:
        """Return the batched angular velocity from the physics backend."""
        return self.physics_actor.angular_velocity

    @angular_velocity.setter
    def angular_velocity(self, value: wp.array[wp.vec3f]) -> None:
        """Set the batched angular velocity on the physics backend."""
        self.set_angular_velocity(value)

    def set_angular_velocity(
        self, value: wp.array[wp.vec3f], env_idx: ArrayLike | None = None
    ) -> None:
        """Set angular velocity in the selected copies."""
        self.physics_actor.set_angular_velocity(value, env_idx)
