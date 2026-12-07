# Defines the backend-neutral articulation link interface.

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import warp as wp

from mani_skill.sim.core.entities.base_entity import BaseEntity

if TYPE_CHECKING:
    from mani_skill.sim.core.pose import Pose


class Link(BaseEntity, ABC):
    """One link of an articulation, batched over the parallel environments.

    A link's pose follows from its articulation's root pose and joint positions, so only
    the root link's pose can be set, through the articulation.
    """

    @property
    @abstractmethod
    def index(self) -> int:
        """Index of the link within its articulation."""

    @property
    @abstractmethod
    def parent_index(self) -> int:
        """Index of the parent link, or -1 for the root link."""

    @property
    def is_root(self) -> bool:
        """Whether this link is the root of its articulation."""
        return self.parent_index < 0

    @property
    @abstractmethod
    def pose(self) -> Pose:
        """World pose of the link in every environment."""

    @property
    @abstractmethod
    def linear_velocity(self) -> wp.array[wp.vec3f]:
        """Linear velocity of the link's center of mass in the world frame."""

    @property
    @abstractmethod
    def angular_velocity(self) -> wp.array[wp.vec3f]:
        """Angular velocity of the link in the world frame."""
