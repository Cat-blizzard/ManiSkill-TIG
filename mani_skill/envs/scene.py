# Coordinates backend-independent scene construction across simulation backends.

import numpy as np
from numpy.typing import NDArray

from mani_skill.sim.core.base_sim import BaseSim
from mani_skill.sim.core.builders.actor import ActorBuilder
from mani_skill.sim.core.builders.articulation import ArticulationBuilder
from mani_skill.sim.core.entities.actor import Actor
from mani_skill.sim.core.entities.link import Link
from mani_skill.sim.core.loaders.mjcf import MJCFLoader
from mani_skill.sim.core.loaders.urdf import URDFLoader
from mani_skill.sim.core.loaders.usd import USDLoader


class ManiSkillScene:
    physics_sim: BaseSim
    render_sim: BaseSim

    def __init__(
        self,
        *,
        physics_sim: BaseSim,
        render_sim: BaseSim,
    ) -> None:
        self.physics_sim = physics_sim
        self.render_sim = render_sim

    def close(self) -> None:
        """Attempt both backends even if one fails, closing a shared backend once."""
        try:
            self.physics_sim.close()
        finally:
            if self.render_sim is not self.physics_sim:
                self.render_sim.close()

    def get_pairwise_contact_forces(
        self, first: Actor | Link, second: Actor | Link
    ) -> NDArray[np.float32]:
        """Return the force on the first entity from the second, one row per world."""
        return self.physics_sim.get_pairwise_contact_forces(first, second)

    def create_actor_builder(self) -> ActorBuilder:
        """Create a backend-agnostic actor builder for this scene."""
        return ActorBuilder(scene=self)

    def create_urdf_loader(self) -> URDFLoader:
        """Create a URDF loader whose builders are built in this scene."""
        return URDFLoader(scene=self)

    def create_mjcf_loader(self) -> MJCFLoader:
        """Create an MJCF loader whose builders are built in this scene."""
        return MJCFLoader(scene=self)

    def create_usd_loader(self) -> USDLoader:
        """Create a USD loader whose builders are built in this scene."""
        return USDLoader(scene=self)

    def create_articulation_builder(self) -> ArticulationBuilder:
        """Create a backend-agnostic articulation builder for this scene."""
        return ArticulationBuilder(scene=self)
