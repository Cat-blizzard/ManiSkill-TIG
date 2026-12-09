# Coordinates backend-independent scene construction across simulation backends.

from mani_skill.sim.core.base_sim import BaseSim
from mani_skill.sim.core.builders.actor import ActorBuilder
from mani_skill.sim.core.builders.articulation import ArticulationBuilder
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
        """
        Closes the scene. A backend shared by physics and rendering is closed once.
        """
        self.physics_sim.close()
        if self.render_sim is not self.physics_sim:
            self.render_sim.close()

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
