# Defines Empty-v1: a robot on a ground plane, for testing robots and controllers.

from collections.abc import Sequence
from typing import Any

from mani_skill.envs.base_env import BaseEnv, no_reset_options
from mani_skill.envs.registry import register_env
from mani_skill.sim.core.pose import Pose
from mani_skill.sim.newton.sim import NewtonSimConfig
from mani_skill.sim.newton.steel import SteelSimConfig


@register_env("Empty-v1")
class EmptyEnv(BaseEnv):
    """A robot (Panda by default) at the origin on a ground plane, as in ManiSkill 3.

    Each episode starts at the robot's ``rest`` keyframe, held by its controller.
    """

    default_robot_uids = "panda"

    @property
    def _default_sim_config(self) -> NewtonSimConfig | SteelSimConfig:
        if self.backend.physics_backend == "newton.steel":
            return SteelSimConfig()
        return NewtonSimConfig()

    def _load_agent(self, initial_agent_poses: Any = None) -> None:
        super()._load_agent(
            Pose() if initial_agent_poses is None else initial_agent_poses
        )

    def _load_scene(self) -> None:
        builder = self.scene.create_actor_builder()
        builder.add_plane_collision()
        builder.add_plane_visual(width=0.0, length=0.0)
        self.ground = builder.build_shared_static(name="ground")

    @no_reset_options
    def _initialize_episode(
        self,
        env_idx: Sequence[int] | None = None,
        options: dict[str, Any] | None = None,
    ) -> None:
        if self.agent is None:
            return
        rest = self.agent.keyframes.get("rest")
        self.agent.reset(None if rest is None else rest.qpos, env_idx)
