# Defines Empty-v1: a robot on a ground plane, for testing robots and controllers.

from typing import Any

from mani_skill.envs.base_env import BaseEnv
from mani_skill.envs.registry import register_env
from mani_skill.sim.core.pose import Pose
from mani_skill.sim.newton.sim import NewtonSimConfig


@register_env("Empty-v1")
class EmptyEnv(BaseEnv):
    """A robot (Panda by default) at the origin on a ground plane, as in ManiSkill 3.

    Each episode starts at the robot's ``rest`` keyframe, held by its controller.
    """

    default_robot_uids = "panda"

    @property
    def _default_sim_config(self) -> NewtonSimConfig:
        return NewtonSimConfig()

    def _load_agent(self, initial_agent_poses: Any = None) -> None:
        super()._load_agent(
            Pose() if initial_agent_poses is None else initial_agent_poses
        )

    def _load_scene(self) -> None:
        builder = self.scene.create_actor_builder()
        builder.add_plane_collision()
        builder.add_plane_visual(width=0.0, length=0.0)
        builder.set_scene_idxs([0])
        self.ground = builder.build_static(name="ground")

    def _initialize_episode(self) -> None:
        if self.agent is None:
            return
        rest = self.agent.keyframes.get("rest")
        self.agent.reset(None if rest is None else rest.qpos)
