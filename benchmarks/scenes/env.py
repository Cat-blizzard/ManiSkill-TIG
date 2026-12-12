"""A benchmark scene as data, the MS4 environment that builds it, and its JSON export
for the ManiSkill 3 side (``benchmarks/ms3/parity_env.py`` builds the same scene).

A scene has an optional robot (a registered uid, root raised so the arm never reaches
the ground, episodes starting at its ``rest`` keyframe), an optional ground plane,
URDF files that each side loads with its own loader, and actors and articulations made
by factory functions from MS4 builders.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from benchmarks.common.records_io import actor_to_json, articulation_to_json, to_json
from mani_skill.envs.base_env import BaseEnv
from mani_skill.sim.core.builders.actor import ActorBuilder
from mani_skill.sim.core.builders.articulation import ArticulationBuilder
from mani_skill.sim.core.builders.records import PoseRecord, Vector3
from mani_skill.sim.core.entities.actor import Actor
from mani_skill.sim.core.entities.articulation import Articulation
from mani_skill.sim.core.pose import Pose
from mani_skill.sim.newton.sim import NewtonSimConfig
from mani_skill.sim.newton.steel import SteelSimConfig

ROBOT_ROOT_HEIGHT = 0.5
"""The robot root is raised so the comparison sequences never reach the ground (M1)."""

ActorFactory = Callable[[Callable[[], ActorBuilder]], list[ActorBuilder]]
"""Makes the scene's actor builders from a builder constructor. Each builder's
``body_type`` and ``name`` say how to build it."""
ArticulationFactory = Callable[
    [Callable[[], ArticulationBuilder]], list[ArticulationBuilder]
]
"""Makes the scene's articulation builders (built with a fixed root link)."""


@dataclass(frozen=True)
class UrdfSpec:
    """A URDF file loaded by each side's own loader."""

    name: str
    path: str
    pose: PoseRecord = PoseRecord()
    fix_root_link: bool = True
    disable_self_collisions: bool = False


@dataclass(frozen=True)
class MjcfSpec:
    """An MJCF file holding one articulation, loaded by each side's own loader."""

    name: str
    path: str
    """The file ManiSkill 3 reads."""
    ms4_path: str | None = None
    """The file MS4 reads when it is not ``path`` (a copy MuJoCo can compile)."""


def _no_actors(_: Callable[[], ActorBuilder]) -> list[ActorBuilder]:
    return []


def _no_articulations(
    _: Callable[[], ArticulationBuilder],
) -> list[ArticulationBuilder]:
    return []


@dataclass(frozen=True)
class SceneSpec:
    """What a benchmark scene contains."""

    name: str
    robot: str | None = None
    robot_position: Vector3 = (0.0, 0.0, ROBOT_ROOT_HEIGHT)
    ground: bool = True
    urdfs: tuple[UrdfSpec, ...] = ()
    mjcfs: tuple[MjcfSpec, ...] = ()
    actors: ActorFactory = _no_actors
    articulations: ArticulationFactory = _no_articulations
    sim_freq: int = 240
    control_freq: int = 60
    extra: dict[str, Any] = field(default_factory=lambda: dict[str, Any]())

    def to_json(self) -> dict[str, Any]:
        """Export the scene for ``benchmarks/ms3/run.py``."""
        return {
            "schema": 1,
            "name": self.name,
            "sim": {"sim_freq": self.sim_freq, "control_freq": self.control_freq},
            "robot": (
                None
                if self.robot is None
                else {
                    "uid": self.robot,
                    "position": list(self.robot_position),
                    "init": "rest",
                }
            ),
            "ground": self.ground,
            "urdfs": [
                {
                    "name": urdf.name,
                    "path": urdf.path,
                    "pose": to_json(urdf.pose),
                    "fix_root_link": urdf.fix_root_link,
                    "disable_self_collisions": urdf.disable_self_collisions,
                }
                for urdf in self.urdfs
            ],
            "mjcfs": [{"name": mjcf.name, "path": mjcf.path} for mjcf in self.mjcfs],
            "actors": [actor_to_json(b) for b in self.actors(ActorBuilder)],
            "articulations": [
                {**articulation_to_json(b), "fix_root_link": True}
                for b in self.articulations(ArticulationBuilder)
            ],
        }


def _build_actor(builder: ActorBuilder) -> Actor:
    if builder.body_type == "static":
        return builder.build_static(builder.name)
    if builder.body_type == "kinematic":
        return builder.build_kinematic(builder.name)
    return builder.build(builder.name)


class ParityEnv(BaseEnv):
    """An MS4 environment built from a :class:`SceneSpec`."""

    def __init__(
        self,
        spec: SceneSpec,
        *,
        num_envs: int = 1,
        device: str = "cuda",
        sim_config: NewtonSimConfig | SteelSimConfig | None = None,
        control_mode: str | None = None,
    ) -> None:
        """Build the scene.

        Args:
            spec: The scene.
            num_envs: Number of parallel worlds.
            device: ``cuda`` or ``cpu``.
            sim_config: Overrides the scene's frequencies with a full configuration.
            control_mode: The robot's control mode; its default if None.
        """
        self.spec = spec
        self.on_episode_start: Callable[[ParityEnv], None] | None = None
        """Called at the end of every episode reset, to set a start other than rest."""
        self.urdf_articulations: dict[str, Articulation] = {}
        self.mjcf_articulations: dict[str, Articulation] = {}
        self.parity_actors: dict[str, Actor] = {}
        self.parity_articulations: dict[str, Articulation] = {}
        solver = "steel" if isinstance(sim_config, SteelSimConfig) else "mj_warp"
        super().__init__(
            obs_mode="none",
            reward_mode="none",
            num_envs=num_envs,
            physics_backend=f"newton.{solver}:{device}",
            render_backend=f"newton.warp:{device}",
            robot_uids=spec.robot,
            control_mode=control_mode,
            sim_config=sim_config,
        )

    @property
    def _default_sim_config(self) -> NewtonSimConfig:
        return NewtonSimConfig(
            sim_freq=self.spec.sim_freq, control_freq=self.spec.control_freq
        )

    def _load_agent(self, initial_agent_poses: Any = None) -> None:
        super()._load_agent(Pose(self.spec.robot_position))

    def _load_scene(self) -> None:
        if self.spec.ground:
            # Empty-v1 uses one infinite plane shared by all worlds.
            builder = self.scene.create_actor_builder()
            builder.add_plane_collision()
            builder.build_shared_static(name="ground")
        self.urdf_articulations = {}
        for urdf in self.spec.urdfs:
            loader = self.scene.create_urdf_loader()
            loader.fix_root_link = urdf.fix_root_link
            loader.disable_self_collisions = urdf.disable_self_collisions
            builder = loader.load_file_as_articulation_builder(urdf.path)
            builder.set_initial_pose(Pose(urdf.pose.position, q=urdf.pose.orientation))
            builder.set_name(urdf.name)
            self.urdf_articulations[urdf.name] = builder.build(
                fix_root_link=urdf.fix_root_link
            )
        self.mjcf_articulations = {}
        for mjcf in self.spec.mjcfs:
            loader = self.scene.create_mjcf_loader()
            loader.name = mjcf.name
            builder = loader.load_file_as_articulation_builder(
                mjcf.ms4_path or mjcf.path
            )
            self.mjcf_articulations[mjcf.name] = builder.build(mjcf.name)
        self.parity_actors = {
            builder.name: _build_actor(builder)
            for builder in self.spec.actors(self.scene.create_actor_builder)
        }
        self.parity_articulations = {
            builder.name: builder.build(fix_root_link=True)
            for builder in self.spec.articulations(
                self.scene.create_articulation_builder
            )
        }

    def _initialize_episode(
        self,
        env_idx: Sequence[int] | None = None,
        options: dict[str, Any] | None = None,
    ) -> None:
        if (
            self.on_episode_start is not None
            and env_idx is not None
            and len(env_idx) != self.num_envs
        ):
            raise ValueError(
                "the benchmark start callback initializes a complete batch"
            )
        if self.agent is not None:
            rest = self.agent.keyframes.get("rest")
            self.agent.reset(None if rest is None else rest.qpos, env_idx)
        if self.on_episode_start is not None:
            self.on_episode_start(self)
