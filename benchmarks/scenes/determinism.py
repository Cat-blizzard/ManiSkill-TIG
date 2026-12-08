"""Layer 4 scenes (design 4.1): whether one backend reproduces its own results.

- D1: an undriven Panda hanging from a fixed root, swinging under gravity with no
  contact at all. Only joint constraints; chaotic, so differences grow fastest.
- D2: an undriven Panda on the ground collapsing onto three stacked cubes. Contacts
  and chaos.
- D3: a Panda under ``pd_joint_pos`` holding a cube between its open fingers on a
  pedestal; the fingers close on it at 0.2 s and the arm then follows M1's S3 targets
  (joints 1 and 4 jump 1.2 rad at 0.5 s). Drives and contacts, as in a real task.

The reference world starts from the reference state; every other world starts from a
perturbed state drawn from a generator seeded by the world's index, so a world's
content does not depend on how many worlds there are or where the reference sits.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks.common.run_info import REPO
from benchmarks.scenes.env import SceneSpec, UrdfSpec
from mani_skill.sim.core.builders.actor import ActorBuilder
from mani_skill.sim.core.builders.records import PoseRecord
from mani_skill.sim.core.pose import Pose

Array = np.ndarray[Any, Any]

PANDA_URDF = REPO / "mani_skill" / "assets" / "robots" / "panda" / "panda_v2.urdf"
STEPS = 180
"""Control steps of one run (3 s at 60 Hz), as M1's S3."""
CHECK_STEPS = (1, 10, 60, 180)
"""Control steps at which differences are reported (design 4.5)."""
CUBE_HALF = 0.02
PANDA_PRISMATIC = (7, 8)

# The Panda's rest keyframe raised 0.5 m (ParityEnv): hand TCP at (0.61501, 0,
# 0.66978), pointing down, fingers open 0.04 m each (measured with MS4's FK).
D3_TCP = (0.61501, 0.0, 0.66978)
D3_GRIPPER_CLOSES = 0.2
"""Seconds after which D3's gripper target is closed (S3 itself keeps it open)."""


@dataclass(frozen=True)
class InitialState:
    """Start of every world: the tracked articulation's joint positions and each free
    actor's pose (position and xyzw quaternion), one row per world."""

    qpos: Array
    actor_poses: dict[str, Array] = field(default_factory=lambda: dict[str, Array]())

    def to_json(self) -> dict[str, Any]:
        return {
            "qpos": self.qpos.tolist(),
            "actor_poses": {k: v.tolist() for k, v in self.actor_poses.items()},
        }


@dataclass(frozen=True)
class DeterminismScene:
    """A layer 4 scene and how to start and drive it."""

    name: str
    spec: SceneSpec
    tracked: str
    """``robot`` for the agent's articulation, else the name of a URDF articulation."""
    free_actors: tuple[str, ...]
    reference: InitialState
    """The reference state, one row."""
    qpos_noise: float
    """Half width of the uniform noise added to every joint in the other worlds."""
    position_noise: float
    """Half width of the uniform noise added to each free actor's x and y."""
    actions: Array | None = None
    """``(STEPS, action_dim)`` for ``pd_joint_pos``, or None for no robot."""
    control_mode: str | None = None


def _cube_actors(
    poses: list[tuple[float, float, float]], pedestal: bool
) -> Callable[[Callable[[], ActorBuilder]], list[ActorBuilder]]:
    def make(new: Callable[[], ActorBuilder]) -> list[ActorBuilder]:
        builders: list[ActorBuilder] = []
        for k, p in enumerate(poses):
            builder = new()
            builder.set_name(f"cube{k}")
            builder.add_box_collision(half_size=(CUBE_HALF, CUBE_HALF, CUBE_HALF))
            builder.set_initial_pose(Pose(p))
            builders.append(builder)
        if pedestal:
            top = D3_TCP[2] - CUBE_HALF
            builder = new()
            builder.set_name("pedestal")
            builder.add_box_collision(half_size=(0.05, 0.05, top / 2))
            builder.set_initial_pose(Pose((D3_TCP[0], D3_TCP[1], top / 2)))
            builder.body_type = "static"  # pyright: ignore[reportAttributeAccessIssue]
            builders.append(builder)
        return builders

    return make


def _identity_rows(poses: list[tuple[float, float, float]]) -> dict[str, Array]:
    return {
        f"cube{k}": np.array([[*p, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32)
        for k, p in enumerate(poses)
    }


def d1() -> DeterminismScene:
    rest = [0.0, math.pi / 8, 0.0, -5 * math.pi / 8, 0.0, 3 * math.pi / 4, math.pi / 4]
    return DeterminismScene(
        name="D1",
        spec=SceneSpec(
            name="det_d1",
            ground=False,
            urdfs=(
                UrdfSpec(
                    name="panda",
                    path=str(PANDA_URDF),
                    pose=PoseRecord(position=(0.0, 0.0, 1.0)),
                    disable_self_collisions=True,
                ),
            ),
        ),
        tracked="panda",
        free_actors=(),
        reference=InitialState(qpos=np.array([[*rest, 0.04, 0.04]], np.float32)),
        qpos_noise=0.05,
        position_noise=0.0,
    )


D2_CUBES = [(0.45 + 0.01 * k, 0.003 * k, 0.03 + 0.045 * k) for k in range(3)]


def d2() -> DeterminismScene:
    arm = [0.0, 0.6, 0.0, -1.6, 0.0, 2.2, 0.8]
    return DeterminismScene(
        name="D2",
        spec=SceneSpec(
            name="det_d2",
            ground=True,
            urdfs=(
                UrdfSpec(
                    name="panda",
                    path=str(PANDA_URDF),
                    disable_self_collisions=True,
                ),
            ),
            actors=_cube_actors(D2_CUBES, pedestal=False),
        ),
        tracked="panda",
        free_actors=("cube0", "cube1", "cube2"),
        reference=InitialState(
            qpos=np.array([[*arm, 0.04, 0.04]], np.float32),
            actor_poses=_identity_rows(D2_CUBES),
        ),
        qpos_noise=0.02,
        position_noise=0.003,
    )


def d3_actions(sequence: Path) -> Array:
    """M1's Panda S3 arm targets with the gripper target closed after 0.2 s."""
    actions = np.load(sequence)["actions"].astype(np.float32)[:STEPS]
    t = np.arange(len(actions)) / 60
    actions[:, -1] = np.where(t >= D3_GRIPPER_CLOSES, -1.0, 1.0)
    return actions


def d3(sequence: Path) -> DeterminismScene:
    rest = [0.0, math.pi / 8, 0.0, -5 * math.pi / 8, 0.0, 3 * math.pi / 4, math.pi / 4]
    cube = [D3_TCP]
    return DeterminismScene(
        name="D3",
        spec=SceneSpec(
            name="det_d3",
            robot="panda",
            ground=True,
            actors=_cube_actors(cube, pedestal=True),
        ),
        tracked="robot",
        free_actors=("cube0",),
        reference=InitialState(
            qpos=np.array([[*rest, 0.04, 0.04]], np.float32),
            actor_poses=_identity_rows(cube),
        ),
        qpos_noise=0.005,
        position_noise=0.002,
        actions=d3_actions(sequence),
        control_mode="pd_joint_pos",
    )


def initial_state(
    scene: DeterminismScene, num_envs: int, reference_world: int, identical: bool
) -> InitialState:
    """Every world's start: the reference in ``reference_world`` (in every world if
    ``identical``), a perturbed state drawn with seed = world index elsewhere."""
    qpos = np.repeat(scene.reference.qpos, num_envs, axis=0)
    poses = {
        k: np.repeat(v, num_envs, axis=0)
        for k, v in scene.reference.actor_poses.items()
    }
    if not identical:
        for world in range(num_envs):
            if world == reference_world:
                continue
            rng = np.random.default_rng(world)
            qpos[world] += rng.uniform(
                -scene.qpos_noise, scene.qpos_noise, qpos.shape[1]
            ).astype(np.float32)
            for name in scene.free_actors:
                poses[name][world, :2] += rng.uniform(
                    -scene.position_noise, scene.position_noise, 2
                ).astype(np.float32)
    # Keep the Panda fingers inside their limits [0, 0.04].
    qpos[:, list(PANDA_PRISMATIC)] = np.clip(qpos[:, list(PANDA_PRISMATIC)], 0.0, 0.04)
    return InitialState(qpos=qpos, actor_poses=poses)
