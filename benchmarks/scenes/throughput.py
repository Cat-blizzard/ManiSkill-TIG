"""Speed benchmark scenes (design 5.1), laid out as ManiSkill 3's PickCube: table top at
z = 0, the Panda's root at (-0.615, 0, 0), 2 cm half-size cubes. The table is a static
box on both sides (PickCube's is kinematic; MS4 builds kinematic bodies with a weld,
which costs time that is not physics); there is no ground, which nothing would touch.

- T1: the Panda alone (no table, no ground), joint targets following sines; no contact.
- T2: Panda, table and one cube; the hand circles 8 cm above the cube. Few contacts
  (the cube resting on the table).
- T3: Panda, table and a stack of three cubes; the closed gripper presses on the top
  cube and sweeps across it. Many contacts.

Every world gets the same motion with its own phase, so worlds do not move in step.
Joint targets for T2 and T3 come from inverse kinematics on the Panda's DH model, whose
rest pose matches MS4's forward kinematics (``tests/parity/test_throughput_scenes.py``).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from benchmarks.scenes.env import SceneSpec
from mani_skill.sim.core.builders.actor import ActorBuilder
from mani_skill.sim.core.pose import Pose

Array = np.ndarray

ROBOT_POSITION = (-0.615, 0.0, 0.0)
TABLE_HALF = (2.418 / 2, 1.209 / 2, 0.9196830002 / 2)
TABLE_CENTER = (-0.12, 0.0, -TABLE_HALF[2])
CUBE_HALF = 0.02
PERIOD = 120
"""Control steps of one motion period (2 s at 60 Hz); actions repeat with it."""
REST = (0.0, math.pi / 8, 0.0, -5 * math.pi / 8, 0.0, 3 * math.pi / 4, math.pi / 4)
NUM_ENVS = (1, 16, 64, 256, 1024, 4096)
QUICK_NUM_ENVS = (1, 1024, 4096)

# Panda, modified DH (Craig): a, d, alpha per joint; then the flange and the TCP.
_DH = (
    (0.0, 0.333, 0.0),
    (0.0, 0.0, -math.pi / 2),
    (0.0, 0.316, math.pi / 2),
    (0.0825, 0.0, math.pi / 2),
    (-0.0825, 0.384, -math.pi / 2),
    (0.0, 0.0, math.pi / 2),
    (0.088, 0.0, math.pi / 2),
)
_FLANGE = 0.107
_TCP = 0.1034


def _dh(a: float, d: float, alpha: float, theta: float) -> Array:
    ca, sa, ct, st = math.cos(alpha), math.sin(alpha), math.cos(theta), math.sin(theta)
    return np.array(
        [
            [ct, -st, 0.0, a],
            [st * ca, ct * ca, -sa, -d * sa],
            [st * sa, ct * sa, ca, d * ca],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )


def panda_tcp(q: Array) -> tuple[Array, Array]:
    """TCP position and rotation matrix relative to the Panda's root."""
    m = np.eye(4)
    for (a, d, alpha), theta in zip(_DH, q[:7], strict=True):
        m = m @ _dh(a, d, alpha, float(theta))
    m = m @ _dh(0.0, _FLANGE + _TCP, 0.0, 0.0)
    return m[:3, 3].copy(), m[:3, :3].copy()


def panda_ik(position: Array, start: Array, iterations: int = 100) -> Array:
    """Arm joints that put the TCP at ``position`` (relative to the root) pointing
    straight down with the rest pose's yaw, by damped least squares from ``start``."""
    q = np.asarray(start, dtype=np.float64).copy()
    _, rest_rotation = panda_tcp(np.asarray(REST))

    def error(q: Array) -> Array:
        p, r = panda_tcp(q)
        rotation = r @ rest_rotation.T
        angle_axis = 0.5 * np.array(
            [
                rotation[2, 1] - rotation[1, 2],
                rotation[0, 2] - rotation[2, 0],
                rotation[1, 0] - rotation[0, 1],
            ]
        )
        return np.concatenate([p - position, angle_axis])

    for _ in range(iterations):
        e = error(q)
        if np.abs(e).max() < 1e-9:
            break
        jacobian = np.empty((6, 7))
        for j in range(7):
            dq = np.zeros(7)
            dq[j] = 1e-7
            jacobian[:, j] = (error(q + dq) - e) / 1e-7
        q -= jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + 1e-8 * np.eye(6), e)
    return q


def _to_root(world: tuple[float, float, float]) -> Array:
    return np.asarray(world) - np.asarray(ROBOT_POSITION)


@dataclass(frozen=True)
class ThroughputScene:
    """A speed scene: what it contains and the action of each world at each step."""

    name: str
    spec: SceneSpec
    actions: Callable[[int], Array]
    """``num_envs -> (PERIOD, num_envs, 8)`` float32 ``pd_joint_pos`` actions."""


def _phases(num_envs: int) -> Array:
    """Each world's offset into the motion, in control steps."""
    return (np.arange(num_envs) * 37) % PERIOD


def _per_world(motion: Array, num_envs: int) -> Array:
    """``(PERIOD, 8)`` -> ``(PERIOD, num_envs, 8)``, world w shifted by its phase."""
    index = (np.arange(PERIOD)[:, None] + _phases(num_envs)[None, :]) % PERIOD
    return motion[index].astype(np.float32)


def t1_motion() -> Array:
    t = np.arange(PERIOD) / 60
    amplitude = np.linspace(0.2, 0.4, 7)
    harmonics = np.array([1, 2, 1, 2, 3, 1, 2])  # whole periods in 2 s
    arm = np.asarray(REST) + amplitude * np.sin(
        2 * math.pi * harmonics * t[:, None] / 2.0 + 0.7 * np.arange(7)
    )
    return np.concatenate([arm, np.ones((PERIOD, 1))], axis=1)


def _ik_path(points: Array, gripper: float) -> Array:
    q = np.asarray(REST, dtype=np.float64)
    rows: list[Array] = []
    for p in points:
        q = panda_ik(p, q)
        rows.append(q.copy())
    arm = np.array(rows)
    return np.concatenate([arm, np.full((len(arm), 1), gripper)], axis=1)


def t2_motion() -> Array:
    """The TCP circles (radius 5 cm) 8 cm above the cube's top; gripper open."""
    t = np.arange(PERIOD) / PERIOD * 2 * math.pi
    top = 2 * CUBE_HALF
    points = np.stack(
        [0.05 * np.cos(t), 0.05 * np.sin(t), np.full_like(t, top + 0.08)], axis=1
    )
    return _ik_path(np.array([_to_root(tuple(p)) for p in points]), 1.0)


T3_TCP_ABOVE_TOP = 0.005
"""Height of T3's TCP target above the stack's top face (m). The closed fingertips reach
about 9 mm below the TCP, so the target is about 4 mm into the top cube and the drives
press on it."""


def t3_motion() -> Array:
    """The closed fingertips press on the top of the 3-cube stack while the TCP target
    sweeps 3 cm to each side."""
    t = np.arange(PERIOD) / PERIOD * 2 * math.pi
    top = 6 * CUBE_HALF
    points = np.stack(
        [np.zeros_like(t), 0.03 * np.sin(t), np.full_like(t, top + T3_TCP_ABOVE_TOP)],
        axis=1,
    )
    return _ik_path(np.array([_to_root(tuple(p)) for p in points]), -1.0)


def _table_and_cubes(
    count: int,
) -> Callable[[Callable[[], ActorBuilder]], list[ActorBuilder]]:
    def make(new: Callable[[], ActorBuilder]) -> list[ActorBuilder]:
        builders: list[ActorBuilder] = []
        table = new()
        table.set_name("table")
        table.add_box_collision(half_size=TABLE_HALF)
        table.set_initial_pose(Pose(TABLE_CENTER))
        table.body_type = "static"  # pyright: ignore[reportAttributeAccessIssue]
        builders.append(table)
        for k in range(count):
            cube = new()
            cube.set_name(f"cube{k}")
            cube.add_box_collision(half_size=(CUBE_HALF, CUBE_HALF, CUBE_HALF))
            cube.set_initial_pose(Pose((0.0, 0.0, CUBE_HALF * (1 + 2 * k))))
            builders.append(cube)
        return builders

    return make


def scenes() -> tuple[ThroughputScene, ...]:
    """T1, T2, T3."""
    t1, t2, t3 = t1_motion(), t2_motion(), t3_motion()
    return (
        ThroughputScene(
            "T1",
            SceneSpec(
                name="speed_t1",
                robot="panda",
                robot_position=(0.0, 0.0, 0.0),
                ground=False,
            ),
            lambda n: _per_world(t1, n),
        ),
        ThroughputScene(
            "T2",
            SceneSpec(
                name="speed_t2",
                robot="panda",
                robot_position=ROBOT_POSITION,
                ground=False,
                actors=_table_and_cubes(1),
            ),
            lambda n: _per_world(t2, n),
        ),
        ThroughputScene(
            "T3",
            SceneSpec(
                name="speed_t3",
                robot="panda",
                robot_position=ROBOT_POSITION,
                ground=False,
                actors=_table_and_cubes(3),
            ),
            lambda n: _per_world(t3, n),
        ),
    )
