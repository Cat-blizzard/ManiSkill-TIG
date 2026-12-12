"""Layer 2's first scenes (Goal 5 design 2.1-2.4): free fall, a cube at rest, a cube on
a slope, and stacks of cubes. Every shape has an explicit material and every mass comes
from a density, so neither MS4's default friction nor its handling of an actor's
explicit mass enters (layer 1 known differences). ManiSkill 3 sets PhysX's default body
damping to 0 (``zero_actor_damping``).

The scenes run at 240/60 Hz with no robot and no action. Each side records, per
control step, world 0's position, orientation (xyzw), linear and angular velocity of
every free cube, and the largest distance of any world's cube from world 0's.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal, cast

import numpy as np
import warp as wp

from benchmarks.scenes.env import ParityEnv, SceneSpec
from mani_skill.sim.core.builders.actor import ActorBuilder
from mani_skill.sim.core.builders.records import PhysicalMaterialRecord
from mani_skill.sim.core.pose import Pose
from mani_skill.sim.newton.sim import NewtonSimConfig
from mani_skill.sim.newton.steel import SteelSimConfig

Array = np.ndarray[Any, Any]
Kind = Literal["fall", "rest", "incline", "stack"]

GRAVITY = 9.81
HALF = 0.02
"""Cube half size, as ManiSkill 3's tabletop tasks."""
FRICTION = 0.5
DENSITY = 1000.0
SIM_FREQ = 240
CONTROL_FREQ = 60
FALL_START = (0.0, 0.0, 2.0)
FALL_VELOCITY = (0.5, 0.0, 1.0)
FALL_SPIN = (0.0, 0.0, 3.0)
"""About z. The cube's inertia is isotropic, so the spin stays constant."""
FALL_CHECK_STEPS = (1, 10, 60)
SETTLE_S = 0.5
"""Rest: speeds count after this time."""
FIT_WINDOW_S = (0.25, 1.0)
"""Incline: the acceleration is fitted to the slide in this window."""
INCLINE_HALF = (5.0, 0.5, 0.05)
INCLINE_START = -4.5
"""Distance of the cube from the slope's centre, uphill, along the slope."""
TOPPLE_OFFSET = 0.02
"""A stack has toppled when a cube is this far from the one below it, in xy."""


@dataclass(frozen=True)
class BasicCase:
    """One scene run."""

    name: str
    kind: Kind
    steps: int
    """Control steps."""
    cubes: tuple[str, ...]
    spec: SceneSpec
    angle_deg: float = 0.0
    """Incline: slope angle."""
    friction: tuple[float, float] = (FRICTION, FRICTION)
    """Incline: cube and slope friction."""
    expected: Literal["hold", "slide", "record"] = "hold"
    """Incline: whether the cube must hold, slide, or is only recorded."""
    start_velocity: dict[str, tuple[float, ...]] = field(
        default_factory=lambda: dict[str, tuple[float, ...]]()
    )
    """Linear and angular velocity (6 values) per cube at the start."""


def _material(friction: float) -> PhysicalMaterialRecord:
    return PhysicalMaterialRecord(
        static_friction=friction, dynamic_friction=friction, restitution=0.0
    )


def _cube(
    new: Callable[[], ActorBuilder],
    name: str,
    position: tuple[float, float, float],
    orientation: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
    density: float = DENSITY,
    friction: float = FRICTION,
) -> ActorBuilder:
    builder = new()
    builder.set_name(name)
    builder.add_box_collision(
        half_size=(HALF, HALF, HALF), material=_material(friction), density=density
    )
    builder.set_initial_pose(Pose(position, q=orientation))
    return builder


def _static(builder: ActorBuilder) -> ActorBuilder:
    builder.body_type = "static"  # pyright: ignore[reportAttributeAccessIssue]
    return builder


def _ground(new: Callable[[], ActorBuilder]) -> ActorBuilder:
    builder = new()
    builder.set_name("ground")
    builder.add_plane_collision(material=_material(FRICTION))
    return _static(builder)


def slope_rotation(angle_deg: float) -> tuple[float, float, float, float]:
    """The slope's orientation (xyzw): a rotation about y, so its downhill direction is
    (cos a, 0, -sin a)."""
    half = math.radians(angle_deg) / 2
    return (0.0, math.sin(half), 0.0, math.cos(half))


def downhill(angle_deg: float) -> Array:
    a = math.radians(angle_deg)
    return np.array([math.cos(a), 0.0, -math.sin(a)])


def _incline_start(angle_deg: float) -> tuple[float, float, float]:
    """The cube's centre: on the slope's top face, ``INCLINE_START`` along it."""
    a = math.radians(angle_deg)
    normal = np.array([math.sin(a), 0.0, math.cos(a)])
    p = INCLINE_START * downhill(angle_deg) + (INCLINE_HALF[2] + HALF) * normal
    return (float(p[0]), float(p[1]), float(p[2]))


def fall_case() -> BasicCase:
    def actors(new: Callable[[], ActorBuilder]) -> list[ActorBuilder]:
        return [_cube(new, "cube", FALL_START)]

    spec = SceneSpec(name="basic_fall", ground=False, actors=actors)
    return BasicCase(
        name="fall",
        kind="fall",
        steps=60,
        cubes=("cube",),
        spec=spec,
        start_velocity={"cube": (*FALL_VELOCITY, *FALL_SPIN)},
    )


def rest_case(mass: float) -> BasicCase:
    density = mass / (2 * HALF) ** 3

    def actors(new: Callable[[], ActorBuilder]) -> list[ActorBuilder]:
        return [_ground(new), _cube(new, "cube", (0.0, 0.0, HALF), density=density)]

    spec = SceneSpec(name=f"basic_rest_{mass:g}kg", ground=False, actors=actors)
    return BasicCase(
        name=f"rest {mass:g} kg", kind="rest", steps=600, cubes=("cube",), spec=spec
    )


def incline_case(
    angle_deg: float,
    friction: tuple[float, float] = (FRICTION, FRICTION),
    expected: Literal["hold", "slide", "record"] | None = None,
) -> BasicCase:
    rotation = slope_rotation(angle_deg)

    def actors(new: Callable[[], ActorBuilder]) -> list[ActorBuilder]:
        slope = new()
        slope.set_name("slope")
        slope.add_box_collision(half_size=INCLINE_HALF, material=_material(friction[1]))
        slope.set_initial_pose(Pose((0.0, 0.0, 0.0), q=rotation))
        cube = _cube(
            new, "cube", _incline_start(angle_deg), rotation, friction=friction[0]
        )
        return [_static(slope), cube]

    mixed = friction[0] != friction[1]
    if expected is None and mixed:
        # PhysX and MuJoCo combine the two materials differently.
        expected = "record"
    if expected is None:
        holds = math.tan(math.radians(angle_deg)) < friction[1]
        expected = "hold" if holds else "slide"
    name = f"incline {angle_deg:g} deg" + (
        f", cube {friction[0]:g} on slope {friction[1]:g}" if mixed else ""
    )
    spec = SceneSpec(name=f"basic_incline_{angle_deg:g}", ground=False, actors=actors)
    return BasicCase(
        name=name,
        kind="incline",
        steps=120,
        cubes=("cube",),
        spec=spec,
        angle_deg=angle_deg,
        friction=friction,
        expected=expected,
    )


def stack_case(layers: int) -> BasicCase:
    names = tuple(f"cube{k}" for k in range(layers))

    def actors(new: Callable[[], ActorBuilder]) -> list[ActorBuilder]:
        cubes = [
            _cube(new, name, (0.0, 0.0, HALF + 2 * HALF * k))
            for k, name in enumerate(names)
        ]
        return [_ground(new), *cubes]

    spec = SceneSpec(name=f"basic_stack_{layers}", ground=False, actors=actors)
    return BasicCase(
        name=f"stack of {layers}", kind="stack", steps=600, cubes=names, spec=spec
    )


MIXED_FRICTION = (0.3, 0.8)
"""Cube and slope friction of the combination check: MS4 (MuJoCo) takes the larger,
0.8, so the cube holds at 33 degrees; PhysX averages to 0.55, so it slides."""


def all_cases() -> list[BasicCase]:
    """Every case, in report order."""
    return [
        fall_case(),
        rest_case(0.064),
        rest_case(1.0),
        *(incline_case(a) for a in (15.0, 25.0, 28.0, 35.0, 45.0)),
        incline_case(33.0, MIXED_FRICTION, "record"),
        stack_case(3),
        stack_case(5),
    ]


QUICK_CASES = ("fall", "rest 1 kg", "incline 25 deg", "incline 35 deg", "stack of 3")


@dataclass
class Trajectory:
    """One run, world 0: per control step (T+1 rows, the first is the start) and cube,
    position, xyzw orientation, linear and angular velocity; and per control step the
    largest distance of any world's cube from world 0's."""

    p: Array
    q: Array
    v: Array
    w: Array
    spread: Array

    def to_npz(self) -> dict[str, Array]:
        return {
            "p": self.p,
            "q": self.q,
            "v": self.v,
            "w": self.w,
            "spread": self.spread,
        }

    @staticmethod
    def from_npz(data: Any) -> Trajectory:
        return Trajectory(
            p=np.asarray(data["p"]),
            q=np.asarray(data["q"]),
            v=np.asarray(data["v"]),
            w=np.asarray(data["w"]),
            spread=np.asarray(data["spread"]),
        )


def run_ms4(
    case: BasicCase,
    num_envs: int,
    device: str,
    sim_config: NewtonSimConfig | SteelSimConfig | None = None,
) -> Trajectory:
    """Run a case in MS4 (``device``: cpu or cuda), every world from the same start;
    ``sim_config`` replaces the scene's 240/60 Hz configuration."""
    env = ParityEnv(case.spec, num_envs=num_envs, device=device, sim_config=sim_config)

    def start(e: ParityEnv) -> None:
        for name, velocity in case.start_velocity.items():
            actor = e.parity_actors[name]
            actor.linear_velocity = wp.array(
                [velocity[:3]], dtype=wp.vec3f, device="cpu"
            )
            actor.angular_velocity = wp.array(
                [velocity[3:]], dtype=wp.vec3f, device="cpu"
            )

    env.on_episode_start = start
    frames: list[tuple[Array, Array, Array, Array]] = []
    try:
        env.reset()
        actors = [env.parity_actors[name] for name in case.cubes]

        def frame() -> None:
            pose = [np.asarray(a.pose.numpy(), np.float32) for a in actors]
            frames.append(
                (
                    np.stack([x[:, :3] for x in pose], axis=1),
                    np.stack([x[:, 3:] for x in pose], axis=1),
                    np.stack(
                        [cast(Array, a.linear_velocity.numpy()) for a in actors], axis=1
                    ),
                    np.stack(
                        [cast(Array, a.angular_velocity.numpy()) for a in actors],
                        axis=1,
                    ),
                )
            )

        frame()
        for _ in range(case.steps):
            env.step(None)
            frame()
    finally:
        env.close()
    p = np.stack([f[0] for f in frames])  # (T+1, N, nb, 3)
    spread = np.linalg.norm(
        p.astype(np.float64) - p[:, :1].astype(np.float64), axis=-1
    ).max(axis=(1, 2))
    return Trajectory(
        p=p[:, 0],
        q=np.stack([f[1] for f in frames])[:, 0],
        v=np.stack([f[2] for f in frames])[:, 0].astype(np.float32),
        w=np.stack([f[3] for f in frames])[:, 0].astype(np.float32),
        spread=spread.astype(np.float32),
    )


def ms3_task(case: BasicCase) -> dict[str, Any]:
    """The ``task`` part of the ManiSkill 3 spec (``benchmarks/ms3/run.py trajectory``)."""
    return {
        "cubes": list(case.cubes),
        "steps": case.steps,
        "init": {
            "actor_velocities": {
                name: [list(velocity)] for name, velocity in case.start_velocity.items()
            }
        },
    }


def distance(a: Array, b: Array) -> float:
    """Euclidean distance, in float64."""
    d = np.asarray(a, np.float64) - np.asarray(b, np.float64)
    return math.sqrt(float((d * d).sum()))


def rotation_angle(q: Array, r: Array) -> Array:
    """Angle (rad) between xyzw quaternions, row by row: 2 atan2(|v|, |w|) of the
    relative rotation, as layer 4 measures it; exact also near zero."""
    q = q.astype(np.float64)
    r = r.astype(np.float64)
    qx, qw = q[..., :3], q[..., 3:]
    rx, rw = r[..., :3], r[..., 3:]
    w = (qw * rw + (qx * rx).sum(-1, keepdims=True))[..., 0]
    v = qw * rx - rw * qx - np.cross(qx, rx)
    return 2 * np.arctan2(np.linalg.norm(v, axis=-1), np.abs(w))


def fall_expected(steps: int) -> tuple[Array, Array, Array]:
    """Semi-implicit Euler in float64 after ``steps`` control steps: position,
    velocity, xyzw orientation."""
    dt = 1.0 / SIM_FREQ
    n = steps * (SIM_FREQ // CONTROL_FREQ)
    g = np.array([0.0, 0.0, -GRAVITY])
    v0 = np.array(FALL_VELOCITY)
    p = np.array(FALL_START) + v0 * n * dt + g * dt * dt * n * (n + 1) / 2
    v = v0 + g * n * dt
    angle = FALL_SPIN[2] * n * dt
    q = np.array([0.0, 0.0, math.sin(angle / 2), math.cos(angle / 2)])
    return p, v, q


def slide_acceleration(case: BasicCase, friction: float | None = None) -> float:
    """Coulomb: g (sin a - mu cos a), with the case's friction (equal on both shapes)
    unless another is given."""
    a = math.radians(case.angle_deg)
    mu = case.friction[0] if friction is None else friction
    return GRAVITY * (math.sin(a) - mu * math.cos(a))


def _incline_end(case: BasicCase, t: Trajectory) -> int:
    """First frame whose cube may extend beyond a slope edge."""
    p = t.p[:, 0].astype(np.float64)
    # The circumscribed sphere bounds the footprint at every orientation. Stop at
    # the first approach to an edge; subsequent free flight is not a sliding test.
    radius = math.sqrt(3) * HALF
    outside = (np.abs(p @ downhill(case.angle_deg)) + radius > INCLINE_HALF[0]) | (
        np.abs(p[:, 1]) + radius > INCLINE_HALF[1]
    )
    end = int(outside.argmax()) if outside.any() else len(p)
    if end == 0:
        raise ValueError("incline starts outside the supported slide")
    return end


def _unit_incline_quaternions(q: Array) -> Array:
    q = q.astype(np.float64)
    norm = np.linalg.norm(q, axis=1, keepdims=True)
    if (norm == 0).any():
        raise ValueError("zero quaternion in incline trajectory")
    return q / norm


def _incline_bad_exit(case: BasicCase, t: Trajectory) -> bool:
    """Detect loss of support other than passing the downhill edge."""
    tangent = downhill(case.angle_deg)
    normal = np.array([-tangent[2], 0, tangent[0]])
    axes = np.stack((tangent, np.array([0, 1, 0]), normal))
    centers = t.p[:, 0] @ axes.T
    q = _unit_incline_quaternions(t.q[:, 0])
    # Inverse rotate the slope axes into the cube frame. The sum of the
    # absolute components gives the projected half extent along each axis.
    inverse_xyz = -q[:, None, :3]
    cross = 2 * np.cross(inverse_xyz, axes)
    cube_axes = axes + q[:, None, 3:] * cross + np.cross(inverse_xyz, cross)
    extent = HALF * np.abs(cube_axes).sum(axis=2)
    length, width, thickness = INCLINE_HALF
    downhill_exit = centers[:, 0] - extent[:, 0] >= length
    # Include the departure frame so a simultaneous side exit still fails.
    until_downhill_exit = (
        int(downhill_exit.argmax()) + 1 if downhill_exit.any() else len(q)
    )
    bad_exit = (
        (centers[:, 0] + extent[:, 0] <= -length)
        | (np.abs(centers[:, 1]) - extent[:, 1] >= width)
        | (centers[:, 2] + extent[:, 2] < -thickness)
    )
    return bool(bad_exit[:until_downhill_exit].any())


def _incline_tilt(case: BasicCase, t: Trajectory, end: int) -> float:
    x, y, z, w = _unit_incline_quaternions(t.q[:end, 0]).T
    # The last column of the rotation matrix is the cube's local +z in world space.
    top = np.stack(
        (2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)), axis=1
    )
    angle = math.radians(case.angle_deg)
    normal = np.array([math.sin(angle), 0, math.cos(angle)])
    tilt = np.arctan2(np.linalg.norm(np.cross(top, normal), axis=1), top @ normal)
    return math.degrees(float(tilt.max()))


def incline_tilt_deg(case: BasicCase, t: Trajectory) -> float:
    """Peak angle of the cube's top face from the slope while fully over the slope."""
    return _incline_tilt(case, t, _incline_end(case, t))


def metrics(case: BasicCase, t: Trajectory) -> dict[str, float]:
    """The numbers compared for one case (design 2.1-2.4)."""
    frames = case.steps + 1
    for name, width in (("p", 3), ("q", 4), ("v", 3), ("w", 3), ("spread", 0)):
        array = getattr(t, name)
        expected = (frames, len(case.cubes), width) if width else (frames,)
        if array.shape != expected:
            raise ValueError(
                f"{case.name}: {name} has shape {array.shape}, expected {expected}"
            )
        if not np.isfinite(array).all():
            raise ValueError(f"{case.name}: non-finite {name} in trajectory")
    if case.kind == "fall":
        position = velocity = rotation = 0.0
        for k in FALL_CHECK_STEPS:
            p, v, q = fall_expected(k)
            position = max(position, distance(t.p[k, 0], p))
            velocity = max(velocity, distance(t.v[k, 0], v))
            rotation = max(rotation, float(rotation_angle(t.q[k, 0], q)))
        return {
            "fall_position": position,
            "fall_velocity": velocity,
            "fall_rotation": rotation,
        }
    p = t.p.astype(np.float64)
    if case.kind == "rest":
        cube = p[:, 0]
        settled = int(SETTLE_S * CONTROL_FREQ)
        depth = HALF - cube[:, 2]
        return {
            "rest_drift": float(
                np.linalg.norm(cube[:, :2] - cube[0, :2], axis=1).max()
            ),
            "rest_penetration": float(depth[-CONTROL_FREQ:].mean()),
            "rest_penetration_max": float(depth.max()),
            "rest_linear_speed": float(np.linalg.norm(t.v[settled:, 0], axis=1).max()),
            "rest_angular_speed": float(np.linalg.norm(t.w[settled:, 0], axis=1).max()),
        }
    if case.kind == "incline":
        along = (p[:, 0] - p[0, 0]) @ downhill(case.angle_deg)
        end = _incline_end(case, t)
        bad_exit = _incline_bad_exit(case, t)
        result = {
            "incline_bad_exit": float(bad_exit),
            "incline_tilt_deg": _incline_tilt(case, t, end),
        }
        if case.expected == "hold":
            result["incline_hold"] = float(np.abs(along).max())
            return result
        along = along[:end]
        result["incline_slide_m"] = float(along[-1])
        times = np.arange(end) / CONTROL_FREQ
        window = (times >= FIT_WINDOW_S[0] - 1e-9) & (times <= FIT_WINDOW_S[1] + 1e-9)
        if np.count_nonzero(window) < 3:
            if bad_exit:
                return result
            raise ValueError(
                f"{case.name}: fewer than three on-slope frames in the acceleration fit"
            )
        coefficients = cast(Array, np.polyfit(times[window], along[window], 2))
        fitted = 2 * float(coefficients[0])
        result["incline_fitted"] = fitted
        if case.expected == "slide":
            reference = slide_acceleration(case)
            if reference <= 0:
                raise ValueError(
                    f"{case.name}: sliding requires a positive reference acceleration"
                )
            result["incline_acceleration"] = abs(fitted - reference) / reference
        return result
    top = p[:, -1]
    below = np.linalg.norm(p[:, 1:, :2] - p[:, :-1, :2], axis=-1)
    return {
        "stack_toppled": float(below.max() > TOPPLE_OFFSET),
        "stack_largest_offset": float(below.max()),
        "stack_drift": float(np.linalg.norm(top[:, :2] - top[0, :2], axis=1).max()),
        "stack_sink": float(top[0, 2] - top[-1, 2]),
    }
