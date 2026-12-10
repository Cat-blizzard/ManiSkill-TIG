"""Grasp (Goal 5 design 3, M1 report 5.5): the Panda picks up a 4 cm cube, lifts it,
shakes it sideways, puts it down and lets go, replaying one joint target sequence on
every side.

The layout is ManiSkill 3's PickCube: the robot at (-0.615, 0, 0) at its rest keyframe,
the cube at (0.05, 0, 0.02) on a static table box whose top is z = 0, kept clear of the
robot's base. The cube and the table have friction 0.3, ManiSkill 3's default; the
finger pads keep the Panda's 2.0. MuJoCo combines two coefficients by taking the
larger (2.0), PhysX by averaging (1.15). PhysX's default damping is kept: this is the
behaviour ManiSkill 3 users get.

The joint targets are planned once with ManiSkill 3's mplib motion planner on PhysX
CPU with the 0.2 kg cube (``benchmarks/ms3/run.py`` task ``grasp_plan``) and stored;
every mass replays them. MS4 runs four finger settings, set on the built model only:
A as now; B, finger joint armature 0.1; C, B with the finger limits' solimp at dmax
0.99 (M1 report 5.5 tried these in MuJoCo C); and A with the finger pads' friction at
1.15, PhysX's average.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, cast

import newton
import numpy as np

from benchmarks.scenes.env import ParityEnv, SceneSpec
from mani_skill.sim.core.builders.actor import ActorBuilder
from mani_skill.sim.core.builders.records import PhysicalMaterialRecord
from mani_skill.sim.core.pose import Pose
from mani_skill.sim.newton.sim import NewtonSimConfig

Array = np.ndarray[Any, Any]

MASSES = (0.05, 0.2, 0.5, 1.0)
PLAN_MASS = 0.2
QUICK_MASS = 0.2
HALF = 0.02
CUBE_START = (0.05, 0.0, HALF)
ROBOT_POSITION = (-0.615, 0.0, 0.0)
TABLE_CENTRE = (0.1, 0.0, -0.02)
TABLE_HALF = (0.4, 0.5, 0.02)
"""The table spans x from -0.3 to 0.5 m: clear of the robot's base at -0.615 m."""
FRICTION = 0.3
"""ManiSkill 3's default material, given explicitly to the cube and the table."""
PAD_FRICTION = 2.0
"""The Panda's gripper material on both sides."""
CLOSE_STEPS = 6
"""ManiSkill 3's close_gripper; then the gripper holds for HOLD_STEPS."""
HOLD_STEPS = 30
APPROACH = 0.05
LIFT = 0.2
SHAKE = 0.1
RETREAT = 0.1
SHAKES = 2
LIFTED_Z = 0.03
"""The cube counts as lifted above this height (it rests at 0.02 m)."""
SEGMENTS = ("reach", "close", "lift", "shake", "lower", "release", "retreat", "end")
"""Segment marks stored with the plan: the action index each segment starts at."""
FINGER_JOINTS = ("panda_finger_joint1", "panda_finger_joint2")
FINGER_LINKS = ("panda_leftfinger", "panda_rightfinger")
TCP_LINK = "panda_hand_tcp"
FINGER_QPOS = slice(7, 9)


@dataclass(frozen=True)
class FingerSet:
    """MS4's finger settings, applied to the built model (MS4's defaults unchanged)."""

    name: str
    armature: float = 0.0
    solimp: tuple[float, float, float, float, float] | None = None
    """Replaces the finger joints' limit solimp in MuJoCo Warp, every world."""
    pad_friction: float | None = None
    """Replaces the finger pads' friction; None keeps the Panda's 2.0."""


SET_A = FingerSet("A, as now")
SET_B = FingerSet("B, armature 0.1", armature=0.1)
SET_C = FingerSet(
    "C, armature 0.1, limit dmax 0.99",
    armature=0.1,
    solimp=(0.99, 0.99, 0.001, 0.5, 2.0),
)
SET_F = FingerSet("A, pad friction 1.15", pad_friction=(FRICTION + PAD_FRICTION) / 2)
FINGER_SETS = (SET_A, SET_B, SET_C, SET_F)
QUICK_SETS = (SET_A, SET_B)


def _material(friction: float) -> PhysicalMaterialRecord:
    return PhysicalMaterialRecord(
        static_friction=friction, dynamic_friction=friction, restitution=0.0
    )


def density(mass: float) -> float:
    return mass / (2 * HALF) ** 3


def grasp_scene(mass: float) -> SceneSpec:
    """The Panda, the table and a cube of ``mass``."""

    def actors(new: Callable[[], ActorBuilder]) -> list[ActorBuilder]:
        table = new()
        table.set_name("table")
        table.add_box_collision(half_size=TABLE_HALF, material=_material(FRICTION))
        table.set_initial_pose(Pose(TABLE_CENTRE))
        table.body_type = "static"  # pyright: ignore[reportAttributeAccessIssue]
        cube = new()
        cube.set_name("cube")
        cube.add_box_collision(
            half_size=(HALF, HALF, HALF),
            material=_material(FRICTION),
            density=density(mass),
        )
        cube.set_initial_pose(Pose(CUBE_START))
        return [table, cube]

    return SceneSpec(
        name=f"grasp_{mass:g}kg",
        robot="panda",
        robot_position=ROBOT_POSITION,
        ground=False,
        actors=actors,
    )


def plan_task() -> dict[str, Any]:
    """Parameters of the ManiSkill 3 planning task (``grasp_plan``)."""
    return {
        "approach": APPROACH,
        "lift": LIFT,
        "shake": SHAKE,
        "shakes": SHAKES,
        "retreat": RETREAT,
        "close_steps": CLOSE_STEPS,
        "hold_steps": HOLD_STEPS,
        "segments": list(SEGMENTS),
    }


def _check_samples(name: str, samples: Array, shape: tuple[int, ...]) -> None:
    """Validate frame-major samples before slicing segments or reducing a metric."""
    if samples.shape != shape:
        raise ValueError(f"grasp {name} has shape {samples.shape}, expected {shape}")
    invalid = ~np.isfinite(samples)
    if invalid.any():
        index = np.unravel_index(int(invalid.argmax()), samples.shape)
        raise ValueError(
            f"grasp {name} is non-finite at frame {index[0]}, index {index}"
        )


def check_actions(actions: Array, steps: int) -> None:
    _check_samples("actions", actions, (steps, 8))


@dataclass
class GraspRun:
    """World 0 of a replay, one row per frame (the start and after every action)."""

    cube: Array
    """Cube position in the world, (T+1, 3)."""
    in_tcp: Array
    """Cube position in the TCP frame, (T+1, 3)."""
    fingers: Array
    """Finger joint positions, (T+1, 2)."""
    spread: float = 0.0
    """Largest distance of any world's cube from world 0's, over the run."""
    heights: Array | None = None
    """Every world's cube height per frame, (N, T+1); MS4 runs only."""

    def validate(self, frames: int) -> None:
        """Require a complete, finite trajectory from a live replay or an archive."""
        for name, samples, width in (
            ("cube", self.cube, 3),
            ("in_tcp", self.in_tcp, 3),
            ("fingers", self.fingers, 2),
        ):
            _check_samples(name, samples, (frames, width))
        if self.heights is not None:
            if self.heights.ndim != 2 or self.heights.shape[0] == 0:
                raise ValueError("grasp heights must have shape (worlds, frames)")
            _check_samples("heights", self.heights.T, (frames, self.heights.shape[0]))
        if not np.isfinite(self.spread):
            raise ValueError("grasp spread is non-finite")

    def to_npz(self) -> dict[str, Array]:
        return {
            "cube": self.cube.astype(np.float32),
            "in_tcp": self.in_tcp.astype(np.float32),
            "fingers": self.fingers.astype(np.float32),
        }

    @staticmethod
    def from_npz(data: Any) -> GraspRun:
        return GraspRun(
            cube=np.asarray(data["cube"], np.float64),
            in_tcp=np.asarray(data["in_tcp"], np.float64),
            fingers=np.asarray(data["fingers"], np.float64),
        )


def in_frame(pose: Array, point: Array) -> Array:
    """``point`` (N, 3) in the frame of ``pose`` (N, 7: position, xyzw)."""
    u = -pose[:, 3:6]
    w = pose[:, 6:7]
    d = point - pose[:, :3]
    t = 2.0 * np.cross(u, d)
    return d + w * t + np.cross(u, t)


def _finger_dofs(env: ParityEnv) -> list[int]:
    """Newton DOF index of each finger joint in world 0."""
    robot: Any = cast(Any, env.agent).robot.physics_articulation
    dofs = robot._dofs.numpy()
    return [
        int(dofs[0, robot.find_joint_by_name(name)._column()]) for name in FINGER_JOINTS
    ]


def apply_finger_set(env: ParityEnv, fingers: FingerSet) -> None:
    """Set ``fingers`` on the built model; check what MuJoCo Warp reads back."""
    sim: Any = env.scene.physics_sim
    robot: Any = cast(Any, env.agent).robot
    if fingers.armature:
        for name in FINGER_JOINTS:
            robot.find_joint_by_name(name).set_armature(fingers.armature)
    if fingers.pad_friction is not None:
        model = sim.model
        bodies = np.concatenate(
            [
                robot.find_link_by_name(name).body_indices.numpy()
                for name in FINGER_LINKS
            ]
        )
        mu = model.shape_material_mu.numpy()
        shapes = np.flatnonzero(np.isin(model.shape_body.numpy(), bodies))
        mu[shapes] = fingers.pad_friction
        model.shape_material_mu.assign(mu)
        sim.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
        assert np.allclose(
            model.shape_material_mu.numpy()[shapes], fingers.pad_friction
        )
    if fingers.solimp is not None:
        # After the armature: its notification recomputes MuJoCo's constants.
        solver = sim._solver  # pyright: ignore[reportPrivateUsage]
        to_dof = solver.mjc_jnt_to_newton_dof.numpy()[0]
        joints = [int(np.flatnonzero(to_dof == dof)[0]) for dof in _finger_dofs(env)]
        solimp = solver.mjw_model.jnt_solimp.numpy()
        solimp[..., joints, :] = fingers.solimp
        solver.mjw_model.jnt_solimp.assign(solimp)
        check_solimp(env, fingers)


def check_solimp(env: ParityEnv, fingers: FingerSet) -> None:
    """The finger limits' solimp MuJoCo Warp holds is still ``fingers.solimp``."""
    if fingers.solimp is None:
        return
    solver: Any = cast(Any, env.scene.physics_sim)._solver
    to_dof = solver.mjc_jnt_to_newton_dof.numpy()[0]
    joints = [int(np.flatnonzero(to_dof == dof)[0]) for dof in _finger_dofs(env)]
    held = solver.mjw_model.jnt_solimp.numpy()[..., joints, :]
    assert np.allclose(held, fingers.solimp, atol=1e-6), held


def run_ms4(
    actions: Array,
    mass: float,
    fingers: FingerSet,
    num_envs: int,
    device: str,
    sim_config: NewtonSimConfig | None = None,
    offsets: Array | None = None,
) -> GraspRun:
    """Replay ``actions`` (T, 8) in MS4, every world from the same start;
    ``sim_config`` replaces the scene's 240/60 Hz configuration, ``offsets`` (worlds,
    3) moves each world's cube start (the flip rate's perturbation)."""
    check_actions(actions, len(actions))
    env = ParityEnv(
        grasp_scene(mass),
        num_envs=num_envs,
        device=device,
        sim_config=sim_config,
        control_mode="pd_joint_pos",
    )
    cubes: list[Array] = []
    in_tcp: list[Array] = []
    fingers_q: list[Array] = []

    def start(e: ParityEnv) -> None:
        if offsets is not None:
            p = np.asarray(CUBE_START) + np.asarray(offsets, np.float64)
            q = np.tile(np.array([0.0, 0.0, 0.0, 1.0]), (num_envs, 1))
            e.parity_actors["cube"].set_pose(Pose(p, q=q))

    env.on_episode_start = start
    try:
        env.reset()
        apply_finger_set(env, fingers)
        robot: Any = cast(Any, env.agent).robot
        tcp = robot.find_link_by_name(TCP_LINK)
        cube = env.parity_actors["cube"]

        def frame() -> None:
            p = cast(Array, cube.pose.numpy())[:, :3].astype(np.float64)
            pose = cast(Array, tcp.pose.numpy()).astype(np.float64)
            cubes.append(p)
            in_tcp.append(in_frame(pose, p)[0])
            fingers_q.append(cast(Array, robot.get_qpos().numpy())[0, FINGER_QPOS])

        frame()
        for action in actions:
            env.step(np.tile(action, (num_envs, 1)))
            frame()
        check_solimp(env, fingers)
    finally:
        env.close()
    cube_all = np.stack(cubes)
    _check_samples("cube by world", cube_all, (len(actions) + 1, num_envs, 3))
    spread = float(np.linalg.norm(cube_all - cube_all[:, :1], axis=-1).max())
    run = GraspRun(
        cube=cube_all[:, 0],
        in_tcp=np.stack(in_tcp),
        fingers=np.stack(fingers_q).astype(np.float64),
        spread=spread,
        heights=cube_all[:, :, 2].T.copy(),
    )
    run.validate(len(actions) + 1)
    return run


def dropped(z: Array, marks: dict[str, int]) -> bool:
    """Whether a cube with heights ``z`` per frame was lifted above LIFTED_Z and came
    back below it before lowering."""
    _check_samples("height", z, (marks["end"] + 1,))
    carried = z[marks["lift"] : marks["lower"] + 1]
    lifted = np.flatnonzero(carried > LIFTED_Z)
    return bool(len(lifted) and (carried[lifted[0] :] < LIFTED_Z).any())


def metrics(run: GraspRun, marks: dict[str, int]) -> dict[str, Any]:
    """Design 3.4. Frame k is the state after k actions, so a segment's mark is the
    frame it starts from.

    - ``push``: the cube's xy displacement from the start of closing to the end of
      the hold (a vector; its length is ``push_mm``);
    - ``finger_gap``: the largest |q1 - q2| while closing and holding;
    - ``penetration_mean``, ``penetration_max``: 0.04 - (q1 + q2) during the hold;
    - ``slip``: the largest change of the cube's position in the TCP frame from the
      start of the lift to the start of lowering;
    - ``dropped``: the cube was lifted above 0.03 m and came back below it before
      lowering;
    - ``release``: the cube's position at the end of the hold after opening.
    """
    run.validate(marks["end"] + 1)
    close, lift, lower = marks["close"], marks["lift"], marks["lower"]
    held = run.fingers[close + CLOSE_STEPS : lift + 1]
    gap = np.abs(run.fingers[close : lift + 1, 0] - run.fingers[close : lift + 1, 1])
    depth = 2 * HALF - held.sum(axis=1)
    carried = run.in_tcp[lift : lower + 1]
    z = run.cube[lift : lower + 1, 2]
    push = run.cube[lift, :2] - run.cube[close, :2]
    return {
        "push": push,
        "push_mm": 1e3 * float(np.linalg.norm(push)),
        "finger_gap": float(gap.max()),
        "penetration_mean": float(depth.mean()),
        "penetration_max": float(depth.max()),
        "slip": float(cast(Array, np.linalg.norm(carried - carried[0], axis=1)).max()),
        "dropped": dropped(run.cube[:, 2], marks),
        "release": run.cube[marks["retreat"]].copy(),
        "lifted_max_z": float(z.max()),
    }
