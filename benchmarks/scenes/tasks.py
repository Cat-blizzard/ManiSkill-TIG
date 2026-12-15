"""Layer 3, task replays (Goal 5 design 6): ManiSkill 3's PickCube, PushCube, PullCube
and StackCube with the Panda (StackCube's default is the Panda with a wrist camera; a
camera does not change the physics), ``pd_joint_pos``. ManiSkill 3's own motion
planning solutions run once per seed on PhysX CPU, at 100/20 Hz (ManiSkill 3's
default) and at 240/60 Hz (MS4's), and their actions, start states and outcomes are
stored; every side then replays them."""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, cast

import mujoco_warp  # pyright: ignore[reportMissingTypeStubs]
import numpy as np
import warp as wp

from benchmarks.common.physics_scores import FREQUENCIES as FREQUENCIES
from benchmarks.common.physics_scores import SEEDS as SEEDS
from benchmarks.common.physics_scores import TASKS as TASKS
from benchmarks.ms3 import task_success
from benchmarks.ms3.replay_input import action_at_step
from benchmarks.scenes.env import ParityEnv, SceneSpec
from benchmarks.scenes.grasp import FingerSet, apply_finger_set
from mani_skill.sim.core.builders.actor import ActorBuilder
from mani_skill.sim.core.builders.records import PhysicalMaterialRecord
from mani_skill.sim.core.pose import Pose
from mani_skill.sim.newton.sim import NewtonSimConfig
from mani_skill.sim.newton.steel import SteelSimConfig

Array = np.ndarray[Any, Any]

EVERY = 5
"""Object poses are stored every EVERY control steps (and after the last)."""


OBJECTS = {
    "PickCube-v1": ("cube",),
    "PushCube-v1": ("cube",),
    "PullCube-v1": ("cube",),
    "StackCube-v1": ("cubeA", "cubeB"),
}
"""Each task's movable objects; the first is the one the robot handles."""
TABLE_HEIGHT = 0.9196429
TABLE_HALF = (2.418 / 2, 1.209 / 2, TABLE_HEIGHT / 2)
TABLE_POSITION = (-0.12, 0.0, -TABLE_HEIGHT)
TABLE_ROTATION = (0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4))
"""ManiSkill 3's table (TableSceneBuilder): a kinematic box rotated 90 deg about z, top
at z = 0. The ground below it is left out: nothing reaches it."""
HALF = 0.02
DENSITY = 1000.0
"""ManiSkill 3's build_cube: 4 cm, the builder's default density, the scene's default
material (friction 0.3, restitution 0), given explicitly here."""
ROBOT_POSITION = (-0.615, 0.0, 0.0)
FINGER_LINKS = ("panda_leftfinger", "panda_rightfinger")
TABLE_CONTACT_PARAMS: dict[str, object] = {
    "mujoco:priority": 1,
    "mujoco:solref": (0.018, 1.0),
    "mujoco:solimp": (0.9997, 0.9997, 0.001, 0.5, 2.0),
}
"""High-impedance table used in the paired Panda contact experiment."""


@dataclass(frozen=True)
class Recording:
    """ManiSkill 3's solution runs of one task at one frequency, all seeds."""

    task: str
    sim_freq: int
    control_freq: int

    @property
    def slug(self) -> str:
        return f"{self.task.split('-')[0].lower()}_{self.sim_freq}hz"

    def spec(self) -> dict[str, Any]:
        """The spec of ``benchmarks/ms3/run.py solutions``."""
        return {
            "run": {"backend": "physx_cpu"},
            "task": {
                "env_id": self.task,
                "seeds": list(SEEDS),
                "sim_freq": self.sim_freq,
                "control_freq": self.control_freq,
                "every": EVERY,
            },
        }


def recordings() -> list[Recording]:
    return [Recording(t, s, c) for t in TASKS for s, c in FREQUENCIES]


@dataclass
class Solutions:
    """A stored recording, split per seed."""

    seeds: Any
    steps: Any
    planned: Any
    final_success: Any
    qpos0: Any
    objects0: Any
    goal: Any
    actions: list[Any]
    success: list[Any]
    poses: list[Any]
    pose_steps: list[Any]

    def head(self, n: int) -> Solutions:
        """The first ``n`` seeds."""
        return Solutions(
            seeds=self.seeds[:n],
            steps=self.steps[:n],
            planned=self.planned[:n],
            final_success=self.final_success[:n],
            qpos0=self.qpos0[:n],
            objects0=self.objects0[:n],
            goal=self.goal[:n],
            actions=self.actions[:n],
            success=self.success[:n],
            poses=self.poses[:n],
            pose_steps=self.pose_steps[:n],
        )

    @staticmethod
    def from_npz(data: Any) -> Solutions:
        # Materialize each compressed member once before splitting per seed.
        data = {key: data[key] for key in data.keys()}
        for key in ("actions", "poses", "qpos0", "objects0", "goal"):
            task_success.require_finite(key, data[key])
        steps = data["steps"]
        ends = steps.cumsum()
        starts = ends - steps
        pose_steps = data["pose_steps"]
        frame_ends = (pose_steps == 0).nonzero()[0].tolist()[1:] + [len(pose_steps)]
        frame_starts = [0, *frame_ends[:-1]]
        return Solutions(
            seeds=data["seeds"],
            steps=steps,
            planned=data["planned"],
            final_success=data["final_success"],
            qpos0=data["qpos0"],
            objects0=data["objects0"],
            goal=data["goal"],
            actions=[data["actions"][a:b] for a, b in zip(starts, ends, strict=True)],
            success=[data["success"][a:b] for a, b in zip(starts, ends, strict=True)],
            poses=[
                data["poses"][a:b]
                for a, b in zip(frame_starts, frame_ends, strict=True)
            ],
            pose_steps=[
                pose_steps[a:b] for a, b in zip(frame_starts, frame_ends, strict=True)
            ],
        )


def _material() -> PhysicalMaterialRecord:
    return PhysicalMaterialRecord(
        static_friction=0.3, dynamic_friction=0.3, restitution=0.0
    )


def replay_scene(recording: Recording, *, stiff_table: bool = False) -> SceneSpec:
    """The task's scene as ManiSkill 3 builds it, without its visual-only goal."""
    names = OBJECTS[recording.task]

    def actors(new: Callable[[], ActorBuilder]) -> list[ActorBuilder]:
        table = new()
        table.set_name("table-workspace")
        table.add_box_collision(
            pose=Pose((0.0, 0.0, TABLE_HEIGHT / 2)),
            half_size=TABLE_HALF,
            material=_material(),
            engine_params=TABLE_CONTACT_PARAMS if stiff_table else None,
        )
        table.set_initial_pose(Pose(TABLE_POSITION, q=TABLE_ROTATION))
        table.body_type = "kinematic"  # pyright: ignore[reportAttributeAccessIssue]
        cubes: list[ActorBuilder] = []
        for k, name in enumerate(names):
            cube = new()
            cube.set_name(name)
            cube.add_box_collision(
                half_size=(HALF, HALF, HALF), material=_material(), density=DENSITY
            )
            cube.set_initial_pose(Pose((0.0, 0.2 * k, HALF)))
            cubes.append(cube)
        return [table, *cubes]

    return SceneSpec(
        name=f"replay_{recording.slug}",
        robot="panda",
        robot_position=ROBOT_POSITION,
        ground=False,
        actors=actors,
        sim_freq=recording.sim_freq,
        control_freq=recording.control_freq,
    )


def xyzw(raw: Array) -> Array:
    """ManiSkill 3 raw poses (p, wxyz) as (p, xyzw)."""
    return np.concatenate([raw[..., :3], raw[..., 4:7], raw[..., 3:4]], axis=-1)


def wxyz(pose: Array) -> Array:
    """(p, xyzw) poses as ManiSkill 3 raw poses (p, wxyz)."""
    return np.concatenate([pose[..., :3], pose[..., 6:7], pose[..., 3:6]], axis=-1)


FINALS = (
    "final_poses",
    "final_linear",
    "final_angular",
    "arm_speed",
    "finger_force",
    "finger_direction",
)
"""What the success checks read after a seed's last action (``task_success``)."""
PLAIN, SETTLED = "plain", "settled"
SETTLE_SECONDS = 0.5
"""The settled replay (design 6.5) first holds each seed's start this long."""
REPEATS = 5
PERTURBATION = 1e-6
"""Flip rate (design 7, Q5): each run moves the first object's start by this many
metres, horizontally, in a direction set by the run and the seed."""


@dataclass(frozen=True)
class ReplayRun:
    """One replay of every seed of a recording."""

    name: str
    settle: int = 0
    """Control steps holding each seed's start before its actions."""
    offsets: tuple[tuple[float, ...], ...] | None = None
    """Per seed, how far the first object's start is moved."""
    order: tuple[int, ...] | None = None
    """GPU only: world w runs seed ``order[w]``."""
    finals: bool = False
    """Keep the final states."""
    frames: bool = False
    """Keep the objects' positions every EVERY steps."""

    def to_json(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "settle": self.settle,
            "offsets": None if self.offsets is None else [*map(list, self.offsets)],
            "order": None if self.order is None else list(self.order),
            "finals": self.finals,
            "frames": self.frames,
        }

    @staticmethod
    def from_json(data: dict[str, Any]) -> ReplayRun:
        offsets = data.get("offsets")
        order = data.get("order")
        return ReplayRun(
            name=data["name"],
            settle=data.get("settle", 0),
            offsets=None if offsets is None else tuple(map(tuple, offsets)),
            order=None if order is None else tuple(order),
            finals=data.get("finals", False),
            frames=data.get("frames", False),
        )


def perturbation(run: int, seeds: int) -> tuple[tuple[float, ...], ...]:
    """The flip rate's start offsets of one run, per seed."""
    angle = np.random.default_rng(1000 + run).uniform(0.0, 2 * math.pi, seeds)
    rows = PERTURBATION * np.stack([np.cos(angle), np.sin(angle), 0 * angle], 1)
    return tuple(tuple(float(x) for x in row) for row in rows)


def shuffled(run: int, seeds: int) -> tuple[int, ...]:
    """The flip rate's seed-to-world order of one shuffled GPU run."""
    order = np.random.default_rng(2000 + run).permutation(seeds)
    return tuple(int(k) for k in order)


def replay_runs(
    recording: Recording, seeds: int, gpu: bool, flips: bool = True
) -> list[ReplayRun]:
    """The replays of a recording on one side (design 6.4 to 7): as recorded (final
    states and frames kept); settled first (final states kept); with ``flips``,
    REPEATS runs with the start perturbed and, on a GPU, REPEATS - 1 more as recorded
    and REPEATS with the seeds shuffled across the worlds."""
    settle = round(SETTLE_SECONDS * recording.control_freq)
    runs = [
        ReplayRun(PLAIN, finals=True, frames=True),
        ReplayRun(SETTLED, settle=settle, finals=True),
    ]
    if flips:
        runs += [
            ReplayRun(f"perturbed_{r}", offsets=perturbation(r, seeds))
            for r in range(REPEATS)
        ]
    if flips and gpu:
        runs += [ReplayRun(f"repeated_{r}") for r in range(1, REPEATS)]
        runs += [
            ReplayRun(f"shuffled_{r}", order=shuffled(r, seeds)) for r in range(REPEATS)
        ]
    return runs


COPIES = 20
"""MS4 GPU also replays every seed in COPIES worlds at once (design 1.1): each seed's
spread of outcomes on the MS4 GPU."""


def copies_run(seeds: int) -> ReplayRun:
    """The MS4 GPU run of every seed in COPIES worlds (its own environment)."""
    order = tuple(k for k in range(seeds) for _ in range(COPIES))
    return ReplayRun("copies", order=order)


def flip_sets(gpu: bool) -> dict[str, list[str]]:
    """The runs whose outcomes are compared for the flip rate, by kind."""
    sets = {"perturbed": [f"perturbed_{r}" for r in range(REPEATS)]}
    if gpu:
        sets["repeated"] = [PLAIN, *(f"repeated_{r}" for r in range(1, REPEATS))]
        sets["shuffled"] = [f"shuffled_{r}" for r in range(REPEATS)]
    return sets


@dataclass
class SideResult:
    """One side's replays of a recording, as ``benchmarks/ms3/run.py replay`` and
    ``run_ms4`` write them: ``<run>__success`` per seed for every run, the final
    states of the runs that keep them (``<run>__final_poses`` and so on), and the
    objects' positions of the runs that keep frames (``<run>__positions``,
    ``<run>__pose_steps``, seeds concatenated). Seeds in recording order."""

    arrays: dict[str, Array]
    recording_sha256: str | None = None
    runtime_groups: list[dict[str, Any]] = field(default_factory=list[dict[str, Any]])
    """Actual MS4 environments and the run names scored in each. Old archives
    and MS3 workers have no MS4 runtime metadata."""

    def check_recording(self, expected: str, *, allow_legacy: bool = False) -> None:
        if self.recording_sha256 is None and allow_legacy:
            return
        if self.recording_sha256 != expected:
            raise ValueError(
                f"replay recording SHA-256 mismatch: expected {expected}, "
                f"worker recorded {self.recording_sha256!r}; rebuild the replay"
            )

    def success(self, run: str) -> Array:
        return self.arrays[f"{run}__success"].astype(bool)

    def finals(self, run: str) -> dict[str, Array]:
        return {k: self.arrays[f"{run}__{k}"] for k in FINALS}

    def frames(self, run: str) -> tuple[list[Array], list[Array]]:
        """Per seed: the objects' positions (frames, objects, 3) and their steps."""
        steps = self.arrays[f"{run}__pose_steps"]
        positions = self.arrays[f"{run}__positions"]
        bounds = [*(steps == 0).nonzero()[0].tolist(), len(steps)]
        pairs = list(zip(bounds, bounds[1:]))
        return [positions[a:b] for a, b in pairs], [steps[a:b] for a, b in pairs]

    def head(self, n: int) -> SideResult:
        """The first ``n`` seeds."""
        arrays: dict[str, Array] = {}
        for key, value in self.arrays.items():
            run, part = key.split("__")
            if part == "positions" or part == "pose_steps":
                steps = self.arrays[f"{run}__pose_steps"]
                starts = [*(steps == 0).nonzero()[0].tolist(), len(steps)]
                arrays[key] = value[: starts[n]]
            else:
                arrays[key] = value[:n]
        return SideResult(arrays, self.recording_sha256, self.runtime_groups.copy())

    def save(self, path: Any) -> None:
        savez: Any = np.savez_compressed
        metadata = (
            {"recording_sha256": np.asarray(self.recording_sha256)}
            if self.recording_sha256 is not None
            else {}
        )
        if self.runtime_groups:
            metadata["runtime_groups_json"] = np.asarray(
                json.dumps(self.runtime_groups, allow_nan=False)
            )
        savez(path, **metadata, **self.arrays)

    @staticmethod
    def load(path: Any) -> SideResult:
        with np.load(path) as data:
            arrays = {k: data[k] for k in data.files}
        digest = arrays.pop("recording_sha256", None)
        meta = arrays.pop("runtime_groups_json", None)
        groups: list[dict[str, Any]] = (
            json.loads(str(meta.item())) if meta is not None else []
        )
        for key, array in arrays.items():
            if np.issubdtype(array.dtype, np.floating):
                task_success.require_finite(key, array)
        return SideResult(
            arrays, str(digest.item()) if digest is not None else None, groups
        )


def _rotate(q: Array, v: Array) -> Array:
    """Rotate ``v`` (N, 3) by xyzw quaternions ``q`` (N, 4)."""
    u, w = q[:, :3], q[:, 3:4]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def _finger_contact_forces(env: ParityEnv, cube: str) -> Array:
    """World forces on each finger from ``cube`` at the last tick, shape (N, 2, 3)."""
    sim: Any = env.scene.physics_sim
    if isinstance(sim.cfg, SteelSimConfig):
        assert env.agent is not None
        return np.stack(
            [
                env.scene.get_pairwise_contact_forces(
                    env.agent.robot.find_link_by_name(name), env.parity_actors[cube]
                )
                for name in FINGER_LINKS
            ],
            axis=1,
        ).astype(np.float64)
    # Keep the historical independent MuJoCo contact decoding for parity.
    solver = sim._solver  # pyright: ignore[reportPrivateUsage]
    m, d = solver.mjw_model, solver.mjw_data
    n = int(d.nacon.numpy()[0])
    worlds = env.num_envs
    result = np.zeros((worlds, 2, 3))
    if n == 0:
        return result
    device = d.nacon.device
    warp: Any = wp
    force: Any = warp.zeros(n, dtype=warp.spatial_vector, device=device)
    ids: Any = warp.array(np.arange(n, dtype=np.int32), dtype=int, device=device)
    mjw: Any = mujoco_warp
    # contact_force launches on Warp's default device, not on the data's.
    with warp.ScopedDevice(device):
        mjw.contact_force(m, d, ids, True, force)
    f = cast(Array, force.numpy())[:, :3]
    geom = cast(Array, d.contact.geom.numpy())[:n]
    world = cast(Array, d.contact.worldid.numpy())[:n]
    to_shape = cast(Array, solver.mjc_geom_to_newton_shape.numpy())
    shape_body = cast(Array, sim.model.shape_body.numpy())
    robot: Any = cast(Any, env.agent).robot
    fingers = [
        cast(Array, robot.find_link_by_name(name).body_indices.numpy())
        for name in FINGER_LINKS
    ]
    actor: Any = env.parity_actors[cube].physics_actor
    cube_bodies = cast(Array, actor._body_indices.numpy())
    for i in range(n):
        w = int(world[i])
        bodies = [int(shape_body[to_shape[w, g]]) for g in geom[i]]
        for side, finger in enumerate(fingers):
            if bodies == [int(finger[w]), int(cube_bodies[w])]:
                result[w, side] -= f[i]
            elif bodies == [int(cube_bodies[w]), int(finger[w])]:
                result[w, side] += f[i]
    return result


def _final_state(env: ParityEnv, names: tuple[str, ...]) -> dict[str, Array]:
    actors = [env.parity_actors[n] for n in names]
    robot: Any = cast(Any, env.agent).robot
    links = [robot.find_link_by_name(n) for n in FINGER_LINKS]
    rotations = [
        cast(Array, link.pose.numpy())[:, 3:].astype(np.float64) for link in links
    ]
    y = np.tile(np.array([0.0, 1.0, 0.0]), (env.num_envs, 1))
    return {
        "final_poses": np.stack(
            [wxyz(cast(Array, a.pose.numpy()).astype(np.float64)) for a in actors], 1
        ),
        "final_linear": np.stack(
            [cast(Array, a.linear_velocity.numpy()) for a in actors], 1
        ),
        "final_angular": np.stack(
            [cast(Array, a.angular_velocity.numpy()) for a in actors], 1
        ),
        "arm_speed": np.abs(cast(Array, robot.get_qvel().numpy())[:, :-2]).max(1),
        "finger_force": _finger_contact_forces(env, names[0]),
        "finger_direction": np.stack(
            [_rotate(rotations[0], y), -_rotate(rotations[1], y)], axis=1
        ),
    }


def _seed_index(value: object, seeds: int) -> bool:
    return (
        isinstance(value, (int, np.integer))
        and not isinstance(value, (bool, np.bool_))
        and 0 <= int(cast(int | np.integer[Any], value)) < seeds
    )


def run_ms4(
    recording: Recording,
    data: Solutions,
    device: str,
    runs: list[ReplayRun],
    fingers: FingerSet | None = None,
    *,
    stiff_table: bool = False,
    sim_config: NewtonSimConfig | SteelSimConfig | None = None,
) -> SideResult:
    """Replay ``data`` in MS4 once per run, as ``benchmarks/ms3/run.py replay`` does on
    PhysX, all in one environment: on the CPU one world and the seeds one after
    another, on the GPU one world per seed (an ended seed holds its last action).
    ``fingers`` sets other finger parameters on the built model (layer 2's grasp)."""
    names = OBJECTS[recording.task]
    seeds = len(data.seeds)
    gpu = device != "cpu"
    if sim_config is not None and (sim_config.sim_freq, sim_config.control_freq) != (
        recording.sim_freq,
        recording.control_freq,
    ):
        raise ValueError("replay frequencies must match the recorded actions")
    steel = isinstance(sim_config, SteelSimConfig)
    if steel and (fingers is not None or stiff_table):
        raise ValueError(
            "MuJoCo finger presets and stiff_table are not supported by Steel"
        )
    if not runs or not seeds:
        raise ValueError("replay requires runs and seeds")
    if len({r.name for r in runs}) != len(runs):
        raise ValueError("duplicate replay name")
    for r in runs:
        if not r.name or "__" in r.name:
            raise ValueError("invalid replay name")
        if type(r.settle) is not int or r.settle < 0:
            raise ValueError("settle must be a nonnegative number of control steps")
        if r.order is not None:
            if not gpu:
                raise ValueError("replay order is GPU-only")
            if not r.order or any(not _seed_index(i, seeds) for i in r.order):
                raise ValueError("order must contain valid seed indices")
        if r.offsets is not None:
            offsets_in = np.asarray(r.offsets)
            if (
                offsets_in.shape != (seeds, 3)
                or offsets_in.dtype.kind not in "fiu"
                or not np.isfinite(offsets_in).all()
            ):
                raise ValueError("expected finite xyz offsets per seed")
    worlds = {len(r.order or range(seeds)) for r in runs}
    if len(worlds) != 1:
        raise ValueError("runs sharing an environment require equal world counts")
    env = ParityEnv(
        replay_scene(recording, stiff_table=stiff_table),
        num_envs=worlds.pop() if gpu else 1,
        device=device,
        control_mode="pd_joint_pos",
        sim_config=sim_config,
    )
    current: list[int] = [0]
    offsets = np.zeros((seeds, 3))

    def start(e: ParityEnv) -> None:
        assert e.agent is not None
        e.agent.reset(np.stack([data.qpos0[k] for k in current]).astype(np.float32))
        for i, name in enumerate(names):
            rows = np.stack(
                [xyzw(data.objects0[k][i].astype(np.float64)) for k in current]
            )
            if i == 0:
                rows[:, :3] += offsets[current]
            actor = e.parity_actors[name]
            actor.set_pose(Pose(rows[:, :3], q=rows[:, 3:]))
            # This callback owns the initial state of these task objects.
            warp: Any = wp
            still = warp.zeros(len(current), dtype=warp.vec3f, device="cpu")
            actor.linear_velocity = still
            actor.angular_velocity = still

    env.on_episode_start = start
    arrays: dict[str, Array] = {}
    fingers_set = False
    runtime: dict[str, Any] | None = None
    try:
        for run in runs:
            offsets = (
                np.zeros((seeds, 3)) if run.offsets is None else np.asarray(run.offsets)
            )
            order = list(run.order or range(seeds))
            # Results per seed, or per world if a seed runs in several (``copies``).
            per_world = gpu and sorted(order) != list(range(seeds))
            slots = len(order) if per_world else seeds
            finals: list[dict[str, Array] | None] = [None] * slots
            frames: list[list[tuple[int, Array]]] = [[] for _ in range(slots)]
            for batch in [order] if gpu else [[k] for k in range(seeds)]:
                current[:] = batch
                env.reset()
                if fingers is not None and not fingers_set:
                    apply_finger_set(env, fingers)
                    fingers_set = True
                if runtime is None:
                    runtime = env.get_runtime_config()
                    if isinstance(sim_config, SteelSimConfig):
                        requested = "symplectic_euler"
                    else:
                        requested = (
                            sim_config.integrator
                            if sim_config is not None
                            else "implicitfast"
                        )
                    compiled = runtime["simulation"]["compiled"]
                    if compiled["solver_implementation"] != (
                        "SolverSteel" if steel else "SolverMuJoCo"
                    ):
                        raise RuntimeError(
                            "replay did not compile the requested solver"
                        )
                    if compiled["integrator"] != requested:
                        raise RuntimeError(
                            "replay did not compile the requested integrator"
                        )
                where = list(range(len(batch))) if per_world else batch
                _replay_batch(env, names, data, run, batch, where, finals, frames)
            done = [f for f in finals if f is not None]
            assert len(done) == slots
            state = {key: np.stack([f[key] for f in done]) for key in FINALS}
            goal = data.goal[order] if per_world else data.goal
            arrays[f"{run.name}__success"] = task_success.success(
                recording.task, state, goal
            )
            if per_world:
                arrays[f"{run.name}__order"] = np.asarray(order, np.int32)
            if run.finals:
                arrays.update(
                    {f"{run.name}__{k}": v.astype(np.float32) for k, v in state.items()}
                )
            if run.frames:
                arrays[f"{run.name}__positions"] = np.concatenate(
                    [np.stack([f[1] for f in seed]) for seed in frames]
                ).astype(np.float32)
                arrays[f"{run.name}__pose_steps"] = np.asarray(
                    [f[0] for seed in frames for f in seed], np.int32
                )
        # Include the completed group's iteration counters (MuJoCo Warp)
        # or constraint row watermarks (Steel), after all runs and resets.
        runtime = env.get_runtime_config()
    finally:
        env.close()
    assert runtime is not None
    return SideResult(
        arrays, runtime_groups=[{"runs": [r.name for r in runs], "runtime": runtime}]
    )


def _replay_batch(
    env: ParityEnv,
    names: tuple[str, ...],
    data: Solutions,
    run: ReplayRun,
    batch: list[int],
    where: list[int],
    finals: list[dict[str, Array] | None],
    frames: list[list[tuple[int, Array]]],
) -> None:
    """Replay the seeds of ``batch`` (world w runs seed ``batch[w]``) from a reset;
    world w's final state and frames go to ``finals[where[w]]``, ``frames[where[w]]``."""
    lengths = [run.settle + len(data.actions[k]) for k in batch]
    # A seed whose plan failed before its first action ends at its start.
    if any(n == 0 for n in lengths):
        state = _final_state(env, names)
        for w in (w for w, n in enumerate(lengths) if n == 0):
            finals[where[w]] = {key: v[w] for key, v in state.items()}

    def keep_frame(t: int) -> None:
        if not run.frames:
            return
        now = np.stack(
            [cast(Array, env.parity_actors[n].pose.numpy())[:, :3] for n in names], 1
        )
        for w in range(len(batch)):
            if t <= lengths[w] and (t % EVERY == 0 or t == lengths[w]):
                frames[where[w]].append((t, now[w]))

    keep_frame(0)
    for t in range(max(lengths)):
        rows = [
            action_at_step(data.actions[k], data.qpos0[k], t - run.settle)
            for k in batch
        ]
        env.step(np.stack(rows).astype(np.float32))
        keep_frame(t + 1)
        ending = [w for w in range(len(batch)) if lengths[w] == t + 1]
        if ending:
            state = _final_state(env, names)
            for w in ending:
                finals[where[w]] = {key: v[w] for key, v in state.items()}
