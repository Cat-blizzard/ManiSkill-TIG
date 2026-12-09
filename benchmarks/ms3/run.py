"""Run one benchmark task on the ManiSkill 3 side and write its result.

Usage (inside a ManiSkill 3.0.1 environment)::

    python benchmarks/ms3/run.py TASK SPEC_JSON OUT_PATH

``SPEC_JSON`` is a scene exported by the MS4 side (see ``parity_env.py``) plus
``run`` (``backend``: physx_cpu or physx_cuda, ``num_envs``, ``control_mode``,
``variant``) and the task's own parameters under ``task``. One process runs one
backend: PhysX GPU can only be enabled before any other PhysX use in a process.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import dump
import gymnasium as gym
import numpy as np
import task_success
import torch
from parity_env import ParityEnv  # noqa: F401 (registers the env)

import mani_skill.envs  # noqa: F401


def to_numpy(x: Any) -> np.ndarray:
    return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)


def make_env(spec: dict) -> Any:
    run = spec["run"]
    kwargs: dict[str, Any] = dict(
        scene_spec=spec,
        num_envs=run.get("num_envs", 1),
        obs_mode="none",
        reward_mode="none",
        sim_backend=run.get("backend", "physx_cpu"),
        render_mode=None,
        render_backend="none",
    )
    if spec.get("robot"):
        kwargs["control_mode"] = run.get("control_mode", "pd_joint_pos")
    if run.get("sim_config"):
        kwargs["sim_config"] = run["sim_config"]
    env = gym.make("ParityScene-v1", **kwargs)
    env.reset(seed=0)
    return env


def no_force_limit() -> None:
    """Drive force limit 1e6 instead of the robot's, so no drive saturates."""
    import dataclasses

    from mani_skill.agents.controllers import pd_joint_pos as pd

    original = pd.PDJointPosController.set_drive_property

    def set_drive_property(self: Any) -> None:
        saved = self.config
        self.config = dataclasses.replace(saved, force_limit=1e6)
        try:
            original(self)
        finally:
            self.config = saved

    pd.PDJointPosController.set_drive_property = set_drive_property


def task_compile(spec: dict, out: Path) -> None:
    env = make_env(spec)
    result = dump.scene_dict(env.unwrapped)
    env.close()
    out.write_text(json.dumps(result, indent=1))


def _world0_and_spread(frames: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """World 0 of every frame, and per frame the largest difference of any world from
    world 0 (the reference data keep only these, not every world)."""
    stacked = np.stack(frames).astype(np.float64)
    spread = np.abs(stacked - stacked[:, :1]).reshape(len(frames), -1).max(axis=1)
    return stacked[:, 0].astype(np.float32), spread.astype(np.float32)


def task_tracking(spec: dict, out: Path) -> None:
    """Replay a joint target sequence with pd_joint_pos (M1's three-way comparison).

    Writes qpos (T+1, dof) and tcp (T+1, 3) of world 0 and qpos_spread (T+1,).
    """
    task = spec["task"]
    if spec["run"].get("variant") == "no_force_limit":
        no_force_limit()
    actions = np.load(task["sequence"])["actions"]
    env = make_env(spec)
    base = env.unwrapped
    agent = base.agent
    robot = agent.robot
    num_envs = base.num_envs
    gpu = base.gpu_sim_enabled

    def tcp() -> np.ndarray:
        if spec["robot"]["uid"] == "so100":
            return to_numpy(agent.tcp_pose.p)
        return to_numpy(agent.tcp.pose.p)

    qpos = [to_numpy(robot.get_qpos()).copy()]
    tcps = [tcp().copy()]
    touching = 0
    start = time.perf_counter()
    for action in actions:
        if gpu:
            env.step(
                torch.as_tensor(np.tile(action, (num_envs, 1)), device=base.device)
            )
        else:
            env.step(action)
            for contact in base.scene.get_contacts():
                if any(point.separation < 0 for point in contact.points):
                    touching += 1
        qpos.append(to_numpy(robot.get_qpos()).copy())
        tcps.append(tcp().copy())
    elapsed = time.perf_counter() - start
    env.close()
    q0, spread = _world0_and_spread(qpos)
    np.savez_compressed(
        out,
        qpos=q0,
        tcp=np.stack(tcps)[:, 0].astype(np.float32),
        qpos_spread=spread,
    )
    out.with_suffix(".json").write_text(
        json.dumps(
            dict(
                num_envs=num_envs,
                seconds=round(elapsed, 2),
                touching_contacts_cpu=touching,
            )
        )
    )


def task_drawer(spec: dict, out: Path) -> None:
    """Pull and push the generated drawer with a joint force (M1's drawer test).

    Writes qpos (T+1,) and handle (T+1, 3) of world 0, qpos_spread (T+1,), and
    off_axis (T+1,): the largest distance of any world's handle from the line through
    its start along ``task["axis"]``.
    """
    task = spec["task"]
    env = make_env(spec)
    base = env.unwrapped
    cabinet = next(iter(base.urdfs.values()))
    drawer = cabinet.links_map[task["drawer_link"]]
    handle_local = np.asarray(task["handle_in_drawer"], dtype=np.float64)
    axis = np.asarray(task["axis"], dtype=np.float64)

    def rotate_wxyz(q: np.ndarray, v: np.ndarray) -> np.ndarray:
        w, xyz = q[:, :1], q[:, 1:]
        t = 2.0 * np.cross(xyz, v)
        return v + w * t + np.cross(xyz, t)

    qs, hs = [], []

    def record() -> None:
        qs.append(to_numpy(cabinet.get_qpos())[:, :1].astype(np.float64))
        pose = drawer.pose
        p = to_numpy(pose.p).astype(np.float64)
        q = to_numpy(pose.q).astype(np.float64)
        hs.append(p + rotate_wxyz(q, np.tile(handle_local, (len(p), 1))))

    steps = round(task["phase_seconds"] * spec["sim"]["control_freq"])
    record()
    for force in (task["force"], -task["force"]):
        base.joint_force = force
        for _ in range(steps):
            env.step(None)
            record()
    joint = cabinet.active_joints[0]._objs[0]
    link = drawer._objs[0]
    num_envs = base.num_envs
    env.close()
    q0, spread = _world0_and_spread(qs)
    handles = np.stack(hs)  # (T+1, N, 3)
    offset = handles - handles[:1]
    along = offset @ axis
    off_axis = np.linalg.norm(offset - along[..., None] * axis, axis=2).max(axis=1)
    np.savez_compressed(
        out,
        qpos=q0[:, 0].astype(np.float64),
        handle=handles[:, 0],
        qpos_spread=spread,
        off_axis=off_axis,
    )
    out.with_suffix(".json").write_text(
        json.dumps(
            dict(
                num_envs=num_envs,
                joint_friction=float(joint.friction),
                joint_damping=float(joint.damping),
                link_damping=[float(link.linear_damping), float(link.angular_damping)],
                drawer_mass=float(link.mass),
            )
        )
    )


def task_force_limit(spec: dict, out: Path) -> None:
    """Effective drive force of a 1 kg slider under a force limit (M1 report 3.5)."""
    rows = []
    for case in spec["task"]["cases"]:
        case_spec = json.loads(json.dumps(spec))
        joint = case_spec["articulations"][0]["links"][1]["joint"]
        joint["drive"].update(
            stiffness=case["kp"], damping=case["kd"], force_limit=case["force_limit"]
        )
        env = make_env(case_spec)
        base = env.unwrapped
        rig = next(iter(base.articulations_by_name.values()))
        slide = rig.active_joints[0]
        n = base.num_envs
        slide.set_drive_target(torch.full((n,), case["target"], device=base.device))
        slide.set_drive_velocity_target(
            torch.full((n,), case["v_target"], device=base.device)
        )
        if base.gpu_sim_enabled:
            base.scene.px.gpu_apply_articulation_target_position()
            base.scene.px.gpu_apply_articulation_target_velocity()
        steps = spec["task"]["steps"]
        for _ in range(steps):
            env.step(None)
        t = steps / spec["sim"]["control_freq"]
        v = to_numpy(rig.get_qvel())[:, 0].astype(np.float64)
        mass = spec["task"]["mass"]
        link = rig.links[1]._objs[0]
        rows.append(
            dict(
                case=case["name"],
                num_envs=n,
                F_eff_min=float((mass * v / t).min()),
                F_eff_max=float((mass * v / t).max()),
                joint_friction=float(slide._objs[0].friction),
                link_damping=[float(link.linear_damping), float(link.angular_damping)],
            )
        )
        env.close()
    out.write_text(json.dumps(rows, indent=1))


def task_trajectory(spec: dict, out: Path) -> None:
    """Layer 2 scenes without a robot (benchmarks/scenes/basic.py): no action; per
    control step, world 0's position, xyzw orientation, linear and angular velocity of
    each listed cube, and the largest distance of any world's cube from world 0's."""
    task = spec["task"]
    env = make_env(spec)
    base = env.unwrapped
    cubes = [base.actors_by_name[name] for name in task["cubes"]]
    frames = []

    def frame() -> None:
        p = np.stack([to_numpy(c.pose.p) for c in cubes], axis=1)
        wxyz = np.stack([to_numpy(c.pose.q) for c in cubes], axis=1)
        v = np.stack([to_numpy(c.linear_velocity) for c in cubes], axis=1)
        w = np.stack([to_numpy(c.angular_velocity) for c in cubes], axis=1)
        frames.append(
            (p, np.concatenate([wxyz[..., 1:], wxyz[..., :1]], axis=-1), v, w)
        )

    frame()
    for _ in range(task["steps"]):
        env.step(None)
        frame()
    env.close()
    p = np.stack([f[0] for f in frames]).astype(np.float64)  # (T+1, N, nb, 3)
    spread = np.linalg.norm(p - p[:, :1], axis=-1).max(axis=(1, 2))
    np.savez_compressed(
        out,
        p=p[:, 0].astype(np.float32),
        q=np.stack([f[1] for f in frames])[:, 0].astype(np.float32),
        v=np.stack([f[2] for f in frames])[:, 0].astype(np.float32),
        w=np.stack([f[3] for f in frames])[:, 0].astype(np.float32),
        spread=spread.astype(np.float32),
    )


def task_limit_impact(spec: dict, out: Path) -> None:
    """Joint limit impact (benchmarks/scenes/limit.py): for each speed, the rig starts
    at q = 0 moving at that speed; world 0's joint position and speed per physics
    step."""
    task = spec["task"]
    name = spec["articulations"][0]["name"]
    qs, vs = [], []
    for speed in task["speeds"]:
        case_spec = {k: v for k, v in spec.items() if k != "task"}
        case_spec["task"] = {
            "init": {"tracked": name, "qpos": [[0.0]], "qvel": [[speed]]}
        }
        env = make_env(case_spec)
        rig = env.unwrapped.articulations_by_name[name]
        q = [float(to_numpy(rig.get_qpos())[0, 0])]
        v = [float(to_numpy(rig.get_qvel())[0, 0])]
        for _ in range(task["steps"]):
            env.step(None)
            q.append(float(to_numpy(rig.get_qpos())[0, 0]))
            v.append(float(to_numpy(rig.get_qvel())[0, 0]))
        joint = rig.active_joints[0]._objs[0]
        link = rig.links[1]._objs[0]
        env.close()
        qs.append(q)
        vs.append(v)
    np.savez_compressed(
        out,
        q=np.asarray(qs, np.float32),
        v=np.asarray(vs, np.float32),
        speeds=np.asarray(task["speeds"], np.float32),
        joint_friction=np.float32(joint.friction),
        link_damping=np.asarray(
            [link.linear_damping, link.angular_damping], np.float32
        ),
    )


def _grasp_frame(base: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """World 0's cube position, the cube in the TCP frame and the finger joints, as
    benchmarks/scenes/grasp.py records them."""
    cube = to_numpy(base.actors_by_name["cube"].pose.p)[0].astype(np.float64)
    tcp = base.agent.tcp.pose
    p = to_numpy(tcp.p)[0].astype(np.float64)
    w, x, y, z = to_numpy(tcp.q)[0].astype(np.float64)
    u = -np.array([x, y, z])
    d = cube - p
    t = 2.0 * np.cross(u, d)
    in_tcp = d + w * t + np.cross(u, t)
    fingers = to_numpy(base.agent.robot.get_qpos())[0, 7:9].astype(np.float64)
    return cube, in_tcp, fingers


def _save_grasp(out: Path, frames: list, extra: dict) -> None:
    np.savez_compressed(
        out,
        cube=np.asarray([f[0] for f in frames], np.float32),
        in_tcp=np.asarray([f[1] for f in frames], np.float32),
        fingers=np.asarray([f[2] for f in frames], np.float32),
        **extra,
    )


def task_grasp_plan(spec: dict, out: Path) -> None:
    """Plan the grasp (benchmarks/scenes/grasp.py) with ManiSkill 3's mplib motion
    planner and the functions of its PickCube solution, on PhysX CPU, recording every
    action and the frames of this run. Segment marks: the action index each segment
    starts at."""
    import sapien
    from mani_skill.examples.motionplanning.base_motionplanner.utils import (
        compute_grasp_info_by_obb,
        get_actor_obb,
    )
    from mani_skill.examples.motionplanning.panda.motionplanner import (
        PandaArmMotionPlanningSolver,
    )

    task = spec["task"]
    env = make_env(spec)
    base = env.unwrapped
    actions: list[np.ndarray] = []
    frames = [_grasp_frame(base)]
    step = env.step

    def recording_step(action: Any) -> Any:
        actions.append(np.asarray(action, np.float32).copy())
        result = step(action)
        frames.append(_grasp_frame(base))
        return result

    env.step = recording_step
    planner = PandaArmMotionPlanningSolver(
        env,
        debug=False,
        vis=False,
        base_pose=base.agent.robot.pose,
        visualize_target_grasp_pose=False,
        print_env_info=False,
    )
    cube = base.actors_by_name["cube"]
    # As ManiSkill 3's PickCube solution.
    obb = get_actor_obb(cube)
    approaching = np.array([0, 0, -1])
    target_closing = (
        base.agent.tcp.pose.to_transformation_matrix()[0, :3, 1].cpu().numpy()
    )
    info = compute_grasp_info_by_obb(
        obb, approaching=approaching, target_closing=target_closing, depth=0.025
    )
    grasp = base.agent.build_grasp_pose(approaching, info["closing"], cube.pose.sp.p)
    marks: dict[str, int] = {}

    def move(pose: Any) -> None:
        if planner.move_to_pose_with_screw(pose) == -1:
            raise RuntimeError(f"screw motion to {pose} failed")

    def above(dz: float, dy: float = 0.0) -> Any:
        return sapien.Pose(grasp.p + np.array([0.0, dy, dz]), grasp.q)

    marks["reach"] = len(actions)
    move(grasp * sapien.Pose([0, 0, -task["approach"]]))
    move(grasp)
    marks["close"] = len(actions)
    planner.close_gripper(t=task["close_steps"])
    planner.close_gripper(t=task["hold_steps"])
    marks["lift"] = len(actions)
    move(above(task["lift"]))
    marks["shake"] = len(actions)
    for _ in range(task["shakes"]):
        for dy in (task["shake"], -task["shake"], 0.0):
            move(above(task["lift"], dy))
    marks["lower"] = len(actions)
    move(grasp)
    marks["release"] = len(actions)
    planner.open_gripper(t=task["close_steps"])
    planner.open_gripper(t=task["hold_steps"])
    marks["retreat"] = len(actions)
    move(above(task["retreat"]))
    marks["end"] = len(actions)
    env.close()
    _save_grasp(
        out,
        frames,
        dict(
            actions=np.asarray(actions, np.float32),
            marks=np.asarray([marks[name] for name in task["segments"]], np.int32),
            grasp_pose=np.concatenate([grasp.p, grasp.q]).astype(np.float32),
        ),
    )


def task_grasp(spec: dict, out: Path) -> None:
    """Replay the planned grasp (``task["plan"]``: the planning task's output) and
    record world 0's frames. With ``runs`` (a list of ``offset``: the cube's start
    moved by that vector; one world) it replays once per run, each in a new
    environment, and writes only the cube's height per frame, ``z`` (runs, frames)."""
    runs = spec["task"].get("runs")
    if runs is not None:
        heights = []
        for run in runs:
            moved = json.loads(json.dumps(spec))
            moved["task"].pop("runs")
            cube = next(a for a in moved["actors"] if a["name"] == "cube")
            start = cube["initial_pose"]
            position = [p + d for p, d in zip(start["position"], run["offset"])]
            moved["task"]["init"] = {
                "actor_poses": {"cube": [[*position, *start["orientation"]]]}
            }
            path = out.with_name(out.stem + "_run.npz")
            task_grasp(moved, path)
            heights.append(np.load(path)["cube"][:, 2])
            path.unlink()
        np.savez_compressed(out, z=np.stack(heights).astype(np.float32))
        return
    actions = np.load(spec["task"]["plan"])["actions"]
    env = make_env(spec)
    base = env.unwrapped
    frames = [_grasp_frame(base)]
    for action in actions:
        if base.gpu_sim_enabled:
            env.step(
                torch.as_tensor(np.tile(action, (base.num_envs, 1)), device=base.device)
            )
        else:
            env.step(action)
        frames.append(_grasp_frame(base))
    env.close()
    _save_grasp(out, frames, {})


SOLVED_OBJECTS = {
    "PickCube-v1": (("cube",), "goal_site"),
    "PushCube-v1": (("obj",), "goal_region"),
    "PullCube-v1": (("obj",), "goal_region"),
    "StackCube-v1": (("cubeA", "cubeB"), None),
}
"""Each task's movable objects (attribute names) and goal, for the solutions task."""


class _SeedRecorder:
    """Wraps ``env.step`` and ``env.reset`` while one seed's solution runs."""

    def __init__(self, env: Any, names: tuple[str, ...], goal: str | None, every: int):
        self.env, self.base = env, env.unwrapped
        self.names, self.goal_name, self.every = names, goal, every
        self._step, self._reset = env.step, env.reset
        self.actions: list[np.ndarray] = []
        self.success: list[bool] = []
        self.frames: list[np.ndarray] = []
        self.frame_steps: list[int] = []
        self.qpos0 = self.objects0 = self.goal = None

    def poses(self) -> np.ndarray:
        return np.stack(
            [to_numpy(getattr(self.base, n).pose.raw_pose)[0] for n in self.names]
        ).astype(np.float32)

    def step(self, action: Any) -> Any:
        self.actions.append(np.asarray(action, np.float32).copy())
        result = self._step(action)
        self.success.append(bool(to_numpy(result[-1]["success"]).reshape(-1)[0]))
        if len(self.actions) % self.every == 0:
            self.frames.append(self.poses())
            self.frame_steps.append(len(self.actions))
        return result

    def reset(self, *args: Any, **kwargs: Any) -> Any:
        result = self._reset(*args, **kwargs)
        self.qpos0 = to_numpy(self.base.agent.robot.get_qpos())[0].astype(np.float32)
        self.objects0 = self.poses()
        goal = getattr(self.base, self.goal_name).pose.p if self.goal_name else None
        self.goal = np.zeros(3, np.float32) if goal is None else to_numpy(goal)[0]
        self.frames.append(self.poses())
        self.frame_steps.append(0)
        return result

    def __enter__(self) -> _SeedRecorder:
        self.env.step, self.env.reset = self.step, self.reset
        return self

    def __exit__(self, *_: Any) -> None:
        self.env.step, self.env.reset = self._step, self._reset
        if self.frame_steps[-1] != len(self.actions):
            self.frames.append(self.poses())
            self.frame_steps.append(len(self.actions))


def task_solutions(spec: dict, out: Path) -> None:
    """Run ManiSkill 3's motion planning solution of a task for every seed on PhysX CPU
    and record what a replay needs (Goal 5 design 6.1): per seed the robot's qpos and
    the objects' poses after reset, the goal, every action, ``success`` after every
    step, and the objects' poses every ``every`` steps (and after the last). Seeds are
    concatenated; ``steps`` gives each one's number of actions. A seed whose plan
    failed (the solution returned -1) is kept, with ``planned`` False."""
    from mani_skill.examples.motionplanning.panda import solutions

    task = spec["task"]
    env_id = task["env_id"]
    solve = {
        "PickCube-v1": solutions.solvePickCube,
        "PushCube-v1": solutions.solvePushCube,
        "PullCube-v1": solutions.solvePullCube,
        "StackCube-v1": solutions.solveStackCube,
    }[env_id]
    names, goal_name = SOLVED_OBJECTS[env_id]
    env = gym.make(
        env_id,
        obs_mode="none",
        reward_mode="none",
        control_mode="pd_joint_pos",
        render_mode=None,
        render_backend="none",
        sim_backend="physx_cpu",
        robot_uids="panda",
        sim_config={"sim_freq": task["sim_freq"], "control_freq": task["control_freq"]},
    )
    keys = (
        "seeds", "steps", "planned", "qpos0", "objects0", "goal", "actions", "success",
        "poses", "pose_steps", "final_success",
    )  # fmt: skip
    record: dict[str, list] = {k: [] for k in keys}
    for seed in task["seeds"]:
        with _SeedRecorder(env, names, goal_name, task["every"]) as r:
            result = solve(env, seed=seed, debug=False, vis=False)
        planned = not (isinstance(result, int) and result == -1)
        record["seeds"].append(seed)
        record["steps"].append(len(r.actions))
        record["planned"].append(planned)
        record["qpos0"].append(r.qpos0)
        record["objects0"].append(r.objects0)
        record["goal"].append(r.goal)
        record["actions"] += r.actions
        record["success"] += r.success
        record["poses"] += r.frames
        record["pose_steps"] += r.frame_steps
        record["final_success"].append(
            bool(to_numpy(result[-1]["success"]).reshape(-1)[0]) if planned else False
        )
    env.close()
    dtypes = {
        "seeds": np.int32, "steps": np.int32, "planned": bool, "qpos0": np.float32,
        "objects0": np.float32, "goal": np.float32, "actions": np.float32,
        "success": bool, "poses": np.float32, "pose_steps": np.int32,
        "final_success": bool,
    }  # fmt: skip
    arrays = {k: np.asarray(record[k], dtypes[k]) for k in keys}
    arrays["actions"] = arrays["actions"].reshape(-1, 8)
    np.savez_compressed(out, **arrays)


def _xyzw(raw: np.ndarray) -> np.ndarray:
    """ManiSkill 3 raw poses (p, wxyz) as (p, xyzw) rows."""
    return np.concatenate([raw[..., :3], raw[..., 4:7], raw[..., 3:4]], axis=-1)


def replay_starts(names: list[str], data: Any, offsets: Any = None) -> list[dict]:
    """Per seed: the start of its replay, as ``_apply_start`` takes it (one row);
    ``offsets`` (seeds, 3) moves the first object."""
    seeds = len(data["steps"])
    moved = np.zeros((seeds, 3)) if offsets is None else np.asarray(offsets)
    starts = []
    for k in range(seeds):
        poses = _xyzw(data["objects0"][k].astype(np.float64))
        poses[0, :3] += moved[k]
        starts.append(
            {
                "tracked": "robot",
                "qpos": [data["qpos0"][k].tolist()],
                "actor_poses": {n: [poses[i].tolist()] for i, n in enumerate(names)},
            }
        )
    return starts


def _final_state(base: Any, names: list[str]) -> dict[str, np.ndarray]:
    """What the framework's success checks read, for every world."""
    actors = [base.actors_by_name[n] for n in names]
    agent = base.agent
    left, right = agent.finger1_link, agent.finger2_link
    forces = [
        to_numpy(base.scene.get_pairwise_contact_forces(link, actors[0]))
        for link in (left, right)
    ]
    directions = [
        to_numpy(left.pose.to_transformation_matrix()[..., :3, 1]),
        -to_numpy(right.pose.to_transformation_matrix()[..., :3, 1]),
    ]
    return {
        "final_poses": np.stack([to_numpy(a.pose.raw_pose) for a in actors], axis=1),
        "final_linear": np.stack([to_numpy(a.linear_velocity) for a in actors], 1),
        "final_angular": np.stack([to_numpy(a.angular_velocity) for a in actors], 1),
        "arm_speed": np.abs(to_numpy(agent.robot.get_qvel())[:, :-2]).max(axis=1),
        "finger_force": np.stack(forces, axis=1),
        "finger_direction": np.stack(directions, axis=1),
    }


def _replay_run(env: Any, task: dict, data: Any, run: dict) -> tuple[dict, list]:
    """One replay of every seed in ``env`` (see ``task_replay``). Returns the final
    states and, if ``run["frames"]``, each seed's frames (step, objects' poses)."""
    names = task["objects"]
    settle, every = run.get("settle", 0), task["every"]
    steps = data["steps"]
    ends = steps.cumsum()
    actions = [data["actions"][e - n : e] for n, e in zip(steps, ends)]
    starts = replay_starts(names, data, run.get("offsets"))
    seeds = len(steps)
    base = env.unwrapped
    finals: list[dict[str, np.ndarray] | None] = [None] * seeds
    frames: list[list[tuple[int, np.ndarray]]] = [[] for _ in range(seeds)]

    def held(k: int) -> np.ndarray:
        return np.concatenate([data["qpos0"][k][:7], [1.0]]).astype(np.float32)

    def run_batch(batch: list[int]) -> None:
        lengths = [settle + len(actions[k]) for k in batch]
        # A seed whose plan failed before its first action ends at its start.
        if any(n == 0 for n in lengths):
            state = _final_state(base, names)
            for w in (w for w, n in enumerate(lengths) if n == 0):
                finals[batch[w]] = {k: v[w] for k, v in state.items()}

        def keep_frame(t: int) -> None:
            if not run.get("frames"):
                return
            now = np.stack(
                [to_numpy(base.actors_by_name[n].pose.raw_pose) for n in names], 1
            )
            for w, k in enumerate(batch):
                if t <= lengths[w] and (t % every == 0 or t == lengths[w]):
                    frames[k].append((t, now[w].astype(np.float32)))

        keep_frame(0)
        for t in range(max(lengths)):
            rows = []
            for k in batch:
                i = t - settle
                if i < 0:
                    rows.append(held(k))
                else:
                    rows.append(actions[k][min(i, len(actions[k]) - 1)])
            stacked = np.stack(rows)
            if base.gpu_sim_enabled:
                env.step(torch.as_tensor(stacked, device=base.device))
            else:
                env.step(stacked[0])
            keep_frame(t + 1)
            ending = [w for w in range(len(batch)) if lengths[w] == t + 1]
            if ending:
                state = _final_state(base, names)
                for w in ending:
                    finals[batch[w]] = {k: v[w] for k, v in state.items()}

    if base.gpu_sim_enabled:
        order = run.get("order") or list(range(seeds))
        base.scene_spec["task"]["init"] = {
            "tracked": "robot",
            "qpos": [starts[k]["qpos"][0] for k in order],
            "actor_poses": {
                n: [starts[k]["actor_poses"][n][0] for k in order] for n in names
            },
        }
        env.reset(seed=0)
        run_batch(list(order))
    else:
        for k in range(seeds):
            base.scene_spec["task"]["init"] = starts[k]
            env.reset(seed=0)
            run_batch([k])
    assert all(f is not None for f in finals)
    arrays = {
        key: np.stack([f[key] for f in finals]).astype(np.float32)  # type: ignore[index]
        for key in finals[0]  # type: ignore[union-attr]
    }
    return arrays, frames


def task_replay(spec: dict, out: Path) -> None:
    """Replay recorded solutions (``task["recording"]``, from ``solutions``) in the
    framework's scene (Goal 5 design 6.2), once per entry of ``task["runs"]``, all in
    one environment. PhysX CPU runs one world and the seeds one after another, as they
    were recorded; PhysX GPU runs one world per seed, world w running seed
    ``order[w]``, and a seed that has ended holds its last action. A run may first hold
    each seed's start for ``settle`` control steps, and move the first object's start
    by ``offsets`` (one row per seed).

    Writes, per run and seed in recording order, ``<run>__success`` (judged by
    ``task_success``); for a run with ``finals`` the state the checks read after the
    last action (``<run>__final_poses`` and so on); for a run with ``frames`` the
    objects' positions every ``every`` steps and after the last (``<run>__positions``,
    ``<run>__pose_steps``, seeds concatenated)."""
    task = spec["task"]
    data = np.load(task["recording"])
    seeds = len(data["steps"])
    gpu = spec["run"]["backend"] == "physx_cuda"
    spec = json.loads(json.dumps(spec))
    spec["task"]["init"] = replay_starts(task["objects"], data)[0]
    spec["run"]["num_envs"] = seeds if gpu else 1
    if gpu:
        spec["task"]["init"] = None
    env = make_env(spec)
    arrays: dict[str, np.ndarray] = {}
    for run in task["runs"]:
        finals, frames = _replay_run(env, spec["task"], data, run)
        name = run["name"]
        arrays[f"{name}__success"] = task_success.success(
            task["env_id"], finals, data["goal"]
        )
        if run.get("finals"):
            arrays.update({f"{name}__{k}": v for k, v in finals.items()})
        if run.get("frames"):
            arrays[f"{name}__positions"] = np.concatenate(
                [np.stack([f[1][:, :3] for f in seed]) for seed in frames]
            ).astype(np.float32)
            arrays[f"{name}__pose_steps"] = np.asarray(
                [f[0] for seed in frames for f in seed], np.int32
            )
    env.close()
    np.savez_compressed(out, **arrays)


def _rotation_angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Angle (rad) between xyzw quaternions (as benchmarks/layers/determinism.py)."""
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    ax, aw = a[..., :3], a[..., 3:]
    bx, bw = b[..., :3], b[..., 3:]
    rw = (aw * bw + (ax * bx).sum(-1, keepdims=True))[..., 0]
    rx = aw * bx - bw * ax - np.cross(ax, bx)
    return 2 * np.arctan2(np.linalg.norm(rx, axis=-1), np.abs(rw))


def _summarize(qpos: list, bodies: list, reference_world: int, prismatic: list) -> dict:
    """As benchmarks/layers/determinism.py summarize()."""
    q = np.stack(qpos)
    b = np.stack(bodies)
    ref_q = q[:, reference_world]
    ref_b = b[:, reference_world]
    dq = np.abs(q.astype(np.float64) - ref_q[:, None].astype(np.float64))
    arm = [j for j in range(q.shape[2]) if j not in prismatic]
    fingers = [j for j in prismatic if j < q.shape[2]]
    zero = np.zeros(len(q))
    if b.shape[2]:
        dp = np.linalg.norm(
            b[..., :3].astype(np.float64) - ref_b[:, None, :, :3], axis=-1
        )
        dr = _rotation_angle(
            b[..., 3:], np.broadcast_to(ref_b[:, None, :, 3:], b[..., 3:].shape)
        )
        spread_m, spread_rad = dp.max(axis=(1, 2)), dr.max(axis=(1, 2))
    else:
        spread_m, spread_rad = zero, zero
    return {
        "qpos": ref_q,
        "bodies": ref_b,
        "spread_joint_rad": dq[:, :, arm].max(axis=(1, 2)),
        "spread_finger_m": dq[:, :, fingers].max(axis=(1, 2)) if fingers else zero,
        "spread_body_m": spread_m,
        "spread_body_rad": spread_rad,
    }


def _frame(articulation: Any, actors: list, n: int) -> tuple:
    """Joint positions (N, dof) and actor poses (N, nb, 7; xyzw quaternions)."""
    q = to_numpy(articulation.get_qpos()).astype(np.float32).copy()
    poses = []
    for actor in actors:
        pose = actor.pose
        p = to_numpy(pose.p).astype(np.float32)
        wxyz = to_numpy(pose.q).astype(np.float32)
        poses.append(np.concatenate([p, wxyz[:, 1:], wxyz[:, :1]], axis=1))
    bodies = np.stack(poses, axis=1) if poses else np.zeros((n, 0, 7), np.float32)
    return q, bodies


def task_determinism(spec: dict, out: Path) -> None:
    """Layer 4: run one scene several times in this process; ``out`` is a folder that
    gets ``LABEL.npz`` per run (reference world trajectory and spread over worlds)."""
    task = spec["task"]
    out.mkdir(parents=True, exist_ok=True)
    actions = (
        None if task["actions"] is None else np.asarray(task["actions"], np.float32)
    )
    meta = {}
    for run in task["runs"]:
        run_spec = {k: v for k, v in spec.items() if k != "task"}
        run_spec["run"] = {**spec["run"], "num_envs": run["num_envs"]}
        run_spec["task"] = {"init": {**run["init"], "tracked": task["tracked"]}}
        env = make_env(run_spec)
        base = env.unwrapped
        n = base.num_envs
        if task["tracked"] == "robot":
            articulation = base.agent.robot
        else:
            articulation = base.urdfs[task["tracked"]]
        actors = [base.actors_by_name[name] for name in task["free_actors"]]

        q0, b0 = _frame(articulation, actors, n)
        qs, bs = [q0], [b0]
        start = time.perf_counter()
        for t in range(task["steps"]):
            if actions is None:
                env.step(None)
            elif base.gpu_sim_enabled:
                env.step(
                    torch.as_tensor(np.tile(actions[t], (n, 1)), device=base.device)
                )
            else:
                env.step(actions[t])
            q, b = _frame(articulation, actors, n)
            qs.append(q)
            bs.append(b)
        meta[run["label"]] = {"seconds": round(time.perf_counter() - start, 3)}
        env.close()
        summary = _summarize(qs, bs, run["reference_world"], task["prismatic"])
        np.savez_compressed(out / f"{run['label']}.npz", **summary)
    (out / "meta.json").write_text(json.dumps(meta))


def _nvidia_smi(args: list) -> list:
    import subprocess

    result = subprocess.run(
        ["nvidia-smi", *args, "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=False,
    )
    return [
        [cell.strip() for cell in line.split(",")]
        for line in result.stdout.strip().splitlines()
        if line.strip()
    ]


def _gpu_busy(index: int, threshold: int) -> bool:
    """As benchmarks/layers/throughput.py gpu_busy()."""
    time.sleep(1.0)
    samples = []
    for _ in range(3):
        rows = _nvidia_smi(["--query-gpu=utilization.gpu", f"--id={index}"])
        samples.append(int(rows[0][0]) if rows and rows[0][0].isdigit() else 0)
        time.sleep(0.1)
    return max(samples) > threshold


def _own_memory_mib():
    import os

    for row in _nvidia_smi(["--query-compute-apps=pid,used_memory"]):
        if row[0].isdigit() and int(row[0]) == os.getpid():
            return int(row[1])
    return None


def task_throughput(spec: dict, out: Path) -> None:
    """Speed of env.step (design 5.2), as benchmarks/layers/throughput.py measures MS4:
    warm-up, then timed groups with the GPU synchronized around each."""
    import statistics

    task = spec["task"]
    began = time.perf_counter()
    env = make_env(spec)
    base = env.unwrapped
    gpu = base.gpu_sim_enabled
    if gpu:
        torch.cuda.synchronize()
    init_s = time.perf_counter() - began
    n = base.num_envs
    actions = np.load(task["actions"])  # (period, N, 8)
    period = len(actions)
    if gpu:
        steps_actions = torch.as_tensor(actions, device=base.device)
    else:
        steps_actions = actions[:, 0]

    def synchronize() -> None:
        if gpu:
            torch.cuda.synchronize()

    t = 0
    for _ in range(task["warmup"]):
        env.step(steps_actions[t % period])
        t += 1
    synchronize()
    seconds = []
    retries = 0
    index = task["gpu_index"]
    while len(seconds) < task["groups"]:
        if (
            index is not None
            and _gpu_busy(index, task["busy_utilization"])
            and retries < 3 * task["groups"]
        ):
            retries += 1
            time.sleep(5.0)
            continue
        synchronize()
        start = time.perf_counter()
        for _ in range(task["group_steps"]):
            env.step(steps_actions[t % period])
            t += 1
        synchronize()
        seconds.append(time.perf_counter() - start)
    contacts = None
    if not gpu:
        contacts = sum(len(c.points) for c in base.scene.get_contacts()) / n
    median = statistics.median(seconds)
    ms = 1000 * median / task["group_steps"]
    result = {
        "ms_per_step": ms,
        "env_steps_per_s": n * 1000 / ms,
        "group_ms_per_step": [1000 * s / task["group_steps"] for s in seconds],
        "busy_retries": retries,
        "init_s": init_s,
        "memory_mib": _own_memory_mib() if gpu else None,
        "contacts_per_world": contacts,
    }
    env.close()
    out.write_text(json.dumps(result))


TASKS = {
    "compile": task_compile,
    "tracking": task_tracking,
    "drawer": task_drawer,
    "force_limit": task_force_limit,
    "determinism": task_determinism,
    "throughput": task_throughput,
    "trajectory": task_trajectory,
    "limit_impact": task_limit_impact,
    "grasp_plan": task_grasp_plan,
    "grasp": task_grasp,
    "solutions": task_solutions,
    "replay": task_replay,
}


def main() -> None:
    task, spec_path, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    spec = json.loads(spec_path.read_text())
    out.parent.mkdir(parents=True, exist_ok=True)
    TASKS[task](spec, out)


if __name__ == "__main__":
    main()
