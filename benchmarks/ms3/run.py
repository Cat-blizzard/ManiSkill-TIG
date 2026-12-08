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
import torch
from parity_env import ParityEnv, zero_physx_defaults  # noqa: F401 (registers the env)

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


def task_tracking(spec: dict, out: Path) -> None:
    """Replay a joint target sequence with pd_joint_pos (M1's three-way comparison)."""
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
    np.savez_compressed(
        out,
        qpos=np.stack(qpos).astype(np.float32),
        tcp=np.stack(tcps).astype(np.float32),
    )
    out.with_suffix(".json").write_text(
        json.dumps(dict(seconds=round(elapsed, 2), touching_contacts_cpu=touching))
    )


def task_drawer(spec: dict, out: Path) -> None:
    """Pull and push the generated drawer with a joint force (M1's drawer test)."""
    task = spec["task"]
    env = make_env(spec)
    base = env.unwrapped
    cabinet = next(iter(base.urdfs.values()))
    if spec["run"].get("variant") == "zeroed":
        zero_physx_defaults(cabinet)
    drawer = cabinet.links_map[task["drawer_link"]]
    handle_local = np.asarray(task["handle_in_drawer"], dtype=np.float64)

    def rotate_wxyz(q: np.ndarray, v: np.ndarray) -> np.ndarray:
        w, xyz = q[:, :1], q[:, 1:]
        t = 2.0 * np.cross(xyz, v)
        return v + w * t + np.cross(xyz, t)

    qs, hs = [], []

    def record() -> None:
        qs.append(to_numpy(cabinet.get_qpos())[:, 0].astype(np.float64))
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
    env.close()
    np.savez_compressed(
        out, qpos=np.stack(qs, axis=1).astype(np.float64), handle=np.stack(hs, axis=1)
    )
    out.with_suffix(".json").write_text(
        json.dumps(
            dict(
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
        if spec["run"].get("variant") == "zeroed":
            zero_physx_defaults(rig)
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
        rows.append(
            dict(
                case=case["name"],
                F_eff_min=float((mass * v / t).min()),
                F_eff_max=float((mass * v / t).max()),
                joint_friction=float(slide._objs[0].friction),
            )
        )
        env.close()
    out.write_text(json.dumps(rows, indent=1))


TASKS = {
    "compile": task_compile,
    "tracking": task_tracking,
    "drawer": task_drawer,
    "force_limit": task_force_limit,
}


def main() -> None:
    task, spec_path, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    spec = json.loads(spec_path.read_text())
    out.parent.mkdir(parents=True, exist_ok=True)
    TASKS[task](spec, out)


if __name__ == "__main__":
    main()
