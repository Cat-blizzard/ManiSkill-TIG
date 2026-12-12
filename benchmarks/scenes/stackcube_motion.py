"""Generate a StackCube grasp carry and support-gated release from archived starts."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, cast

import mujoco_warp  # pyright: ignore[reportMissingTypeStubs]
import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation  # pyright: ignore[reportMissingTypeStubs]

from benchmarks.ms3 import task_success
from benchmarks.scenes import tasks
from benchmarks.scenes.env import ParityEnv
from benchmarks.scenes.physical_replay import (
    recording_inputs,
    replay_config,
    write_commands,
)
from benchmarks.scenes.throughput import panda_tcp
from mani_skill.sim.core.pose import Pose

Array = tasks.Array
TASK = "StackCube-v1"
NAMES = tasks.OBJECTS[TASK]
STACK_HEIGHT = 2 * tasks.HALF
MAX_PLACEMENT_STEPS = 180
SUPPORT_STEPS = 2
SUPPORTED_FRACTION = 0.6
TRANSLATION_LOOKAHEAD_M = 0.0025
STACK_ALIGNMENT_M = 0.006
MAX_VERTICAL_ENGAGEMENT_M = 0.0015


@dataclass(frozen=True)
class Release:
    control_index: int
    relative_center_z_mm: float
    surface_gap_mm: float
    cube_b_support_n: float
    cube_weight_n: float
    cube_a_speed_m_s: float
    cube_a_angular_rad_s: float
    stable_control_steps: int


@dataclass
class Plan:
    """Preserve the archived grasp/carry, replace the premature opening."""

    prefix: Array
    opening: Array
    commands: list[Array] = field(default_factory=lambda: [])
    arm_anchor: Array | None = None
    supported_steps: int = 0
    placement_steps: int = 0
    status: str = "placing"
    release: Release | None = None

    @classmethod
    def from_archive(cls, actions: Array) -> Plan:
        closed = np.flatnonzero(actions[:, -1] < 0)
        if not len(closed) or closed[-1] + 1 == len(actions):
            raise ValueError(
                "expected the archived motion to grasp and subsequently release"
            )
        opening = int(closed[-1] + 1)
        return cls(actions[:opening], actions[opening:, -1])

    def next_archive(self) -> Array | None:
        tick = len(self.commands)
        if tick < len(self.prefix):
            return self.prefix[tick].copy()
        if self.release is None:
            return None
        since_release = tick - self.release.control_index
        if since_release == len(self.opening):
            self.status = "complete"
            return None
        assert self.arm_anchor is not None
        return np.r_[self.arm_anchor, self.opening[since_release]].astype(np.float32)


class StackContacts:
    """Read actual upward solver force from cube B onto cube A."""

    def __init__(self, env: ParityEnv) -> None:
        sim: Any = env.scene.physics_sim
        solver = sim._solver
        self.model: Any = solver.mjw_model
        self.data: Any = solver.mjw_data
        self.geom_to_shape = solver.mjc_geom_to_newton_shape.numpy()
        self.shape_to_body = sim.model.shape_body.numpy()
        actors = [cast(Any, env.parity_actors[name].physics_actor) for name in NAMES]
        self.a, self.b = [cast(Array, actor._body_indices.numpy()) for actor in actors]
        self.weight = sim.model.body_mass.numpy()[self.a] * 9.81

    def support(self) -> Array:
        d = self.data
        count = int(d.nacon.numpy()[0])
        force = np.zeros(len(self.a), dtype=np.float64)
        if count == 0:
            return force
        world = d.contact.worldid.numpy()[:count]
        geom = d.contact.geom.numpy()[:count]
        active = d.contact.efc_address.numpy()[:count, 0] >= 0
        shape = self.geom_to_shape[world[:, None], geom]
        body = self.shape_to_body[shape]
        ab = (body[:, 0] == self.a[world]) & (body[:, 1] == self.b[world])
        ba = (body[:, 0] == self.b[world]) & (body[:, 1] == self.a[world])
        selected = np.flatnonzero(active & (ab | ba))
        if not selected.size:
            return force
        with wp.ScopedDevice(d.nacon.device):
            warp: Any = wp
            ids = warp.array(
                selected.astype(np.int32), dtype=wp.int32, device=d.nacon.device
            )
            values = warp.zeros(
                len(selected), dtype=wp.spatial_vectorf, device=d.nacon.device
            )
            mjw: Any = mujoco_warp
            mjw.contact_force(self.model, d, ids, True, values)
        # MuJoCo reports the force on geom[1].
        on_a_z = cast(Array, values.numpy())[:, 2] * np.where(ba[selected], 1.0, -1.0)
        np.add.at(force, world[selected], on_a_z)
        return force


def orientation_distance(expected: Array, actual: Array) -> Array:
    return Rotation.from_matrix(expected @ actual.T).as_rotvec()


def step_arm(q: Array, displacement: Array, orientation: Array, limits: Array) -> Array:
    """Map a bounded local Cartesian correction to an absolute arm command."""
    p, rotation = panda_tcp(q)
    jacobian = np.empty((6, 7))
    eps = 1e-5
    for j in range(7):
        perturbation = np.zeros(7)
        perturbation[j] = eps
        p_next, r_next = panda_tcp(q + perturbation)
        jacobian[:3, j] = (p_next - p) / eps
        jacobian[3:, j] = orientation_distance(r_next, rotation) / eps
    turn = np.clip(orientation_distance(orientation, rotation), -0.01, 0.01)
    error = np.r_[displacement, turn]
    normal = jacobian @ jacobian.T + 1e-4 * np.eye(6)
    correction = cast(Array, jacobian.T @ np.linalg.solve(normal, error))
    return np.clip(q + np.clip(correction, -0.02, 0.02), limits[:, 0], limits[:, 1])


def place(
    plan: Plan,
    q: Array,
    limits: Array,
    orientation: Array,
    relative: Array,
    gap: float,
    speed: float,
    angular: float,
    upward_force: float,
    weight: float,
) -> Array | None:
    if plan.placement_steps == MAX_PLACEMENT_STEPS:
        plan.status = "support_timeout"
        return None
    plan.placement_steps += 1
    overlap = np.linalg.norm(relative[:2]) <= np.linalg.norm([tasks.HALF] * 2) + 0.005
    at_stack = overlap and abs(relative[2] - STACK_HEIGHT) <= 0.005
    supported = at_stack and upward_force >= SUPPORTED_FRACTION * weight
    stationary = speed <= 0.01 and angular <= 0.5
    plan.supported_steps = plan.supported_steps + 1 if supported and stationary else 0

    if plan.supported_steps >= SUPPORT_STEPS:
        plan.arm_anchor = q.copy()
        plan.release = Release(
            control_index=len(plan.commands),
            relative_center_z_mm=float(relative[2] * 1000),
            surface_gap_mm=gap * 1000,
            cube_b_support_n=upward_force,
            cube_weight_n=weight,
            cube_a_speed_m_s=speed,
            cube_a_angular_rad_s=angular,
            stable_control_steps=plan.supported_steps,
        )
        return plan.next_archive()

    if supported or (gap < -MAX_VERTICAL_ENGAGEMENT_M and at_stack):
        if plan.arm_anchor is None:
            plan.arm_anchor = q.copy()
        target = plan.arm_anchor
    elif relative[2] < tasks.HALF and not supported:
        plan.status = "payload_below_stack"
        return None
    else:
        plan.arm_anchor = None
        xy = -relative[:2]
        far = np.linalg.norm(xy) > STACK_ALIGNMENT_M
        displacement = np.zeros(3)
        if far:
            # Center the held cube while it clears the supporting face.
            displacement[:2] = np.clip(
                xy, -TRANSLATION_LOOKAHEAD_M, TRANSLATION_LOOKAHEAD_M
            )
            displacement[2] = min(max(0.003 - gap, 0), TRANSLATION_LOOKAHEAD_M)
        else:
            displacement[2] = -np.clip(gap + 0.0007, 0.00015, TRANSLATION_LOOKAHEAD_M)
        target = step_arm(q, displacement, orientation, limits)
    return np.r_[target, plan.prefix[-1, -1]].astype(np.float32)


def surface_extent(poses: Array) -> Array:
    world_z = Rotation.from_quat(poses[:, 3:]).as_matrix()[:, 2]
    return tasks.HALF * np.abs(world_z).sum(axis=1)


def generate(
    recording: tasks.Recording, data: tasks.Solutions, device: str
) -> tuple[list[Array], list[dict[str, Any]]]:
    if not device.startswith("cuda"):
        raise ValueError("Stack generation needs MuJoCo Warp GPU contact readback")
    plans = [Plan.from_archive(actions) for actions in data.actions]
    cfg = replay_config(recording, integrator="discrete")
    env = ParityEnv(
        tasks.replay_scene(recording),
        num_envs=len(plans),
        device=device,
        control_mode="pd_joint_pos",
        sim_config=cfg,
    )

    def reset(e: ParityEnv) -> None:
        assert e.agent is not None
        e.agent.reset(data.qpos0.astype(np.float32))
        warp: Any = wp
        still = warp.zeros(len(plans), dtype=wp.vec3f, device="cpu")
        for i, name in enumerate(NAMES):
            actor = e.parity_actors[name]
            rows = tasks.xyzw(data.objects0[:, i].astype(np.float64))
            actor.set_pose(Pose(rows[:, :3], q=rows[:, 3:]))
            actor.linear_velocity = still
            actor.angular_velocity = still

    env.on_episode_start = reset
    try:
        env.reset()
        if (
            env.get_runtime_config()["simulation"]["compiled"]["integrator"]
            != "discrete"
        ):
            raise RuntimeError("stack generation requires the discrete integrator")
        assert env.agent is not None
        robot: Any = env.agent.robot
        qlimits = robot.get_qlimits().numpy()[:, :7]
        a, b = [env.parity_actors[name] for name in NAMES]
        reader = StackContacts(env)
        orientations = [panda_tcp(p.prefix[-1, :7])[1] for p in plans]
        previous = np.stack([p.prefix[0] for p in plans])
        while True:
            commands: list[Array | None] = [None] * len(plans)
            placing: list[int] = []
            for i, plan in enumerate(plans):
                if plan.status != "placing":
                    continue
                commands[i] = plan.next_archive()
                if commands[i] is None and plan.status == "placing":
                    placing.append(i)
            if placing:
                ap, bp = a.pose.numpy(), b.pose.numpy()
                qpos = robot.get_qpos().numpy()[:, :7]
                gap = ap[:, 2] - bp[:, 2] - surface_extent(ap) - surface_extent(bp)
                relative = ap[:, :3] - bp[:, :3]
                speed = np.linalg.norm(cast(Array, a.linear_velocity.numpy()), axis=1)
                angular = np.linalg.norm(
                    cast(Array, a.angular_velocity.numpy()), axis=1
                )
                force = reader.support()
                for i in placing:
                    commands[i] = place(
                        plans[i],
                        qpos[i],
                        qlimits[i],
                        orientations[i],
                        relative[i],
                        float(gap[i]),
                        float(speed[i]),
                        float(angular[i]),
                        float(force[i]),
                        float(reader.weight[i]),
                    )
            if all(command is None for command in commands):
                break
            mask = np.asarray(
                [command is not None for command in commands], dtype=np.bool_
            )
            previous[mask] = np.stack(
                [command for command in commands if command is not None]
            )
            for plan, command in zip(plans, commands, strict=True):
                if command is not None:
                    plan.commands.append(command.copy())
            env.step(previous)
    finally:
        env.close()

    return (
        [np.stack(plan.commands) for plan in plans],
        [
            {
                "seed": int(seed),
                "status": plan.status,
                "extra_closed_control_steps": (
                    plan.release.control_index - len(plan.prefix)
                    if plan.release is not None
                    else plan.placement_steps
                ),
                "release": asdict(plan.release) if plan.release is not None else None,
            }
            for seed, plan in zip(data.seeds, plans, strict=True)
        ],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    recording, data, sha256 = recording_inputs(
        TASK, source=args.source, seeds=args.seeds
    )
    actions, rows = generate(recording, data, args.device)
    for saved in actions:
        task_success.require_finite("stack generation", saved)
    args.out.mkdir(parents=True, exist_ok=True)
    write_commands(args.out / "actions.npz", recording, sha256, data.seeds, actions)
    (args.out / "generation.json").write_text(
        json.dumps(
            {
                "archive_sha256": sha256,
                "generation_integrator": "discrete",
                "release_supported": sum(row["status"] == "complete" for row in rows),
                "rows": rows,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf8",
    )
    released = sum(row["status"] == "complete" for row in rows)
    print(f"support-gated releases {released} / {len(rows)}")


if __name__ == "__main__":
    main()
