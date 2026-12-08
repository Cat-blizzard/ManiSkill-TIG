"""Replay the generated MS4 drawer URDF in MS3 PhysX at every physics step.

Run in the MS3 environment with the URDF and adjacent drawer_cabinet_spec.json
written by the original drawer measurement. The trace stores world zero.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import gymnasium as gym
import numpy as np
import sapien
import torch
from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.utils.registration import register_env
from mani_skill.utils.structs.types import SimConfig
from protocol import load_protocol, represented_root_xyz
from run_provenance import runtime_provenance


@register_env("DrawerLimitReference-v1", max_episode_steps=1000)
class DrawerLimitReference(BaseEnv):
    SUPPORTED_REWARD_MODES = ["none"]

    def __init__(self, *args, urdf, fixture, **kwargs):
        self.urdf = urdf
        self.fixture = fixture
        self.force = 0.0
        self.positions = []
        self.velocities = []
        self.force_readbacks = []
        super().__init__(*args, robot_uids="none", **kwargs)

    @property
    def _default_sim_config(self):
        return SimConfig(sim_freq=240, control_freq=60)

    def _load_agent(self, options):
        super()._load_agent(options, sapien.Pose())

    def _load_scene(self, options):
        loader = self.scene.create_urdf_loader()
        loader.fix_root_link = True
        loader.disable_self_collisions = True
        builder = loader.parse(str(self.urdf))["articulation_builders"][0]
        yaw = self.fixture["root_yaw"]
        builder.initial_pose = sapien.Pose(
            p=self.fixture["root_position"],
            q=[math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)],
        )
        self.cabinet = builder.build(name="cabinet")
        self.cabinet.active_joints[0].set_friction(0.0)
        for link in self.cabinet.links:
            for body in link._objs:
                body.linear_damping = 0.0
                body.angular_damping = 0.0

    def _initialize_episode(self, env_idx, options):
        pass

    def _before_simulation_step(self):
        self.cabinet.set_qf(
            torch.full((self.num_envs, 1), self.force, device=self.device)
        )
        if self.gpu_sim_enabled:
            self.scene.px.gpu_apply_articulation_qf()
        qf = self.cabinet.get_qf().cpu().numpy()
        if not np.all(qf == self.force):
            raise ValueError(f"PhysX qf control buffer differs from {self.force} N")
        self.force_readbacks.append(float(qf[0, 0]))

    def record(self):
        self.positions.append(self.cabinet.get_qpos()[:, 0].cpu().numpy().copy())
        self.velocities.append(self.cabinet.get_qvel()[:, 0].cpu().numpy().copy())

    def _after_simulation_step(self):
        if self.gpu_sim_enabled:
            self.scene.px.gpu_fetch_articulation_qpos()
            self.scene.px.gpu_fetch_articulation_qvel()
        self.record()

    def evaluate(self):
        return {}

    def get_state_dict(self):
        return self.scene.get_sim_state()

    def _get_obs_extra(self, info):
        return {}


def run(args, fixture, name, phases, replay=None):
    env = gym.make(
        "DrawerLimitReference-v1",
        urdf=args.urdf.resolve(),
        fixture=fixture,
        num_envs=args.num_envs,
        obs_mode="none",
        sim_backend=args.backend,
        render_mode=None,
        render_backend="none",
    )
    try:
        env.reset(seed=0)
        base = env.unwrapped
        actual_backend = "physx_cuda" if base.gpu_sim_enabled else "physx_cpu"
        if actual_backend != args.backend:
            raise RuntimeError(f"Requested {args.backend}, got {actual_backend}")
        sim_hz = round(1 / base.scene.px.timestep)
        control_hz = base.control_freq
        substeps = base.sim_freq // control_hz
        root = base.cabinet.root_pose
        root_xyz = root.p[0].cpu().numpy()
        offset = base.scene.scene_offsets_np[0] if base.gpu_sim_enabled else np.zeros(3)
        root_xyzw = root.q[0].cpu().numpy()[[1, 2, 3, 0]]
        urdf_sha256 = hashlib.sha256(args.urdf.read_bytes()).hexdigest()
        joint = base.cabinet.active_joints[0]._objs[0]
        body = base.cabinet.links_map["drawer"]._objs[0]
        np.testing.assert_allclose(
            [joint.stiffness, joint.damping, joint.friction, *np.ravel(joint.armature)],
            [0, fixture["damping"], 0, 0],
        )
        np.testing.assert_allclose(
            [body.mass, body.linear_damping, body.angular_damping],
            [fixture["drawer_mass"], 0, 0],
            rtol=1e-6,
        )
        limits = base.cabinet.get_qlimits()[0, 0].cpu().numpy()
        np.testing.assert_allclose(limits, [0, fixture["stroke"]], atol=1e-7)
        base.positions.clear()
        base.velocities.clear()
        base.record()
        if replay is not None:
            if urdf_sha256 != replay["urdf_sha256"]:
                raise ValueError("Loaded PhysX URDF differs from the replay protocol")
            np.testing.assert_equal(
                [sim_hz, control_hz], [replay["sim_hz"], replay["control_hz"]]
            )
            np.testing.assert_allclose(
                base.scene.px.timestep, 1 / replay["sim_hz"], rtol=1e-7
            )
            np.testing.assert_allclose(
                root_xyz,
                represented_root_xyz(replay["root_position_m"], offset),
                atol=1e-6,
                rtol=0,
            )
            yaw = replay["root_yaw_rad"] / 2
            expected_q = [0, 0, math.sin(yaw), math.cos(yaw)]
            np.testing.assert_allclose(abs(np.dot(root_xyzw, expected_q)), 1, atol=1e-7)
            np.testing.assert_allclose(
                base.positions[0], replay["initial_q_m"], rtol=0, atol=1e-7
            )
            np.testing.assert_allclose(
                base.velocities[0], replay["initial_v_m_s"], rtol=0, atol=1e-7
            )
        base.force_readbacks[:] = [float(base.cabinet.get_qf()[0, 0].item())]
        labels = ["initial"]
        for label, force, steps in phases:
            if steps % substeps:
                raise ValueError(f"Phase {label} ends between control steps")
            base.force = force
            for _ in range(steps // substeps):
                env.step(None)
            labels.extend([label] * steps)
        q = np.stack(base.positions)
        v = np.stack(base.velocities)
        assert len(q) == len(v) == len(labels) == len(base.force_readbacks)
        assert np.isfinite(q).all() and np.isfinite(v).all()
        path = args.output / f"{args.backend}-{args.num_envs}-{name}"
        np.savez_compressed(
            path.with_suffix(".npz"),
            t_s=np.arange(len(q)) / sim_hz,
            phase=labels,
            force_N=base.force_readbacks,
            qpos_m=q[:, 0],
            qvel_m_s=v[:, 0],
        )
        result = dict(
            backend=actual_backend,
            requested_backend=args.backend,
            backend_system=type(base.scene.px).__name__,
            device=str(base.device),
            sim_hz=sim_hz,
            control_hz=control_hz,
            timestep_s=float(base.scene.px.timestep),
            gravity_m_s2=np.asarray(base.scene.px.get_config().gravity).tolist(),
            enable_tgs=bool(base.scene.px.get_config().enable_tgs),
            actual_initial_root_xyz=root_xyz.tolist(),
            world0_offset_m=offset.tolist(),
            actual_initial_root_xyzw=root_xyzw.tolist(),
            actual_initial_q_m=float(q[0, 0]),
            actual_initial_v_m_s=float(v[0, 0]),
            linear_damping=float(body.linear_damping),
            angular_damping=float(body.angular_damping),
            qf_source="PhysX articulation qf command buffer after set_qf, before scene.step",
            provenance=runtime_provenance("physx"),
            num_envs=args.num_envs,
            mass_kg=float(body.mass),
            joint_damping=float(joint.damping),
            drive_stiffness=float(joint.stiffness),
            joint_friction=float(joint.friction),
            armature=float(np.ravel(joint.armature)[0]),
            joint_limits_m=limits.tolist(),
            urdf_sha256=urdf_sha256,
            world_spread_max_m=float(abs(q - q[:, :1]).max()),
            phases={},
        )
        for label, _, _ in phases:
            mask = np.asarray(labels) == label
            pos = q[mask]
            result["phases"][label] = dict(
                min_q_all_worlds_m=float(pos.min()),
                max_q_all_worlds_m=float(pos.max()),
                end_q_world0_m=float(pos[-1, 0]),
                end_v_world0_m_s=float(v[mask][-1, 0]),
            )
        path.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("urdf", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--backend", choices=["physx_cpu", "physx_cuda"], default="physx_cpu"
    )
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--direct-only", action="store_true")
    parser.add_argument(
        "--protocol-file", type=Path, help="Run just the frozen direct pull/push"
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    fixture = json.loads(args.urdf.with_name("drawer_cabinet_spec.json").read_text())
    replay = load_protocol(args.protocol_file) if args.protocol_file else None
    direct = (
        [(p["name"], p["force_N"], p["physics_steps"]) for p in replay["phases"]]
        if replay is not None
        else [("open", 10.0, 360), ("closed", -10.0, 360)]
    )
    run(args, fixture, "direct-10N", direct, replay)
    if not args.direct_only and replay is None:
        run(args, fixture, "rest", [("rest", 0.0, 240)])
        for force in (5.0, 10.0, 20.0):
            phases = [
                ("open", force, 360),
                ("unload_open", 0.0, 120),
                ("closed", -force, 360),
                ("unload_closed", 0.0, 120),
            ]
            run(args, fixture, f"unload-{force:g}N", phases)


if __name__ == "__main__":
    main()
