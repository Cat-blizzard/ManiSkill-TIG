"""Matched StackCube limit diagnostic on fixed ManiSkill 3 action recordings."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import subprocess
from pathlib import Path
from typing import Any, cast

import mujoco  # pyright: ignore[reportMissingTypeStubs]
import mujoco_warp  # pyright: ignore[reportMissingTypeStubs]
import newton
import numpy as np
import warp as wp
from numpy.typing import NDArray

from benchmarks.ms3 import task_success
from benchmarks.ms3.replay_input import read_recording
from benchmarks.scenes import grasp, tasks
from benchmarks.scenes.env import ParityEnv
from mani_skill.sim.core.pose import Pose
from mani_skill.sim.newton.builders.actor import SOLREF_MODE_RAW
from mani_skill.sim.newton.builders.articulation import SOLREF_MODE_FORCE_SPACE
from mani_skill.sim.newton.sim import NewtonSimConfig

Array = NDArray[Any]

TASK = "StackCube-v1"
REFERENCE = Path("benchmarks/reference/ms3-3.0.1/tasks")
NAMES = tasks.OBJECTS[TASK]
NATIVE_SOLREF = (0.02, 1.0)
LOADED_FORCE_N = 0.5
LIFT_M = 0.005
SLIP_M = 0.002
PAIR_NAMES = ("left_cubeA", "right_cubeA", "cubeB_cubeA", "table_cubeA")


def _sha256(*arrays: Array) -> str:
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(array.tobytes())
    return digest.hexdigest()


class Trace:
    """Read solver output and integrated state after each individual physics step."""

    def __init__(self, env: ParityEnv, native: bool):
        self.env = env
        self.sim: Any = env.scene.physics_sim
        self.solver = self.sim._solver
        self.model, self.data = self.solver.mjw_model, self.solver.mjw_data
        assert env.agent is not None
        self.robot: Any = env.agent.robot
        self.tcp = self.robot.find_link_by_name(grasp.TCP_LINK)
        to_dof = self.solver.mjc_jnt_to_newton_dof.numpy()[0]
        dofs = grasp._finger_dofs(env)  # pyright: ignore[reportPrivateUsage]
        self.joints = np.asarray(
            [int(np.flatnonzero(to_dof == dof).item()) for dof in dofs], dtype=np.intp
        )
        self.to_shape = self.solver.mjc_geom_to_newton_shape.numpy()[0]
        self.shape_body = self.sim.model.shape_body.numpy()
        cube = self._actor_body("cubeA")
        others = [
            self.robot.find_link_by_name(name).body_indices.numpy().item()
            for name in tasks.FINGER_LINKS
        ]
        others += [self._actor_body("cubeB"), self._actor_body("table-workspace")]
        self.pairs = {tuple(sorted((body, cube))): i for i, body in enumerate(others)}
        self.parameters = self._configure_finger_limits(dofs, native)
        self.samples: dict[str, list[Any]] = {}
        self.physics_step = self.sim.physics_step

    def _actor_body(self, name: str) -> int:
        actor: Any = self.env.parity_actors[name].physics_actor
        return int(actor._body_indices.numpy().item())

    def _configure_finger_limits(self, dofs: list[int], native: bool) -> dict[str, Any]:
        custom = self.sim.model.mujoco
        modes = custom.solreflimit_mode.numpy()
        if not np.all(modes[dofs] == SOLREF_MODE_FORCE_SPACE):
            raise ValueError(
                f"expected both current finger limits in force space: {modes[dofs]}"
            )
        baseline = self.model.jnt_solref.numpy().copy()
        solimp = self.model.jnt_solimp.numpy().copy()
        if native:
            solref = custom.solreflimit.numpy()
            solref[dofs] = NATIVE_SOLREF
            modes[dofs] = SOLREF_MODE_RAW
            custom.solreflimit.assign(solref)
            custom.solreflimit_mode.assign(modes)
            self.sim.notify_model_changed(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES)
        actual = cast(Array, self.model.jnt_solref.numpy())
        np.testing.assert_array_equal(self.model.jnt_solimp.numpy(), solimp)
        joint_count = int(actual.shape[-2])
        other = [i for i in range(joint_count) if i not in self.joints]
        np.testing.assert_array_equal(actual[..., other, :], baseline[..., other, :])
        if native:
            np.testing.assert_allclose(
                actual[..., self.joints, :],
                np.broadcast_to(NATIVE_SOLREF, actual[..., self.joints, :].shape),
                atol=1e-7,
            )
        return {
            "joint_names": grasp.FINGER_JOINTS,
            "mjc_joint_ids": self.joints.tolist(),
            "mode": custom.solreflimit_mode.numpy()[dofs].tolist(),
            "ke": self.sim.model.joint_limit_ke.numpy()[dofs].tolist(),
            "kd": self.sim.model.joint_limit_kd.numpy()[dofs].tolist(),
            "compiled_solref": actual[..., self.joints, :].tolist(),
            "compiled_solimp": solimp[..., self.joints, :].tolist(),
            "compiled_joint_range_m": self.model.jnt_range.numpy()[
                ..., self.joints, :
            ].tolist(),
            "compiled_armature": self.model.dof_armature.numpy()[
                ..., self.model.jnt_dofadr.numpy()[self.joints]
            ].tolist(),
            "other_joints_solref_sha256": _sha256(actual[..., other, :]),
        }

    def _limit_rows(self) -> tuple[Array, Array, Array]:
        d = self.data
        rows = int(d.nefc.numpy().item())
        if rows > d.efc.id.shape[1]:
            raise ValueError(f"active constraint rows {rows} exceed constraint storage")
        row_ids = cast(Array, d.efc.id.numpy())[0, :rows]
        row_types = cast(Array, d.efc.type.numpy())[0, :rows]
        forces = cast(Array, d.efc.force.numpy())[0, :rows]
        distances = cast(Array, d.efc.pos.numpy())[0, :rows]
        mj: Any = mujoco
        is_limit = row_types == int(mj.mjtConstraint.mjCNSTR_LIMIT_JOINT)
        joint_rows = is_limit[None, :] & (row_ids == self.joints[:, None])
        return joint_rows.sum(1), joint_rows @ forces, joint_rows @ distances

    def _cube_contacts(self) -> tuple[Array, Array, Array, Array, Array]:
        d = self.data
        count = int(d.nacon.numpy()[0])
        counts = np.zeros(len(PAIR_NAMES), dtype=np.int32)
        normal_rows = np.zeros_like(counts)
        force_magnitudes = np.zeros((len(PAIR_NAMES), 2))
        depths = np.zeros(len(PAIR_NAMES))
        min_gaps = np.full(len(PAIR_NAMES), np.inf)
        if not count:
            return (
                counts,
                normal_rows,
                force_magnitudes,
                depths,
                np.where(counts > 0, min_gaps, 0.0),
            )
        if count > d.contact.geom.shape[0]:
            raise ValueError(f"active contacts {count} exceed contact storage")
        geometries = d.contact.geom.numpy()[:count]
        bodies = self.shape_body[self.to_shape[geometries]]
        contacts = [
            (index, self.pairs[pair])
            for index, row in enumerate(bodies)
            if (pair := tuple(sorted(map(int, row)))) in self.pairs
        ]
        if not contacts:
            return (
                counts,
                normal_rows,
                force_magnitudes,
                depths,
                np.where(counts > 0, min_gaps, 0.0),
            )
        indices, groups = (np.asarray(column) for column in zip(*contacts, strict=True))
        device = d.nacon.device
        warp: Any = wp
        mjw: Any = mujoco_warp
        force = warp.zeros(len(indices), dtype=warp.spatial_vector, device=device)
        ids = warp.array(indices.astype(np.int32), dtype=warp.int32, device=device)
        with warp.ScopedDevice(device):
            mjw.contact_force(self.model, d, ids, False, force)
        local = cast(Array, force.numpy())[:, :3]
        magnitude = np.stack(
            [local[:, 0], np.linalg.norm(local[:, 1:], axis=-1)], axis=-1
        )
        np.add.at(counts, groups, 1)
        distances = cast(Array, d.contact.dist.numpy())[indices]
        normal_address = cast(Array, d.contact.efc_address.numpy())[indices, 0]
        np.add.at(normal_rows, groups, normal_address >= 0)
        np.add.at(force_magnitudes, groups, magnitude)
        np.maximum.at(depths, groups, -distances)
        np.minimum.at(min_gaps, groups, distances)
        return (
            counts,
            normal_rows,
            force_magnitudes,
            depths,
            np.where(counts > 0, min_gaps, 0.0),
        )

    def step(self) -> None:
        self.physics_step()
        count, force, dist = self._limit_rows()
        contacts, contact_rows, contact_forces, contact_depth, contact_gap = (
            self._cube_contacts()
        )
        poses = np.stack(
            [cast(Array, self.env.parity_actors[name].pose.numpy()) for name in NAMES],
            axis=1,
        )
        tcp = self.tcp.pose.numpy()
        qpos = self.robot.get_qpos().numpy()[0, grasp.FINGER_QPOS]
        for key, value in {
            "finger_qpos_m": qpos,
            "joint_limit_rows": count,
            "joint_limit_force_n": force,
            "joint_limit_pos_m": dist,
            "contact_count": contacts,
            "contact_normal_row_count": contact_rows,
            "contact_force_n": contact_forces,
            "contact_penetration_m": contact_depth,
            "contact_min_signed_distance_m": contact_gap,
            "object_pose_xyzw": poses[0],
            "tcp_pose_xyzw": tcp[0],
            "cubeA_in_tcp_m": grasp.in_frame(tcp, poses[:, 0, :3])[0],
        }.items():
            self.samples.setdefault(key, []).append(value)


def _first(predicate: Array) -> int | None:
    """Number the first completed substep as 1."""
    found = np.flatnonzero(predicate)
    return int(found[0] + 1) if len(found) else None


def _events(arrays: dict[str, Array], initial_z: float) -> dict[str, Any]:
    active = arrays["joint_limit_rows"] > 0
    normal = arrays["contact_force_n"][:, :2, 0]
    lifted = arrays["object_pose_xyzw"][:, 0, 2] - initial_z >= LIFT_M
    closed = arrays["gripper_command"] < 0
    measured = (normal >= LOADED_FORCE_N).all(axis=1)
    loaded = _first(closed & lifted & measured)
    pinch = _first(closed & measured)
    first_lift = _first(closed & lifted)

    def first_relative_drift(start: int | None) -> tuple[int | None, float | None]:
        if start is None:
            return None, None
        index = start - 1
        released = np.flatnonzero(~closed[index:])
        end = index + int(released[0]) if len(released) else len(closed)
        relative = arrays["cubeA_in_tcp_m"]
        drift = cast(
            Array, np.linalg.norm(relative[index:end] - relative[index], axis=1)
        )
        first = _first(drift >= SLIP_M)
        return (None if first is None else index + first), float(drift.max())

    prelift_slip, _ = first_relative_drift(pinch)
    slip, slip_max = first_relative_drift(loaded)
    load_loss = None
    limits_to_load_loss = None
    contacts_at_load_loss = None
    if loaded is not None:
        index = loaded - 1
        after_lift = np.arange(len(closed)) >= index
        release = _first(after_lift & ~closed)
        loss = _first(after_lift & closed & ~measured)
        if loss is not None and (release is None or loss < release):
            load_loss = loss
            contacts_at_load_loss = {
                "normal_n": arrays["contact_force_n"][loss - 1, :, 0].tolist(),
                "candidates": arrays["contact_count"][loss - 1].tolist(),
                "normal_rows": arrays["contact_normal_row_count"][loss - 1].tolist(),
                "min_signed_distance_m": arrays["contact_min_signed_distance_m"][
                    loss - 1
                ].tolist(),
            }
        end = load_loss or (len(closed) if release is None else release - 1)
        limits_to_load_loss = arrays["joint_limit_rows"][index:end].sum(axis=0).tolist()
    return {
        "first_close_step": _first(closed),
        "first_limit_step": [_first(active[:, i]) for i in range(2)],
        "first_limit_while_closed_step": [
            _first(closed & active[:, i]) for i in range(2)
        ],
        "first_cubeA_proximity_step": [
            _first(arrays["contact_count"][:, i] > 0) for i in range(2)
        ],
        "first_cubeA_force_step": [_first(normal[:, i] > 0) for i in range(2)],
        "first_loaded_contact_step": [
            _first(normal[:, i] >= LOADED_FORCE_N) for i in range(2)
        ],
        "first_bilateral_pinch_step": pinch,
        "first_relative_drift_after_pinch_step": prelift_slip,
        "first_lift_step": first_lift,
        "first_loaded_lift_step": loaded,
        "first_loss_of_bilateral_load_step": load_loss,
        "contact_at_load_loss": contacts_at_load_loss,
        "joint_limit_rows_from_loaded_lift_to_load_loss_or_release": limits_to_load_loss,
        "first_loaded_slip_step": slip,
        "peak_loaded_drift_m": slip_max,
        "max_lift_m": float(arrays["object_pose_xyzw"][:, 0, 2].max() - initial_z),
        "peak_finger_contact_normal_n": normal.max(axis=0).tolist(),
        "peak_finger_joint_limit_force_n": arrays["joint_limit_force_n"]
        .max(axis=0)
        .tolist(),
    }


def _replay(
    recording: tasks.Recording,
    config: NewtonSimConfig,
    table_b: bool,
    data: tasks.Solutions,
    k: int,
    device: str,
    native: bool,
    out: Path,
) -> dict[str, Any]:
    actions = data.actions[k]
    if len(actions) == 0:
        raise ValueError(f"seed {data.seeds[k]} has no recorded plan")
    env = ParityEnv(
        tasks.replay_scene(recording, stiff_table=table_b),
        num_envs=1,
        device=device,
        control_mode="pd_joint_pos",
        sim_config=config,
    )

    def start(e: ParityEnv) -> None:
        assert e.agent is not None
        e.agent.reset(data.qpos0[k : k + 1])
        for object_index, name in enumerate(NAMES):
            actor = e.parity_actors[name]
            row = tasks.xyzw(data.objects0[k : k + 1, object_index].astype(np.float64))
            actor.set_pose(Pose(row[:, :3], q=row[:, 3:]))
            warp: Any = wp
            still = warp.zeros(1, dtype=warp.vec3f, device="cpu")
            actor.linear_velocity = still
            actor.angular_velocity = still

    env.on_episode_start = start
    try:
        env.reset()
        if table_b:
            grasp.apply_finger_set(env, grasp.SET_B)
        trace = Trace(env, native)
        trace.sim.physics_step = trace.step
        assert env.agent is not None
        initial_qpos = trace.robot.get_qpos().numpy()
        initial_objects = np.stack(
            [cast(Array, env.parity_actors[n].pose.numpy()) for n in NAMES]
        )
        finals: list[dict[str, Array] | None] = [None]
        tasks._replay_batch(  # pyright: ignore[reportPrivateUsage]
            env, NAMES, data, tasks.ReplayRun("plain"), [k], [0], finals, [[]]
        )
        final = finals[0]
        assert final is not None
    finally:
        env.close()
    arrays = {key: np.stack(values) for key, values in trace.samples.items()}
    substeps = recording.sim_freq // recording.control_freq
    arrays["gripper_command"] = np.repeat(actions[:, -1], substeps)
    for key, values in arrays.items():
        if len(values) != len(actions) * substeps:
            raise ValueError(f"{key}: {len(values)} samples for {len(actions)} actions")
        task_success.require_finite(key, values)
    success = task_success.success(
        TASK,
        {key: values[None, ...] for key, values in final.items()},
        data.goal[k : k + 1],
    )
    np.savez_compressed(out, allow_pickle=False, **arrays)
    return {
        "success": bool(success.item()),
        "reference_physx_success": bool(data.final_success[k]),
        "recorded_input_sha256": _sha256(
            data.qpos0[k], data.objects0[k], data.goal[k], actions
        ),
        "initial_state_readback_sha256": _sha256(initial_qpos, initial_objects),
        "substeps": len(arrays["gripper_command"]),
        "finger_limit_parameters": trace.parameters,
        "events": _events(arrays, float(initial_objects[0, 0, 2])),
        "final_cube_positions_m": final["final_poses"][:, :3].tolist(),
        "final_cubeA_speed_m_per_s": float(
            cast(np.float64, np.linalg.norm(final["final_linear"][0]))
        ),
        "final_cubeA_angular_speed_rad_per_s": float(
            cast(np.float64, np.linalg.norm(final["final_angular"][0]))
        ),
        "trace": out.name,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile", choices=("stock-240", "table-b-100"), default="stock-240"
    )
    parser.add_argument("--recording", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    table_b = args.profile == "table-b-100"
    sim_freq, control_freq = (100, 20) if table_b else (240, 60)
    recording = tasks.Recording(TASK, sim_freq, control_freq)
    config = NewtonSimConfig(
        sim_freq=sim_freq,
        control_freq=control_freq,
        use_cuda_graph=False,
        collide_every_substep=table_b,
        solver_iterations=60 if table_b else NewtonSimConfig.solver_iterations,
        line_search_iterations=20
        if table_b
        else NewtonSimConfig.line_search_iterations,
    )
    raw, digest = read_recording(args.recording or REFERENCE / f"{recording.slug}.npz")
    data = tasks.Solutions.from_npz(raw)
    slots = {int(seed): index for index, seed in enumerate(data.seeds)}
    if any(seed not in slots for seed in args.seeds):
        parser.error("seeds must be present in the recording")
    args.out.mkdir(parents=True, exist_ok=True)
    side_results: list[dict[str, Any]] = []
    for repeat in range(args.repeats):
        for seed in args.seeds:
            results: dict[str, Any] = {}
            modes = ("current", "native") if repeat % 2 == 0 else ("native", "current")
            for mode in modes:
                path = args.out / f"seed-{seed}-{mode}-{repeat + 1}.npz"
                row = _replay(
                    recording,
                    config,
                    table_b,
                    data,
                    slots[seed],
                    args.device,
                    mode == "native",
                    path,
                )
                results[mode] = row
                print(
                    f"seed {seed}, repeat {repeat + 1}, {mode}, success {row['success']}",
                    flush=True,
                )
            for key in ("recorded_input_sha256", "initial_state_readback_sha256"):
                if results["current"][key] != results["native"][key]:
                    raise ValueError(f"seed {seed}: A/B mismatch for {key}")
            for key in (
                "compiled_solimp",
                "compiled_joint_range_m",
                "compiled_armature",
                "other_joints_solref_sha256",
            ):
                a = results["current"]["finger_limit_parameters"][key]
                b = results["native"]["finger_limit_parameters"][key]
                if a != b:
                    raise ValueError(f"seed {seed}: A/B mismatch for {key}")
            side_results.append({"seed": seed, "repeat": repeat + 1, **results})
    device: Any = wp.get_device(args.device)
    report = {
        "commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "diagnostic_source_sha256": hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest(),
        "dependencies": {
            name: importlib.metadata.version(name)
            for name in ("newton", "mujoco-warp", "mujoco", "warp-lang")
        },
        "device": str(device.name),
        "recording_sha256": digest,
        "profile": args.profile,
        "sim_freq": sim_freq,
        "control_freq": control_freq,
        "candidate_table_contact": tasks.TABLE_CONTACT_PARAMS if table_b else None,
        "candidate_finger_armature": grasp.SET_B.armature if table_b else None,
        "solver_iterations": config.solver_iterations,
        "line_search_iterations": config.line_search_iterations,
        "collide_every_substep": config.collide_every_substep,
        "use_cuda_graph": config.use_cuda_graph,
        "contact_groups": PAIR_NAMES,
        "contact_force_columns": ("normal", "sum_of_point_tangent_magnitudes"),
        "contact_load_threshold_n": LOADED_FORCE_N,
        "lift_threshold_m": LIFT_M,
        "slip_threshold_m": SLIP_M,
        "results": side_results,
    }
    (args.out / "summary.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
