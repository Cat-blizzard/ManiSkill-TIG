"""Compare the first tick after four closed controls on identical StackCube inputs.

Reproduce an archived approach with one integrator. At the selected control
boundary, generate contacts once and give two independent MuJoCo Warp solvers
the same state, command and contacts. Neither result feeds the approach.
This is a cold one-step diagnostic, not an episode success metric.

    python -m benchmarks.stackcube_onset --out onset.json --seeds 1 10
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import mujoco_warp as mjw  # pyright: ignore[reportMissingTypeStubs]
import numpy as np
import warp as wp
from numpy.typing import NDArray

from benchmarks.common.solver_probe import (
    array_digest,
    contact_hashes,
    create_probe_solver,
)
from benchmarks.scenes import grasp, tasks
from benchmarks.scenes.env import ParityEnv
from benchmarks.scenes.physical_replay import recording_inputs, replay_config
from mani_skill.sim.core.pose import Pose
from mani_skill.sim.newton.contact_query import pairwise_contact_forces

Array = NDArray[Any]
ENGINES = ("implicitfast", "discrete")


def _control(actions: Array) -> int:
    """Index of the command to test, four full controls after first closure."""
    closed = np.flatnonzero(actions[:, 7] < 0)
    if not closed.size:
        raise ValueError("missing gripper closure")
    start = int(closed[0])
    index = start + 4
    if index >= len(actions) or not np.all(
        actions[start : index + 1, 7] == actions[start, 7]
    ):
        raise ValueError("need five consecutive matching closing targets")
    return index


def _inputs(sim: Any, contacts: Any) -> str:
    n = int(contacts.rigid_contact_count.numpy()[0])
    if not 0 <= n <= contacts.rigid_contact_max:
        raise RuntimeError("Newton contact overflow")
    fields = [
        getattr(owner, name).numpy()
        for owner, names in (
            (sim.state, ("joint_q", "joint_qd", "body_q", "body_qd", "body_f")),
            (
                sim.control,
                ("joint_target_q", "joint_target_qd", "joint_f", "joint_act"),
            ),
        )
        for name in names
    ]
    fields.extend(
        getattr(contacts, "rigid_contact_" + field).numpy()[:n]
        for field in ("shape0", "shape1", "point0", "point1", "normal")
    )
    return array_digest(fields)


def _contacts(
    sim: Any, solver: Any, cube: Any, fingers: list[Any]
) -> tuple[tuple[str, str], dict[str, Array]]:
    """Separate collision witnesses, active constraints and actual finger forces."""
    d = solver.mjw_data
    n = int(d.nacon.numpy()[0])
    if not 0 <= n <= d.naconmax:
        raise RuntimeError("MuJoCo Warp contact overflow")
    fields: dict[str, Array] = {
        key: getattr(d.contact, key).numpy()[:n]
        for key in (
            "worldid",
            "geom",
            "dist",
            "pos",
            "frame",
            "includemargin",
            "dim",
            "friction",
            "solref",
            "solreffriction",
            "solimp",
        )
    }
    worlds, geom = fields["worldid"], fields["geom"]
    mapping: Array = solver.mjc_geom_to_newton_shape.numpy()
    if (geom < 0).any() or len(mapping) not in (1, sim.num_envs):
        raise RuntimeError("expected rigid geometries in a replicated scene")
    shapes = mapping[worlds[:, None] % len(mapping), geom]
    if (shapes < 0).any():
        raise RuntimeError("contact references a missing shape")
    bodies = sim.model.shape_body.numpy()[shapes]
    active = d.contact.efc_address.numpy()[:n, 0] >= 0
    counts = np.zeros((sim.num_envs, 2), dtype=np.int32)
    constrained = np.zeros_like(counts)
    penetration = np.zeros_like(counts, dtype=np.float64)
    forces: list[Array] = []
    cube_ids = sim._contact_bodies(cube)
    target = cube_ids[0].numpy()[worlds, cube_ids[1]]
    for i, finger in enumerate(fingers):
        ids = sim._contact_bodies(finger)
        link = ids[0].numpy()[worlds, ids[1]]
        pair = ((bodies[:, 0] == link) & (bodies[:, 1] == target)) | (
            (bodies[:, 1] == link) & (bodies[:, 0] == target)
        )
        np.add.at(counts[:, i], worlds[pair], 1)
        np.add.at(constrained[:, i], worlds[pair & active], 1)
        np.maximum.at(penetration[:, i], worlds[pair], -fields["dist"][pair])
        forces.append(
            pairwise_contact_forces(
                solver, sim.model.shape_body, ids, cube_ids, sim.num_envs
            )
        )
    return contact_hashes(list(fields.values())), {
        "witness_count": counts,
        "active_count": constrained,
        "penetration_m": penetration,
        "force_on_finger_world_N": np.stack(forces, axis=1),
    }


def _fork(
    env: ParityEnv, solvers: dict[str, Any], contacts: Any, output: Any
) -> tuple[dict[str, Any], dict[str, Array]]:
    sim: Any = env.scene.physics_sim
    robot: Any = cast(Any, env.agent).robot
    fingers = [robot.find_link_by_name(name) for name in grasp.FINGER_LINKS]
    sim.state.clear_forces()
    sim._collision_pipeline.collide(sim.state, contacts)
    signature = _inputs(sim, contacts)
    q = robot.get_qpos().numpy()[:, grasp.FINGER_QPOS]
    v = robot.get_qvel().numpy()[:, grasp.FINGER_QPOS]
    rows: dict[str, Array] = {
        "q_m": q,
        "v_m_s": v,
        "target_m": robot.get_drive_targets().numpy()[:, grasp.FINGER_QPOS],
    }
    hashes: dict[str, tuple[str, str]] = {}
    for engine, solver in solvers.items():
        d = solver.mjw_data
        # Require state import on every call, even when reusing a solver.
        if solver._update_data_interval != 1:
            raise RuntimeError("each fork must start from the supplied Newton state")
        d.qacc_warmstart.zero_()
        solver.step(sim.state, output, sim.control, contacts, sim.timestep)
        if _inputs(sim, contacts) != signature:
            raise RuntimeError("solver modified the shared state, commands or contacts")
        flags: Array = d.overflow.numpy().astype(np.int64)
        allowed = int(mjw.OverflowType.ITERATIONS | mjw.OverflowType.LS_ITERATIONS)
        if (flags & ~allowed).any():
            raise RuntimeError(f"unexpected solver overflow {flags}")
        model = solver.mj_model
        indices = [
            next(i for i in range(model.njnt) if model.joint(i).name.endswith(name))
            for name in grasp.FINGER_JOINTS
        ]
        dofs = model.jnt_dofadr[indices]
        next_v = d.qvel.numpy()[:, dofs]
        np.testing.assert_allclose(
            d.qpos.numpy()[:, model.jnt_qposadr[indices]],
            q + sim.timestep * next_v,
            rtol=0,
            atol=1e-7,
        )
        hashes[engine], result = _contacts(
            sim, solver, env.parity_actors["cubeA"], fingers
        )
        result.update(
            v_next_m_s=next_v,
            qacc_m_s2=d.qacc.numpy()[:, dofs],
            smooth_qacc_m_s2=d.qacc_smooth.numpy()[:, dofs],
            drive_N=d.qfrc_actuator.numpy()[:, dofs],
            smooth_N=d.qfrc_smooth.numpy()[:, dofs],
            constraint_N=d.qfrc_constraint.numpy()[:, dofs],
            iterations=d.solver_niter.numpy().copy(),
            flags=flags,
        )
        rows.update({f"{engine}/{k}": value for k, value in result.items()})
    if len({h[1] for h in hashes.values()}) != 1:
        raise RuntimeError(
            "converted contact geometry or material differs across solvers"
        )
    if any(not np.isfinite(value).all() for value in rows.values()):
        raise RuntimeError("nonfinite probe result")
    return {
        "input_sha256": signature,
        "contact_sha256": {k: h[0] for k, h in hashes.items()},
        "same_row_order": len({h[0] for h in hashes.values()}) == 1,
        "contact_multiset_sha256": hashes["implicitfast"][1],
    }, rows


def probe(
    approach: str, device: str, seeds: Sequence[int] | None = None
) -> dict[str, Any]:
    """Return measurements in seed order, with one input fingerprint per boundary."""
    if approach not in ENGINES:
        raise ValueError(f"unknown approach integrator {approach!r}")
    rec, data, sha = recording_inputs("StackCube-v1", seeds=seeds)
    steps = np.array([_control(a) for a in data.actions])
    n = len(steps)
    cfg = replay_config(rec, graph=False, integrator=approach)

    def start(env: ParityEnv) -> None:
        assert env.agent is not None
        env.agent.reset(data.qpos0.astype(np.float32))
        warp: Any = wp
        still = warp.zeros(n, dtype=warp.vec3f, device="cpu")
        for i, name in enumerate(tasks.OBJECTS[rec.task]):
            pose = tasks.xyzw(data.objects0[:, i].astype(np.float64))
            actor = env.parity_actors[name]
            actor.set_pose(Pose(pose[:, :3], q=pose[:, 3:]))
            actor.linear_velocity = still
            actor.angular_velocity = still

    env = ParityEnv(
        tasks.replay_scene(rec),
        num_envs=n,
        device=device,
        control_mode="pd_joint_pos",
        sim_config=cfg,
    )
    try:
        env.on_episode_start = start
        env.reset()
        assert env.agent is not None
        sim: Any = env.scene.physics_sim
        solvers = {
            key: create_probe_solver(
                key, sim.model, cfg.contacts_per_world, cfg.solver_iterations, 0.2
            )
            for key in ENGINES
        }
        options: dict[str, Any] = {}
        for key, solver in solvers.items():
            opt = solver.mjw_model.opt
            effective = mjw.IntegratorType(int(opt.integrator)).name.lower()
            if effective != key:
                raise RuntimeError(f"expected {key}, compiled {effective}")
            options[key] = {
                "integrator": effective,
                "iterations": int(opt.iterations),
                "line_search_iterations": int(opt.ls_iterations),
                "tolerance_range": [
                    float(f(opt.tolerance.numpy())) for f in (np.min, np.max)
                ],
                "line_search_tolerance_range": [
                    float(f(opt.ls_tolerance.numpy())) for f in (np.min, np.max)
                ],
            }
        contacts = sim._collision_pipeline.contacts()
        output = sim.model.state()
        groups: dict[str, Any] = {}
        samples: dict[int, dict[str, Any]] = {}
        for t in range(int(steps.max()) + 1):
            commands = np.stack([a[min(t, len(a) - 1)] for a in data.actions]).astype(
                np.float32
            )
            env.agent.set_action(commands)
            selected = np.flatnonzero(steps == t)
            if selected.size:
                tick = sim.physics_steps
                group, rows = _fork(env, solvers, contacts, output)
                groups[str(tick)] = group
                for i in selected:
                    np.testing.assert_allclose(
                        rows["target_m"][i], -0.01, rtol=0, atol=1e-7
                    )
                    samples[int(i)] = {
                        "seed": int(data.seeds[i]),
                        "action": commands[i].tolist(),
                        "physics_steps_before": tick,
                        **{key: arr[i].tolist() for key, arr in rows.items()},
                    }
            if len(samples) < n:
                env.step(None)
        return {
            "fixture_sha256": sha,
            "approach": env.get_runtime_config(),
            "dt_s": sim.timestep,
            "closed_controls": 4,
            "forks": options,
            "groups": groups,
            "samples": [samples[i] for i in range(n)],
        }
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--approach", choices=ENGINES, default="implicitfast")
    parser.add_argument("--seeds", nargs="+", type=int)
    args = parser.parse_args()
    path: Path = args.out
    if path.exists():
        parser.error(f"output exists: {path}")
    report = probe(args.approach, args.device, args.seeds)
    text = json.dumps(report, indent=2, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as file:
        file.write(text + "\n")
    print(f"Wrote {len(report['samples'])} paired samples to {path}")


if __name__ == "__main__":
    main()
