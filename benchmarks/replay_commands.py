"""Replay a measured PickCube command archive without a policy in the loop.

Use --execution direct for per-tick measurements from the Newton solver.
Use --execution eager or graph to check the public task at control boundaries.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, cast

import numpy as np

from benchmarks.scenes.box_geometry import Array, rotation, support_gap
from benchmarks.scenes.pick_commands import (
    FINGERS,
    HALF,
    URDF,
    Commands,
    array_digest,
    finger_gaps,
)
from mani_skill.envs import make
from mani_skill.envs.tasks.pick_cube import PickCube
from mani_skill.sim.core.pose import Pose
from mani_skill.sim.newton.sim import NewtonSimConfig


def _contact_rows(sim: Any, body_ids: Array) -> tuple[Array, Array, Array]:
    """Active normal impulses for cube vs table, left and right finger.

    Elliptic contacts use the first EFC row as the normal force. Do not
    include inactive candidate rows, static geometry or another world.
    """
    solver = sim._solver
    data = solver.mjw_data
    n = int(data.nacon.numpy()[0])
    if n > data.naconmax:
        raise RuntimeError("solver contact capacity exceeded")
    if n < 0:
        raise RuntimeError("negative solver contact count")
    size = len(body_ids)
    impulse = np.zeros((size, 3), np.float64)
    counts = np.zeros((size, 3), np.int32)
    distance = np.full((size, 3), np.inf)
    if n:
        c = data.contact
        world = c.worldid.numpy()[:n]
        geoms = c.geom.numpy()[:n]
        row = c.efc_address.numpy()[:n, 0]
        valid = (row >= 0) & (world >= 0) & (world < size) & (geoms >= 0).all(1)
        w = world[valid]
        mapping = solver.mjc_geom_to_newton_shape.numpy()
        shape = mapping[
            (w if len(mapping) > 1 else np.zeros_like(w))[:, None], geoms[valid]
        ]
        if np.any(row[valid] >= data.efc.force.shape[1]):
            raise RuntimeError("invalid contact constraint row")
        body = sim.model.shape_body.numpy()[np.maximum(shape, 0)]
        normal = data.efc.force.numpy()[w, row[valid]]
        cube = body_ids[w, 0]
        dist = c.dist.numpy()[:n][valid]
        for j in range(3):
            other = body_ids[w, j + 1]
            take = (
                ((body[:, 0] == cube) & (body[:, 1] == other))
                | ((body[:, 1] == cube) & (body[:, 0] == other))
            ) & (shape >= 0).all(1)
            np.add.at(impulse[:, j], w[take], normal[take] * sim.timestep)
            np.add.at(counts[:, j], w[take], 1)
            np.minimum.at(distance[:, j], w[take], dist[take])
    return impulse, counts, distance


def _initialize(env: PickCube, start: Array) -> None:
    # Use explicit per-world inputs. In a reduced batch the original random
    # stream indices are different, so resetting to a scalar seed is insufficient.
    env.reset(seed=20000)
    assert env.agent is not None
    env.agent.reset(start[:, :9].copy())
    env.cube.pose = Pose(
        start[:, 29:32].copy(),
        q=start[:, 32:36].copy(),
        device=env.scene.physics_sim.physics_device,
    )
    env.goal_pos[:] = start[:, 26:29]
    obs = env.get_obs()
    if not isinstance(obs, np.ndarray):
        raise ValueError("expected flat PickCube state")
    np.testing.assert_allclose(obs, start, atol=1e-5, rtol=0)


def _direct_tick(sim: Any, refresh: bool) -> None:
    """Step Newton on the bound model, bypassing the MS4 stepping loop."""
    if refresh:
        sim._collision_pipeline.collide(sim.state, sim._contacts)
    sim.state.clear_forces()
    monitor = sim._capacity_monitor
    sim._solver.step(
        sim.state,
        sim._next_state,
        sim.control,
        sim._contacts,
        sim.timestep,
        observables=monitor.observables if monitor is not None else None,
    )
    sim.state, sim._next_state = sim._next_state, sim.state
    if monitor is not None:
        monitor.sample()


def _record(
    env: PickCube, commands: Commands, absolute: bool, direct: bool, steps: int
) -> dict[str, Array]:
    sim: Any = env.scene.physics_sim
    assert env.agent is not None
    agent: Any = env.agent
    robot = agent.robot
    links = [robot.find_link_by_name(name) for name in FINGERS]
    ids = np.stack(
        [
            cast(Any, env.cube.physics_actor).body_indices.numpy(),
            cast(Any, env.table.physics_actor).body_indices.numpy(),
            *[f.body_indices.numpy() for f in links],
        ],
        axis=1,
    )
    ticks = sim.cfg.sim_freq // sim.cfg.control_freq
    samples: dict[str, list[Array]] = {}

    def store(name: str, value: Array) -> None:
        samples.setdefault(name, []).append(value.copy())

    for i in range(steps):
        if absolute:
            robot.set_joint_drive_targets(commands.target[i])
        action = None if absolute else commands.action[i]
        if direct:
            if action is not None:
                agent.set_action(action)
        else:
            env.step(action)
        targets = robot.get_drive_targets().numpy()
        if absolute:
            np.testing.assert_array_equal(commands.target[i], targets)
        store("drive", targets)
        for j in range(ticks) if direct else [ticks - 1]:
            if direct:
                _direct_tick(sim, j == 0 or sim.cfg.collide_every_substep)
            store("tick", np.asarray(i * ticks + j + 1))
            store("cube", env.cube.pose.numpy())
            store("tcp", agent.tcp_pose.numpy())
            store("velocity", sim.state.body_qd.numpy()[ids[:, 0]])
            store("qpos", robot.get_qpos().numpy())
            store("qvel", robot.get_qvel().numpy())
            store("fingers", np.stack([f.pose.numpy() for f in links], axis=1))
            store(
                "forces",
                np.stack(
                    [
                        env.scene.get_pairwise_contact_forces(env.cube, b)
                        for b in (env.table, *links)
                    ],
                    axis=1,
                ),
            )
            impulse, count, dist = _contact_rows(sim, ids)
            store("normal_impulse", impulse)
            store("rows", count)
            store("solver_dist", dist)
        if direct:
            sim.check_capacity()
    arrays = {key: np.stack(values) for key, values in samples.items()}
    for key, value in arrays.items():
        if key != "solver_dist" and not np.isfinite(value).all():
            raise ValueError(f"nonfinite {key} in replay")
    cube, tcp = arrays["cube"], arrays["tcp"]
    arrays["relative"] = np.einsum(
        "...ji,...j->...i", rotation(tcp[..., 3:]), cube[..., :3] - tcp[..., :3]
    )
    arrays["gap"] = support_gap(cube, HALF)
    arrays["finger_gap"], arrays["finger_table_gap"] = finger_gaps(
        cube, arrays["fingers"]
    )
    return arrays


def replay(args: argparse.Namespace) -> None:
    commands = Commands.load(args.trace, args.sha256)
    worlds = list(range(len(commands.initial))) if args.worlds is None else args.worlds
    commands = commands.select(worlds)
    steps = len(commands.action) if args.steps is None else args.steps
    if not 1 <= steps <= len(commands.action):
        raise ValueError("invalid replay length")
    if args.out.exists():
        raise FileExistsError(args.out)
    cfg = NewtonSimConfig(
        sim_freq=args.sim_freq,
        control_freq=60,
        integrator=args.integrator,
        viewer_backend="viser",
        collide_every_substep=args.refresh,
        use_cuda_graph=args.execution == "graph",
        check_capacity=True,
    )
    env = make(
        "PickCube-v1",
        num_envs=len(worlds),
        control_mode="pd_joint_delta_pos",
        max_episode_steps=len(commands.action),
        physics_backend=f"newton.mj_warp:{args.device}",
        sim_config=cfg,
    )
    assert isinstance(env, PickCube)
    try:
        _initialize(env, commands.initial)
        runtime = env.get_runtime_config()
        compiled = runtime["simulation"]["compiled"]
        if (
            compiled["integrator"] != args.integrator
            or compiled["friction_cone"] != "elliptic"
        ):
            raise RuntimeError("unexpected integrator or contact cone")
        if args.execution == "graph" and not compiled["cuda_graph"]:
            raise RuntimeError("graph replay requires active CUDA graph capture")
        sim: Any = env.scene.physics_sim
        model = sim.model
        properties = {
            key: array_digest(getattr(model, key).numpy())
            for key in (
                "body_mass",
                "body_inertia",
                "body_com",
                "shape_type",
                "shape_scale",
                "shape_gap",
                "shape_margin",
                "shape_material_ke",
                "shape_material_kd",
                "shape_material_mu",
                "shape_material_mu_rolling",
                "shape_material_mu_torsional",
                "shape_material_restitution",
                "shape_transform",
                "shape_body",
                "joint_limit_lower",
                "joint_limit_upper",
                "joint_target_ke",
                "joint_target_kd",
                "joint_effort_limit",
            )
        }
        initial = {
            key: array_digest(getattr(sim.state, key).numpy())
            for key in ("joint_q", "joint_qd", "body_q", "body_qd")
        }
        arrays = _record(
            env, commands, args.mode == "target", args.execution == "direct", steps
        )
        central = (np.abs(arrays["cube"][..., :2]) < 0.2).all(-1)
        minimum = np.where(central, arrays["gap"], np.inf).min(axis=0)
        record = {
            "runtime": runtime,
            "worlds": worlds,
            "mode": args.mode,
            "execution": args.execution,
            "steps": steps,
            "trace_sha256": args.sha256,
            "model_array_sha256": properties,
            "initial_state_sha256": initial,
            "urdf_sha256": hashlib.sha256(URDF.read_bytes()).hexdigest(),
            "start_sha256": array_digest(commands.initial),
            "action_sha256": array_digest(commands.action[:steps]),
            "target_sha256": array_digest(commands.target[:steps]),
            "applied_target_sha256": array_digest(arrays["drive"]),
            "minimum_central_gap_mm": [
                float(x * 1000) if np.isfinite(x) else None for x in minimum
            ],
        }
        args.out.mkdir(parents=True, exist_ok=False)
        np.savez_compressed(args.out / "samples.npz", allow_pickle=False, **arrays)
        (args.out / "result.json").write_text(
            json.dumps(record, indent=2, allow_nan=False), encoding="utf-8"
        )
    finally:
        env.close()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace", type=Path)
    p.add_argument("--sha256", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--execution", choices=("graph", "eager", "direct"), default="eager")
    p.add_argument("--mode", choices=("target", "delta"), default="target")
    p.add_argument(
        "--integrator", choices=("implicitfast", "discrete"), default="discrete"
    )
    p.add_argument("--refresh", action="store_true")
    p.add_argument("--sim-freq", type=int, default=240)
    p.add_argument("--steps", type=int)
    p.add_argument("--worlds", type=int, nargs="+")
    replay(p.parse_args())


if __name__ == "__main__":
    main()
