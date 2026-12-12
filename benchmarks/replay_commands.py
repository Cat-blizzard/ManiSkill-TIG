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
from mani_skill.sim.newton.steel import SteelSimConfig


def _steel_contact_rows(
    sim: Any, body_ids: Array, direct: bool
) -> tuple[Array, Array, Array]:
    """Project the last contact force onto the Steel normal on shape 0.

    Steel has no MuJoCo EFC addresses. Count contacts with positive normal
    load. Direct execution retains the pre-step transforms needed to compute
    the separation of the two collision witnesses (including thickness).
    """
    c = sim._contacts
    n = int(c.rigid_contact_count.numpy()[0])
    if not 0 <= n <= c.rigid_contact_max:
        raise RuntimeError("Steel contact count outside the collision buffer")
    size = len(body_ids)
    impulse = np.zeros((size, 3), np.float64)
    counts = np.zeros((size, 3), np.int32)
    distance = np.full((size, 3), np.inf if direct else np.nan)
    if not n:
        return impulse, counts, distance
    first = c.rigid_contact_shape0.numpy()[:n]
    second = c.rigid_contact_shape1.numpy()[:n]
    shape_body = sim.model.shape_body.numpy()
    if np.any(first < 0) or np.any(second < 0):
        raise RuntimeError("negative shape in live Steel contact")
    a, b = shape_body[first], shape_body[second]
    worlds = sim.model.shape_world.numpy()
    w = worlds[first]
    normal = -c.rigid_contact_normal.numpy()[:n]
    force = sim._steel.force.numpy()[:n, :3]
    load = (normal * force).sum(-1)
    if not np.isfinite(load).all():
        raise RuntimeError("non-finite Steel contact load")
    # All tracked bodies have a per-world index. Discard shared scenery.
    candidate = (
        (w >= 0) & (w < size) & (w == worlds[second]) & (a >= 0) & (b >= 0) & (load > 0)
    )
    if not candidate.any():
        return impulse, counts, distance
    a, b, w, load, normal = (x[candidate] for x in (a, b, w, load, normal))
    dist = np.full(len(w), np.nan)
    if direct:
        q = sim._next_state.body_q.numpy()

        def point(body: Array, local: Any) -> Array:
            p = local.numpy()[:n][candidate]
            return q[body, :3] + np.einsum("nij,nj->ni", rotation(q[body, 3:]), p)

        pa = point(a, c.rigid_contact_point0)
        pb = point(b, c.rigid_contact_point1)
        thickness = (
            c.rigid_contact_margin0.numpy()[:n][candidate]
            + c.rigid_contact_margin1.numpy()[:n][candidate]
        )
        dist = ((pa - pb) * normal).sum(-1) - thickness
    cube = body_ids[w, 0]
    for j in range(3):
        other = body_ids[w, j + 1]
        take = ((a == cube) & (b == other)) | ((b == cube) & (a == other))
        np.add.at(impulse[:, j], w[take], load[take] * sim.timestep)
        np.add.at(counts[:, j], w[take], 1)
        if direct:
            np.minimum.at(distance[:, j], w[take], dist[take])
    return impulse, counts, distance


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
    if isinstance(sim.cfg, SteelSimConfig):
        sim._steel.prepare(sim.state)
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
            if isinstance(sim.cfg, SteelSimConfig):
                impulse, count, dist = _steel_contact_rows(sim, ids, direct)
            else:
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
    solver = getattr(args, "solver", "mj_warp")
    ordered = getattr(args, "deterministic_solve", False)
    disable_limits = getattr(args, "disable_steel_velocity_limits", False)
    damping = getattr(args, "steel_angular_damping", None)
    rows = getattr(args, "steel_rows", None)
    if solver == "steel":
        if args.integrator is not None:
            raise ValueError("Steel does not take a MuJoCo integrator")
        expected = "symplectic_euler"
        cfg = SteelSimConfig(
            sim_freq=args.sim_freq,
            control_freq=60,
            collide_every_substep=args.refresh,
            use_cuda_graph=args.execution == "graph",
            articulation_constraint_max=SteelSimConfig.articulation_constraint_max
            if rows is None
            else rows,
            deterministic_solve=ordered,
            enable_joint_velocity_limits=not disable_limits,
            free_body_angular_damping=SteelSimConfig.free_body_angular_damping
            if damping is None
            else damping,
        )
    else:
        if (
            solver != "mj_warp"
            or ordered
            or disable_limits
            or damping is not None
            or rows is not None
        ):
            raise ValueError(
                "expected mj_warp or steel. Steel solver options require --solver steel"
            )
        expected = args.integrator or "discrete"
        cfg = NewtonSimConfig(
            sim_freq=args.sim_freq,
            control_freq=60,
            integrator=expected,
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
        physics_backend=f"newton.{solver}:{args.device}",
        sim_config=cfg,
    )
    assert isinstance(env, PickCube)
    try:
        _initialize(env, commands.initial)
        runtime = env.get_runtime_config()
        compiled = runtime["simulation"]["compiled"]
        if (
            compiled["integrator"] != expected
            or (solver == "mj_warp" and compiled["friction_cone"] != "elliptic")
            or compiled["solver_implementation"]
            != ("SolverSteel" if solver == "steel" else "SolverMuJoCo")
        ):
            raise RuntimeError("unexpected integrator or contact cone")
        if rows is not None and compiled["articulation_constraint_max"] != rows:
            raise RuntimeError("unexpected Steel articulation constraint capacity")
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
            "runtime": env.get_runtime_config(),
            "contact_measurement": (
                "Positive normal load, witness separation before direct step only"
                if solver == "steel"
                else "Active elliptic normal row, solver distance"
            ),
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
    p.add_argument("--solver", choices=("mj_warp", "steel"), default="mj_warp")
    p.add_argument("--deterministic-solve", action="store_true")
    p.add_argument("--disable-steel-velocity-limits", action="store_true")
    p.add_argument(
        "--steel-rows", type=int, help="Articulated constraint rows per world"
    )
    p.add_argument("--steel-angular-damping", type=float)
    p.add_argument(
        "--integrator",
        choices=("implicitfast", "discrete"),
        help="MuJoCo only. Defaults to discrete.",
    )
    p.add_argument("--refresh", action="store_true")
    p.add_argument("--sim-freq", type=int, default=240)
    p.add_argument("--steps", type=int)
    p.add_argument("--worlds", type=int, nargs="+")
    replay(p.parse_args())


if __name__ == "__main__":
    main()
