"""Measure the pre-release StackCube carry on the unmodified CPU solver.

    python -m benchmarks.stackcube_carry --seeds 1 3 10 --out carry.json

Times count completed physics ticks, starting at one. Report distinct events
for lift, lateral velocity change, grasp direction, bilateral load and height.
The diagnostic leaves the archived score and solver settings untouched.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from benchmarks.common.solver_probe import array_digest
from benchmarks.common.stackcube import finger_contacts, set_initial_state
from benchmarks.ms3.task_success import is_grasping
from benchmarks.scenes import grasp, tasks
from benchmarks.scenes.env import ParityEnv
from benchmarks.scenes.physical_replay import recording_inputs, replay_config

Array = NDArray[Any]
Trace = dict[str, Array]
INTEGRATORS = ("implicitfast", "discrete")


def _before_open(actions: Array) -> int:
    """Count completed controls up to, but excluding, the first release."""
    target = actions[:, 7]
    closed = np.flatnonzero(target < 0)
    if not closed.size:
        raise ValueError("missing closing command")
    first = int(closed[0])
    opening = np.flatnonzero(target[first:] > 0)
    if not opening.size:
        raise ValueError("missing release command")
    stop = first + int(opening[0])
    if not np.all(target[first:stop] == -1):
        raise ValueError("expected an uninterrupted closing command of -1")
    return stop


def _events(row: Trace, dt: float, mass: float) -> dict[str, Any]:
    """Analyze one world, with inputs already trimmed before its release."""
    z = row["z"]
    v = row["velocity"].astype(np.float64)
    f = row["force_on_finger_world_N"].astype(np.float64)
    support = row["support"]
    grasped = is_grasping(f, row["direction"])
    force = np.linalg.norm(f, axis=-1)
    bilateral = (force >= 0.5).all(axis=1)
    lifts = np.flatnonzero(grasped & (z >= 0.04))
    holds = np.flatnonzero(grasped)
    loads = np.flatnonzero(bilateral)
    last = int(holds[-1]) if holds.size else None
    result: dict[str, Any] = {
        "before_open_tick": len(z),
        "height_m": float(z[-1]),
        "low": bool(z[-1] <= 0.030),
        "grasp_at_boundary": bool(grasped[-1]),
        "first_lift_tick": int(lifts[0]) + 1 if lifts.size else None,
        "last_grasp_tick": last + 1 if last is not None else None,
        "last_bilateral_tick": int(loads[-1]) + 1 if loads.size else None,
        "first_jump": None,
        "vertical_balance": None,
    }
    if last is not None and last + 1 < len(z):
        result["after_last_grasp"] = {
            "bilateral": bool(bilateral[last + 1]),
            "force_N": force[last + 1].tolist(),
            "z_velocity_at_last_grasp_m_s": float(v[last, 2]),
            "finger_q_m": row["q"][last + 1].tolist(),
            "continuous_bilateral_ticks": int(np.cumprod(bilateral[last + 1 :]).sum()),
        }
    if not lifts.size:
        return result

    # dv[i] belongs to the tick ending at row i+1. A lateral event can
    # occur after the final grasp and must not be truncated at that event.
    assert last is not None
    dv = np.diff(v, axis=0)
    end = np.arange(1, len(z))
    free = np.linalg.norm(support, axis=1) < 1e-5
    lateral = np.linalg.norm(dv[:, :2], axis=1)
    eligible = (end > lifts[0]) & free[:-1] & free[1:]
    jumps = np.flatnonzero(eligible & (lateral > 1.0))
    if jumps.size:
        k = int(jumps[0]) + 1
        result["first_jump"] = {
            "tick": k + 1,
            "grasp_before": bool(grasped[k - 1]),
            "delta_xy_m_s": float(lateral[k - 1]),
            "force_N": force[k].tolist(),
            "witnesses": row["witness_count"][k].tolist(),
            "active": row["active_count"][k].tolist(),
            "penetration_m": row["penetration_m"][k].tolist(),
            "flags": int(row["flags"][k]),
        }

    # Only the vertical balance is bounded by the last grasp. Reaction
    # forces on the fingers have the opposite sign to forces on cube A.
    mask = (end >= lifts[0]) & (end <= last) & free[1:]
    if mask.any():
        load = support[1:, 2].astype(np.float64) - f[1:, :, 2].sum(axis=1)
        residual = mass * (dv[:, 2] / dt + 9.81) - load
        large = mask & (np.abs(residual) > 0.1)
        peak = int(np.where(mask, np.abs(residual), -1).argmax())
        result["vertical_balance"] = {
            "ticks": int(mask.sum()),
            "above_0p1_N": int(large.sum()),
            "above_0p1_N_without_flags": int((large & (row["flags"][1:] == 0)).sum()),
            "peak_tick": peak + 2,
            "peak_signed_N": float(residual[peak]),
        }
    return result


def _trace(env: ParityEnv, actions: Array) -> tuple[Trace, float]:
    """Observe each solve without introducing additional collision refreshes."""
    sim: Any = env.scene.physics_sim
    robot: Any = cast(Any, env.agent).robot
    fingers = [robot.find_link_by_name(name) for name in tasks.FINGER_LINKS]
    cube = env.parity_actors["cubeA"]
    other = env.parity_actors["cubeB"]
    table = env.parity_actors["table-workspace"]
    pair = env.scene.get_pairwise_contact_forces
    solver = sim._solver
    model = solver.mj_model
    body = model.jnt_bodyid[model.joint("cubeA_free_joint").id]
    mass = float(model.body_mass[body])
    if not np.allclose(model.body_ipos[body], 0) or not np.allclose(
        model.opt.gravity, [0, 0, -9.81]
    ):
        raise ValueError(
            "expected cube velocity at its centre of mass and Earth gravity"
        )
    y = np.tile([0.0, 1.0, 0.0], (env.num_envs, 1))
    history: list[Trace] = []
    original = sim.physics_step

    def tick() -> None:
        original()
        _, measurements = finger_contacts(sim, solver, cube, fingers)
        directions = [
            tasks._rotate(link.pose.numpy()[:, 3:].astype(float), axis)  # pyright: ignore[reportPrivateUsage]
            for link, axis in zip(fingers, (y, -y), strict=True)
        ]
        history.append(
            {
                **measurements,
                "direction": np.stack(directions, axis=1),
                "q": robot.get_qpos().numpy()[:, grasp.FINGER_QPOS].copy(),
                "z": cube.pose.numpy()[:, 2].astype(float),
                "velocity": cast(Array, cube.linear_velocity.numpy()).copy(),
                "support": pair(cube, table) + pair(cube, other),
                "flags": solver.mjw_data.overflow.numpy().reshape(env.num_envs).copy(),
            }
        )

    sim.physics_step = tick
    try:
        for command in actions:
            env.step(command)
        sim.check_capacity()
    finally:
        sim.physics_step = original
    if not history or len(history) != sim.physics_steps:
        raise RuntimeError("substep trace and committed physics clock disagree")
    return {k: np.stack([r[k] for r in history]) for k in history[0]}, mass


def measure(
    integrator: str, seeds: Sequence[int] | None = None, *, refresh: bool = False
) -> dict[str, Any]:
    """Replay the original batch or an explicitly selected roster on CPU."""
    if integrator not in INTEGRATORS:
        raise ValueError(f"unknown carry integrator {integrator!r}")
    rec, data, sha = recording_inputs("StackCube-v1", seeds=seeds)
    cfg = replay_config(rec, graph=False, integrator=integrator, refresh=refresh)
    stride = rec.sim_freq // rec.control_freq
    stops = [_before_open(a) for a in data.actions]
    # Keep playing the complete original plans for worlds which finish
    # earlier. Score each only over its own closed prefix.
    actions = np.stack(
        [
            np.stack([a[min(k, len(a) - 1)] for a in data.actions])
            for k in range(max(stops))
        ]
    ).astype(np.float32)
    env = ParityEnv(
        tasks.replay_scene(rec),
        num_envs=len(stops),
        device="cpu",
        control_mode="pd_joint_pos",
        sim_config=cfg,
    )
    try:
        env.on_episode_start = lambda e: set_initial_state(e, data)
        env.reset()
        values, mass = _trace(env, actions)
        if not all(np.isfinite(v).all() for v in values.values()):
            raise RuntimeError("nonfinite carry trace")
        if len(values["z"]) != len(actions) * stride:
            raise RuntimeError("wrong number of substeps")
        dt = env.scene.physics_sim.timestep
        samples: list[dict[str, Any]] = []
        for i, stop in enumerate(stops):
            row = {k: v[: stop * stride, i] for k, v in values.items()}
            samples.append({"seed": int(data.seeds[i]), **_events(row, dt, mass)})
        return {
            "fixture_sha256": sha,
            "commands_sha256": array_digest([actions]),
            "runtime": env.get_runtime_config(),
            "dt_s": dt,
            "mass_kg": mass,
            "samples": samples,
        }
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--integrator", choices=INTEGRATORS, default="implicitfast")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument(
        "--refresh", action="store_true", help="regenerate contacts each tick"
    )
    args = parser.parse_args()
    path: Path = args.out
    if path.exists():
        parser.error(f"output exists: {path}")
    report = measure(args.integrator, args.seeds, refresh=args.refresh)
    text = json.dumps(report, indent=2, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as file:
        file.write(text + "\n")
    samples = report["samples"]
    print(
        f"{len(samples)} worlds, {sum(r['low'] for r in samples)} low, "
        f"{sum(r['first_jump'] is not None for r in samples)} lateral events"
    )


if __name__ == "__main__":
    main()
