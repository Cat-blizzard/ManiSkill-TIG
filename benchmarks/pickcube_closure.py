"""Reproduce the PickCube closure force residual on the pinned CPU backend.

    python -m benchmarks.pickcube_closure --out closure.json

Use a standalone process. A temporary Warp launch hook changes one argument
of the convergence test at tick 45 only. No edits to the installed solver,
task settings or policy weights are needed. See docs/ms4-validation.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from importlib.metadata import version
from pathlib import Path
from typing import Any
from unittest.mock import patch

import mujoco_warp as mjw  # pyright: ignore[reportMissingTypeStubs]
import numpy as np
import warp as wp
from numpy.typing import NDArray

from benchmarks.common.solver_probe import array_digest
from mani_skill.envs import make
from mani_skill.sim.core.pose import Pose
from mani_skill.sim.newton.sim import NewtonSimConfig

VERSIONS = {"newton": "1.8.0", "mujoco-warp": "3.17.0", "warp-lang": "1.19.0"}
FIXTURE = "7997c7a068c837f803a5280fc7d681c97a4621f13ac496e2b1d7c44ea1de21fb"
FILE = Path(__file__).with_name("scenes") / "pickcube_closure.json"
TICK = 45
Array = NDArray[Any]


def _inputs() -> list[Array]:
    data = json.loads(FILE.read_text(encoding="utf-8"))
    arrays = [
        np.asarray(data[k], dtype=np.float32)
        for k in ("qpos", "cube_pose", "goal", "actions")
    ]
    if array_digest(arrays) != FIXTURE:
        raise ValueError("unexpected closure input")
    return arrays


def _trace(m: Any, d: Any, table: int) -> tuple[float, float]:
    """Use Warp's sparse storage for M even when the solver factors a dense Hessian."""
    adr = m.M_rowadr.numpy()[: m.nv] + m.M_rownnz.numpy()[: m.nv] - 1
    diag = d.M.numpy()[0, adr].astype(np.float64)
    rest = np.delete(diag, np.arange(table, table + 6)).sum()
    if not np.isfinite(diag).all() or not (0 < rest < diag.sum()):
        raise ValueError("invalid inertia trace")
    return float(diag.sum()), float(rest)


def _solve(
    m: Any, d: Any, table: int, advance: Callable[[], None], exclude: bool
) -> list[dict[str, float]]:
    """Observe every stop decision. Keep the line search and initial gradient test intact."""
    decisions: list[dict[str, float]] = []
    warp: Any = wp
    launch = warp.launch

    def intercept(*args: Any, **kwargs: Any) -> Any:
        out = kwargs.get("outputs", ())
        if len(out) != 4 or out[0] is not d.solver_niter:
            return launch(*args, **kwargs)
        ins = kwargs["inputs"]
        if (
            len(ins) != 8
            or ins[0] is not m.opt.tolerance
            or ins[7] is not out[3]
            or out[1] is not d.overflow
        ):
            raise RuntimeError("unexpected stopping kernel ABI")
        if not bool(ins[7].numpy()[0]):
            total, other = _trace(m, d, table)
            scale = float(ins[2].numpy()[0])
            np.testing.assert_allclose(scale, 1 / total, rtol=2e-6, atol=0)
            if exclude:
                # Replace only this input list. Other kernels keep the original scale.
                ins = list(ins)
                ins[2] = wp.array([1 / other], dtype=wp.float32, device="cpu")
                kwargs["inputs"] = ins
            used = np.float32(ins[2].numpy()[0])
            decisions.append(
                dict(
                    full_trace=total,
                    table_trace=total - other,
                    other_trace=other,
                    backend_scale=scale,
                    applied_scale=float(used),
                    tolerance=float(ins[0].numpy()[0]),
                    gradient=float(used * np.sqrt(ins[3].numpy()[0])),
                    model_improvement=float(used * np.float32(0.5) * ins[4].numpy()[0]),
                    improvement=float(used * ins[5].numpy()[0]),
                    alpha=float(ins[6].numpy()[0]),
                )
            )
        return launch(*args, **kwargs)

    with patch.object(warp, "launch", intercept):
        advance()
    if not decisions or len(decisions) != int(d.solver_niter.numpy()[0]):
        raise RuntimeError("incomplete solver history")
    return decisions


def _fingerprint(d: Any) -> str:
    fields = ("qpos", "qvel", "qacc_warmstart", "ctrl", "qfrc_applied", "xfrc_applied")
    contacts = (
        "worldid",
        "geom",
        "dist",
        "pos",
        "frame",
        "includemargin",
        "dim",
        "friction",
        "solref",
        "solimp",
    )
    size = int(d.nacon.numpy()[0])
    return array_digest(
        [getattr(d, k).numpy() for k in fields]
        + [getattr(d.contact, k).numpy()[:size] for k in contacts]
    )


def _probe(solver: Any, case: str, advance: Callable[[], None]) -> dict[str, Any]:
    host, m, d = solver.mj_model, solver.mjw_model, solver.mjw_data
    free = np.flatnonzero(host.jnt_type == 0)
    masses = host.body_mass[host.jnt_bodyid[free]]
    if (
        d.nworld != 1
        or m.nv != 21
        or m.is_sparse
        or not d.qvel.device.is_cpu
        or len(free) != 2
        or (m.opt.iterations, m.opt.ls_iterations) != (30, 10)
    ):
        raise RuntimeError("unexpected solver configuration")
    table, cube = free[np.argsort(-masses)]
    mass = float(host.body_mass[host.jnt_bodyid[cube]])
    table_mass = float(host.body_mass[host.jnt_bodyid[table]])
    if not np.isclose(mass, 0.064) or not np.isclose(table_mass, 2688.449, atol=0.01):
        raise RuntimeError("unexpected body masses")
    start = int(host.jnt_dofadr[cube])
    xyz = slice(start, start + 3)
    sig = _fingerprint(d)
    caps = (120, 40) if case == "caps" else (30, 10)
    with (
        patch.object(m.opt, "iterations", caps[0]),
        patch.object(m.opt, "ls_iterations", caps[1]),
    ):
        history = _solve(
            m, d, int(host.jnt_dofadr[table]), advance, case == "exclude_table"
        )
    acc, constraint, smooth, velocity = (
        np.asarray(getattr(d, k).numpy()[0, xyz], dtype=np.float64)
        for k in ("qacc", "qfrc_constraint", "qfrc_smooth", "qvel")
    )
    return dict(
        input_sha256=sig,
        table_kg=table_mass,
        cube_kg=mass,
        iteration_limits=list(caps),
        overflow=int(d.overflow.numpy()[0]),
        decisions=history,
        acceleration_m_s2=acc.tolist(),
        velocity_m_s=velocity.tolist(),
        constraint_n=constraint.tolist(),
        smooth_n=smooth.tolist(),
        residual_n=float(np.linalg.norm(mass * acc - constraint - smooth)),
    )


def measure() -> dict[str, Any]:
    installed = {k: version(k) for k in VERSIONS}
    if installed != VERSIONS:
        raise RuntimeError(f"unsupported solver ABI {installed!r}")
    qpos, cube, goal, actions = _inputs()
    env: Any = make(
        "PickCube-v1",
        num_envs=1,
        physics_backend="newton.mj_warp:cpu",
        control_mode="pd_joint_delta_pos",
        max_episode_steps=50,
        sim_config=NewtonSimConfig(
            sim_freq=100,
            control_freq=20,
            integrator="discrete",
            collide_every_substep=False,
            check_capacity=True,
            use_cuda_graph=False,
        ),
    )
    cases: dict[str, Any] = {}
    try:
        env.reset(seed=32017)
        env.agent.reset(qpos[None])
        env.agent.robot.set_qvel(np.zeros_like(qpos[None]))
        env.cube.pose = Pose(cube[None, :3], q=cube[None, 3:], device="cpu")
        warp: Any = wp
        env.cube.linear_velocity = warp.zeros(1, dtype=wp.vec3f, device="cpu")
        env.cube.angular_velocity = warp.zeros(1, dtype=wp.vec3f, device="cpu")
        env.goal_pos[:] = goal
        solver = env.scene.physics_sim._solver
        advance = solver._mujoco_warp_step
        tick = 0
        case = "native"
        warnings = int(mjw.OverflowType.ITERATIONS | mjw.OverflowType.LS_ITERATIONS)

        def step() -> None:
            nonlocal tick
            tick += 1
            if tick == TICK:
                cases[case] = _probe(solver, case, advance)
            else:
                advance()
            if int(solver.mjw_data.overflow.numpy()[0]) & ~warnings:
                raise RuntimeError(f"capacity loss at tick {tick}")

        with patch.object(solver, "_mujoco_warp_step", step):
            for a in actions[:-1]:
                env.step(a[None])
            if int(tick) != 40:
                raise RuntimeError("unexpected substep count")
            before = env.capture_episode()
            for case in ("native", "caps", "exclude_table", "sham"):
                tick = 40
                env.restore_episode(before)
                env.step(actions[-1, None])
                if int(tick) != TICK or case not in cases:
                    raise RuntimeError("missed solver intervention")
        if len({v["input_sha256"] for v in cases.values()}) != 1:
            raise RuntimeError("solver inputs differ")
        if cases["native"] != cases["sham"]:
            raise RuntimeError("native repeat differs")
        return dict(versions=installed, fixture=FIXTURE, tick=TICK, cases=cases)
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(
        json.dumps(measure(), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
