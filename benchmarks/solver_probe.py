"""Compare Newton solvers on identical rigid scenes and open-loop commands.

No ManiSkill imports. Run with python -m benchmarks.solver_probe. The solver
and its response parameters are the only deliberate changes within a case.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from importlib import metadata
from pathlib import Path
from typing import Any

import mujoco_warp as mjw  # pyright: ignore[reportMissingTypeStubs]
import newton
import numpy as np
import warp as wp
from numpy.typing import NDArray

from benchmarks.loaded_box import GRAVITY, HALF, box_gap, build_table_model

Array = NDArray[Any]
SOLVERS = ("implicitfast", "discrete", "steel")


def _gripper(device: str, mass: float, matched_mu: float | None) -> Any:
    """Two 15 g prismatic jaws on a fixed base, with a free cube in between."""
    w = newton.ModelBuilder()

    def pose(x: float) -> wp.transform:
        return wp.transform(wp.vec3(x, 0.0, 0.15), wp.quat_identity())

    for sign in (-1.0, 1.0):
        link = w.add_link(xform=pose(sign * 0.032))
        j = w.add_joint_prismatic(
            -1,
            link,
            parent_xform=pose(sign * 0.032),
            axis=wp.vec3(-sign, 0.0, 0.0),
            actuator_mode=newton.JointTargetMode.POSITION,
            target_ke=1000.0,
            target_kd=100.0,
            effort_limit=100.0,
            limit_lower=-0.01,
            limit_upper=0.022,
        )
        w.add_shape_box(
            link,
            hx=0.008,
            hy=0.02,
            hz=0.018,
            cfg=newton.ModelBuilder.ShapeConfig(
                density=0.015 / (0.016 * 0.04 * 0.036),
                mu=2.0 if matched_mu is None else matched_mu,
                gap=0.1,
            ),
        )
        w.add_articulation([j])
    cube = w.add_body(xform=pose(0.0))
    w.add_shape_box(
        cube,
        hx=HALF,
        hy=HALF,
        hz=HALF,
        cfg=newton.ModelBuilder.ShapeConfig(
            density=mass / (2 * HALF) ** 3,
            mu=0.3 if matched_mu is None else matched_mu,
            gap=0.1,
        ),
    )
    builder = newton.ModelBuilder()
    builder.add_world(w)
    return builder.finalize(device=device)


def _digest(arrays: list[Array]) -> str:
    h = hashlib.sha256()
    for a in arrays:
        h.update(str((a.shape, a.dtype.str)).encode())
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def _contact_hashes(fields: list[Array]) -> tuple[str, str]:
    """Check the raw solver input and diagnose permutations of whole contact rows.

    Keep duplicate rows. Sorting each column separately would detach witnesses
    and normals from their shape pair.
    """
    n = len(fields[0])
    if any(len(a) != n for a in fields):
        raise ValueError("inconsistent contact array lengths")
    order = sorted(range(n), key=lambda i: tuple(a[i].tobytes() for a in fields))
    return _digest(fields), _digest([a[order] for a in fields])


def _create(
    name: str,
    model: Any,
    capacity: int,
    iterations: int,
    beta: float,
    *,
    solver_tolerance: float | None = None,
    line_search_iterations: int | None = None,
) -> Any:
    if name == "steel":
        if solver_tolerance is not None or line_search_iterations is not None:
            raise ValueError("Steel does not take MuJoCo solver options")
        return newton.solvers.SolverSteel(
            model,
            iterations=iterations,
            enable_joint_limits=True,
            enable_joint_velocity_limits=True,
            drive_mode="rows",
            friction_anchor_beta=beta,
            articulation_constraint_max=128,
            free_body_constraint_max=128,
            row_watermark=True,
            contact_warmstart=False,
        )
    if name not in ("discrete", "implicitfast"):
        raise ValueError(name)
    return newton.solvers.SolverMuJoCo(
        model,
        solver="newton",
        integrator=name,
        iterations=iterations,
        ls_iterations=10 if line_search_iterations is None else line_search_iterations,
        tolerance=solver_tolerance,
        nconmax=capacity,
        cone="elliptic",
        impratio=50.0,
        use_mujoco_cpu=False,
        use_mujoco_contacts=False,
    )


def _inputs(
    case: str, device: str, hz: int, mass: float, load: float, matched_mu: float | None
) -> tuple[Any, int, Array]:
    if case == "pinch":
        model = _gripper(device, mass, matched_mu)
        n = hz
        t = (np.arange(n) + 1) / hz
        # Compensate gravity until the fingers close, then transfer the weight
        # and ramp an extra downward pull between .5 and .75 seconds.
        z = mass * GRAVITY * np.clip((0.25 - t) * 8, 0, 1) - load * np.clip(
            (t - 0.5) * 4, 0, 1
        )
        target = 0.010 * np.clip(t * 8, 0, 1)
        return model, 2, np.column_stack((target, z)).astype(np.float32)
    if case not in ("impact", "face", "corner"):
        raise ValueError(case)
    model = build_table_model(
        (0.0,), device, 2500.0, 100.0, "face" if case == "impact" else case, False
    )
    if case == "impact":
        q = model.joint_q.numpy().copy()
        v = model.joint_qd.numpy().copy()
        q[-5] += 0.006
        v[-4] = -1.2
        model.joint_q.assign(q)
        model.joint_qd.assign(v)
        n = hz // 8
        return model, 1, np.zeros((n, 2), np.float32)
    n = 3 * hz // 4
    t = (np.arange(n) + 1) / hz
    z = -load * np.minimum(1, t * 8) * (t <= 0.5)
    return model, 1, np.column_stack((np.zeros(n), z)).astype(np.float32)


def _forces(m: Any, c: Any, o: Any, body: int) -> Array:
    n = int(c.rigid_contact_count.numpy()[0])
    if not 0 <= n <= c.rigid_contact_max:
        raise RuntimeError("Newton rigid contact overflow")
    shape = m.shape_body.numpy()
    p = c.rigid_contact_shape0.numpy()[:n]
    q = c.rigid_contact_shape1.numpy()[:n]
    f = o.contact_f.numpy()[:n, :3]
    out = np.zeros((body, 3), np.float64)
    for i in range(body):
        out[i] = f[(shape[p] == body) & (shape[q] == i)].sum(0) - f[
            (shape[q] == body) & (shape[p] == i)
        ].sum(0)
    return out


def trace(
    case: str,
    solver_name: str,
    device: str = "cpu",
    hz: int = 240,
    *,
    mass: float = 0.064,
    load: float = 50.0,
    iterations: int = 30,
    beta: float = 0.2,
    solver_tolerance: float | None = None,
    line_search_iterations: int | None = None,
    matched_mu: float | None = None,
    ordered_contacts: bool = False,
) -> tuple[dict[str, Any], dict[str, Array]]:
    if (
        hz <= 0
        or hz % 8 != 0
        or min(mass, iterations) <= 0
        or load < 0
        or not np.isfinite([mass, load, beta]).all()
        or not 0 <= beta <= 1
    ):
        raise ValueError("invalid probe conditions")
    if case != "pinch" and mass != 0.064:
        raise ValueError("only pinch supports variable payload mass")
    if line_search_iterations is not None and line_search_iterations < 0:
        raise ValueError("line_search_iterations must be non-negative")
    if solver_tolerance is not None and (
        not 0 <= solver_tolerance <= float(np.finfo(np.float32).max)
        or (solver_tolerance > 0 and np.float32(solver_tolerance) == 0)
    ):
        raise ValueError("solver_tolerance must be a finite non-negative float32")
    if matched_mu is not None and (
        case != "pinch" or not np.isfinite(matched_mu) or matched_mu < 0
    ):
        raise ValueError(
            "matched friction is only defined for pinch with finite nonnegative mu"
        )
    m, i, cmd = _inputs(case, device, hz, mass, load, matched_mu)
    cap = 128
    m.rigid_contact_max = cap
    pipeline = newton.CollisionPipeline(
        m,
        broad_phase="nxn",
        reduce_contacts=True,
        rigid_contact_max=cap,
        deterministic=ordered_contacts,
    )
    c: Any = pipeline.contacts()
    s = _create(
        solver_name,
        m,
        cap,
        iterations,
        beta,
        solver_tolerance=solver_tolerance,
        line_search_iterations=line_search_iterations,
    )
    kinds = [s.ObservableKind.CONTACT_F]
    if solver_name != "steel":
        kinds.append(s.ObservableKind.OVERFLOW)
        actual = s.mjw_model.opt.tolerance.numpy()
        if solver_tolerance is not None and not np.all(
            actual == np.float32(solver_tolerance)
        ):
            raise ValueError(
                f"Requested solver_tolerance={solver_tolerance:g} "
                f"but MuJoCo Warp compiled {actual.flat[0]:g}"
            )
    obs = s.observables(kinds, contacts=c)
    a, b = m.state(), m.state()
    newton.eval_fk(m, m.joint_q, m.joint_qd, a)
    control = m.control()
    initial = _digest(
        [getattr(a, k).numpy() for k in ("joint_q", "joint_qd", "body_q", "body_qd")]
    )
    model_hash = _digest(
        [
            getattr(m, k).numpy()
            for k in (
                "body_flags",
                "body_mass",
                "body_com",
                "body_inertia",
                "joint_limit_lower",
                "joint_limit_upper",
                "joint_target_ke",
                "joint_target_kd",
                "joint_effort_limit",
                "shape_scale",
                "shape_body",
                "shape_gap",
                "shape_margin",
                "shape_material_mu",
                "shape_material_ke",
                "shape_material_kd",
                "shape_transform",
            )
        ]
    )
    kg = float(m.body_mass.numpy()[i])
    expected_mass = mass if case == "pinch" else 0.064
    np.testing.assert_allclose(kg, expected_mass, rtol=1e-6)
    prev = float(a.body_qd.numpy()[i, 2])
    z0 = float(a.body_q.numpy()[i, 2])
    assert abs(prev - (-1.2 if case == "impact" else 0)) < 1e-6
    series: dict[str, list[Array]] = {}

    def add(name: str, value: Any) -> None:
        series.setdefault(name, []).append(np.array(value, copy=True))

    force = np.zeros((i + 1, 6), np.float32)
    first = first_multiset = None
    initial_contacts: dict[str, Array] = {}
    for k, (target, fz) in enumerate(cmd):
        a.clear_forces()
        force[i, 2] = fz
        a.body_f.assign(force)
        if case == "pinch":
            current = control.joint_target_q.numpy().copy()
            current[:2] = target
            control.joint_target_q.assign(current)
        pipeline.collide(a, c)
        n = int(c.rigid_contact_count.numpy()[0])
        if not 0 <= n <= cap:
            raise RuntimeError("collision capacity exceeded")
        add("candidate_count", n)
        if k == 0:
            initial_contacts = {
                "initial_" + field: getattr(c, field).numpy()[:n].copy()
                for field in (
                    "rigid_contact_shape0",
                    "rigid_contact_shape1",
                    "rigid_contact_point0",
                    "rigid_contact_point1",
                    "rigid_contact_normal",
                )
            }
            first, first_multiset = _contact_hashes(list(initial_contacts.values()))
        s.step(a, b, control, c, 1 / hz, observables=obs)
        a, b = b, a
        if solver_name != "steel":
            flags = int(obs.overflow.numpy()[0])
            if flags & ~int(
                mjw.OverflowType.ITERATIONS | mjw.OverflowType.LS_ITERATIONS
            ):
                raise RuntimeError(f"Newton overflow flags {flags} at step {k + 1}")
            add("solver_flags", flags)
            add("solver_niter", s.mjw_data.solver_niter.numpy()[0])
            # Cube is the final free body. Its generalized z coordinate
            # is followed by the three rotational degrees of freedom.
            add("constraint_z_n", s.mjw_data.qfrc_constraint.numpy()[0, -4])
            add("smooth_z_n", s.mjw_data.qfrc_smooth.numpy()[0, -4])
            add("mass_acc_z_n", kg * float(s.mjw_data.qacc.numpy()[0, -4]))
        q = a.body_q.numpy()
        v = a.body_qd.numpy()
        f = _forces(m, c, obs, i)
        add("force_on_cube", f)
        add("body_q", q)
        add("body_qd", v)
        add("joint_q", a.joint_q.numpy())
        add("joint_qd", a.joint_qd.numpy())
        add(
            "support_needed_n",
            kg * ((float(v[i, 2]) - prev) * hz + GRAVITY) - float(fz),
        )
        prev = float(v[i, 2])
    if solver_name == "steel":
        s.check_constraint_capacity()
        compiled = {
            k: getattr(s, k)
            for k in (
                "iterations",
                "enable_joint_limits",
                "enable_joint_velocity_limits",
                "drive_mode",
                "friction_anchor_beta",
                "articulation_constraint_max",
                "free_body_constraint_max",
                "contact_warmstart",
            )
        }
        compiled["watermarks"] = s.constraint_row_watermarks()
    else:
        compiled = dict(
            integrator_enum=int(s.mjw_model.opt.integrator),
            iterations=int(s.mjw_model.opt.iterations),
            ls_iterations=int(s.mjw_model.opt.ls_iterations),
            cone=int(s.mjw_model.opt.cone),
            tolerance=float(s.mjw_model.opt.tolerance.numpy().flat[0]),
            mujoco_model_tolerance=float(s.mj_model.opt.tolerance),
            ls_tolerance=float(s.mjw_model.opt.ls_tolerance.numpy().flat[0]),
            warmstart_enabled=not bool(
                s.mjw_model.opt.disableflags & mjw.DisableBit.WARMSTART
            ),
        )
    data = {k: np.stack(v) for k, v in series.items()}
    data["command"] = cmd
    data.update(initial_contacts)
    cube = data["body_q"][:, i]
    data["gap_mm"] = 1000 * box_gap(cube)
    data["down_mm"] = 1000 * (z0 - cube[:, 2])
    data["vertical_residual_n"] = (
        data["force_on_cube"][:, :, 2].sum(1) - data["support_needed_n"]
    )
    for name, values in data.items():
        if not np.isfinite(values).all():
            raise ValueError(f"nonfinite trajectory {name}")

    def at(mask: Array) -> int | None:
        ix = np.flatnonzero(mask)
        return int(ix[0]) + 1 if len(ix) else None

    info: dict[str, Any] = dict(
        solver=type(s).__name__,
        hz=hz,
        device=str(m.device),
        compiled=compiled,
        mass_kg=kg,
        shape_mu=m.shape_material_mu.numpy().tolist(),
        model_sha=model_hash,
        initial_sha=initial,
        commands_sha=_digest([cmd]),
        initial_contacts_sha=first,
        initial_contact_multiset_sha=first_multiset,
        deterministic_contacts=bool(pipeline.deterministic),
        peak_balance_error_n=float(abs(data["vertical_residual_n"]).max()),
        peak_balance_tick=int(np.argmax(abs(data["vertical_residual_n"]))) + 1,
        peak_candidates=int(data["candidate_count"].max()),
    )
    if solver_name != "steel":
        info["flagged_steps"] = {
            str(flag.name): int(np.count_nonzero(data["solver_flags"] & int(flag)))
            for flag in (mjw.OverflowType.ITERATIONS, mjw.OverflowType.LS_ITERATIONS)
        }
        info["peak_export_error_n"] = float(
            np.max(
                np.abs(data["force_on_cube"][:, :, 2].sum(1) - data["constraint_z_n"])
            )
        )
        data["solver_residual_n"] = (
            data["constraint_z_n"] + data["smooth_z_n"] - data["mass_acc_z_n"]
        )
    if case == "pinch":
        normal = data["force_on_cube"][:, :, 0] * np.array([1.0, -1.0])
        info.update(
            first_pinch_tick=at((normal > 0.5).all(axis=1)),
            first_slip_5mm_tick=at(data["down_mm"] > 5),
            first_drop_40mm_tick=at(data["down_mm"] > 40),
            down_375ms_mm=float(data["down_mm"][3 * hz // 8 - 1]),
            down_500ms_mm=float(data["down_mm"][hz // 2 - 1]),
            pad_force_n=normal[hz // 2 - 1].tolist(),
            final_down_mm=float(data["down_mm"][-1]),
        )
    else:
        central = (np.abs(cube[:, :2]) < 0.2).all(-1)
        gap = data["gap_mm"]
        info.update(
            minimum_central_mm=float(gap[central].min()),
            first_over_10mm=at(central & (gap < -10)),
            first_center_below_tick=at(central & (cube[:, 2] < 0)),
            first_outside_center=at(~central),
            first_load_tick=at(data["force_on_cube"][:, 0, 2] / hz > 1.0e-6),
            gap_after_4_mm=float(gap[3]),
        )
    return info, data


def _verify_inputs(
    previous: dict[str, Any],
    info: dict[str, Any],
    values: dict[str, Array],
    out: Path,
    label: str,
) -> None:
    for k in ("initial_sha", "model_sha", "commands_sha"):
        if previous[k] != info[k]:
            raise RuntimeError(f"{label} mismatched {k}")
    if previous["initial_contacts_sha"] == info["initial_contacts_sha"]:
        return
    # Preserve the failed row set for diagnosis without accepting its score.
    np.savez_compressed(
        out / f"{label}-rejected.npz",
        allow_pickle=False,
        **{
            field: a
            for field, a in values.items()
            if field.startswith("initial_rigid_contact_")
        },
    )
    if previous["initial_contact_multiset_sha"] == info["initial_contact_multiset_sha"]:
        raise RuntimeError(
            f"{label} matches only after sorting contacts. "
            "Check --ordered-contacts and the recorded witnesses."
        )
    raise RuntimeError(f"{label} mismatched initial contact geometry")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu")
    p.add_argument("--hz", type=int, default=240)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--solvers", choices=SOLVERS, nargs="+", default=SOLVERS)
    p.add_argument(
        "--cases",
        choices=("face", "corner", "impact", "pinch"),
        nargs="+",
        default=("impact", "face", "corner", "pinch"),
    )
    p.add_argument("--masses", type=float, nargs="+", default=[0.064, 0.2, 0.5])
    p.add_argument("--pull", type=float, nargs="+", default=[0.0, 12.0])
    p.add_argument("--iterations", type=int, default=30)
    p.add_argument(
        "--ordered-contacts",
        action="store_true",
        help="Order Newton contacts for all solvers. Keep raw row checks.",
    )
    p.add_argument("--mj-solver-tolerance", type=float)
    p.add_argument("--mj-line-search-iterations", type=int)
    p.add_argument(
        "--matched-mu",
        type=float,
        help="pinch only, apply one friction value to both materials",
    )
    p.add_argument("--beta", type=float, default=0.2)
    args = p.parse_args()
    if set(args.solvers) == {"steel"} and (
        args.mj_solver_tolerance is not None
        or args.mj_line_search_iterations is not None
    ):
        p.error("--mj-* options require at least one MuJoCo integrator")
    if "steel" not in args.solvers and args.beta != 0.2:
        p.error("--beta needs Steel")
    args.out.mkdir(parents=True, exist_ok=False)
    summary: dict[str, dict[str, Any]] = {}
    for case in args.cases:
        for mass in args.masses if case == "pinch" else [0.064]:
            for load in args.pull if case == "pinch" else [50.0]:
                key = f"{case}-{mass:g}-{load:g}"
                row: dict[str, Any] = {}
                summary[key] = row
                for name in args.solvers:
                    info, values = trace(
                        case,
                        name,
                        args.device,
                        args.hz,
                        mass=mass,
                        load=load,
                        iterations=args.iterations,
                        beta=args.beta if name == "steel" else 0.2,
                        solver_tolerance=args.mj_solver_tolerance
                        if name != "steel"
                        else None,
                        line_search_iterations=args.mj_line_search_iterations
                        if name != "steel"
                        else None,
                        matched_mu=args.matched_mu,
                        ordered_contacts=args.ordered_contacts,
                    )
                    if info["deterministic_contacts"] != args.ordered_contacts:
                        raise RuntimeError("unexpected collision ordering")
                    if row:
                        _verify_inputs(
                            next(iter(row.values())),
                            info,
                            values,
                            args.out,
                            f"{key}-{name}",
                        )
                    row[name] = info
                    np.savez_compressed(
                        args.out / (key + "-" + name + ".npz"),
                        allow_pickle=False,
                        **values,
                    )
                    print(
                        key,
                        name,
                        info.get("first_drop_40mm_tick"),
                        info.get("first_center_below_tick"),
                        info.get("first_load_tick"),
                        flush=True,
                    )
                    versions = {
                        k: metadata.version(k)
                        for k in ("newton", "warp-lang", "mujoco-warp", "numpy")
                    }
                    (args.out / "summary.json").write_text(
                        json.dumps(
                            {"runs": summary, "versions": versions},
                            indent=2,
                            allow_nan=False,
                        )
                    )


if __name__ == "__main__":
    main()
