"""Press a 40 mm cube onto a kinematic table using only Newton.

The vertical force is applied at the center of mass. No robot, target
position, feedback loop, task reward, or ManiSkill imports are involved.
Run this file directly with the pinned Newton installation.
"""

from __future__ import annotations

import argparse
import json
import math
from importlib import metadata
from pathlib import Path
from typing import Any

import newton
import numpy as np
import warp as wp
from numpy.typing import NDArray

HALF = 0.02
TABLE_HALF = (1.209, 0.6045, 0.45982146)
LOADS = (0.0, 5.0, 15.0, 30.0, 50.0, 60.0)
GRAVITY = 9.81
# A diagnostic alert at one quarter of the 40 mm edge length.
ALERT_MM = 2 * HALF * 1000 / 4


def build_table_model(
    loads: tuple[float, ...],
    device: str,
    ke: float,
    kd: float,
    support: str,
    guided: bool,
) -> Any:
    world = newton.ModelBuilder()
    material = newton.ModelBuilder.ShapeConfig(
        density=1000.0, mu=0.3, margin=0.0, gap=0.1, ke=ke, kd=kd
    )

    def pose(z: float) -> wp.transform:
        return wp.transform(wp.vec3(0.0, 0.0, z), wp.quat_identity())

    table = world.add_body(xform=pose(-TABLE_HALF[2]), is_kinematic=True)
    world.add_shape_box(
        table, hx=TABLE_HALF[0], hy=TABLE_HALF[1], hz=TABLE_HALF[2], cfg=material
    )
    if support == "face":
        z, qx, qy, qw = HALF, 0.0, 0.0, 1.0
    elif support == "edge":
        angle = math.pi / 8
        z, qx, qy, qw = HALF * math.sqrt(2), math.sin(angle), 0.0, math.cos(angle)
    elif support == "corner":
        angle = math.acos(1 / math.sqrt(3)) / 2
        a = math.sin(angle) / math.sqrt(2)
        z, qx, qy, qw = HALF * math.sqrt(3), a, -a, math.cos(angle)
    else:
        raise ValueError("unknown support")
    initial = wp.transform(wp.vec3(0.0, 0.0, z), wp.quat(qx, qy, 0.0, qw))
    if guided:
        cube = world.add_link(xform=initial)
        joint = world.add_joint_prismatic(
            -1,
            cube,
            axis=wp.vec3(0.0, 0.0, 1.0),
            parent_xform=pose(z),
            child_xform=wp.transform(
                wp.vec3(0.0, 0.0, 0.0), wp.quat(-qx, -qy, 0.0, qw)
            ),
        )
        world.add_articulation([joint])
    else:
        cube = world.add_body(xform=initial)
    world.add_shape_box(cube, hx=HALF, hy=HALF, hz=HALF, cfg=material)
    builder = newton.ModelBuilder()
    for _ in loads:
        builder.add_world(world)
    return builder.finalize(device=device)


def box_gap(q: NDArray[Any]) -> NDArray[Any]:
    """Lowest rotated vertex in world z. Newton stores xyzw quaternions."""
    x, y, z, w = q[:, 3:].T
    axis = np.stack(
        (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)), axis=1
    )
    return q[:, 2] - HALF * np.abs(axis).sum(axis=1)


def run(
    frequency: int,
    integrator: str,
    *,
    device: str = "cpu",
    loads: tuple[float, ...] = LOADS,
    support_pose: str = "face",
    guided: bool = False,
    mujoco_contacts: bool = False,
    ke: float = 2500.0,
    kd: float = 100.0,
    iterations: int = 30,
    ls_iterations: int = 10,
) -> dict[str, Any]:
    """Ramp downwards over 1/8 s, hold to 1/2 s, remove the load for 1/4 s."""
    if (
        frequency <= 0
        or frequency % 8
        or integrator not in ("discrete", "implicitfast")
    ):
        raise ValueError(
            "expected a positive multiple of 8 Hz and a supported integrator"
        )
    if not loads or not np.isfinite(loads).all() or min(loads) < 0:
        raise ValueError("invalid loads")
    if min(ke, kd, iterations, ls_iterations) <= 0 or not np.isfinite((ke, kd)).all():
        raise ValueError("expected positive stiffness, damping and iteration counts")
    model = build_table_model(loads, device, ke, kd, support_pose, guided)
    ids = np.arange(1, 2 * len(loads), 2)
    masses = model.body_mass.numpy()[ids].astype(np.float64)
    np.testing.assert_allclose(masses, 0.064, rtol=1e-6)
    pipeline = newton.CollisionPipeline(
        model,
        reduce_contacts=True,
        broad_phase="nxn",
        rigid_contact_max=1024 * len(loads),
    )
    contacts = pipeline.contacts()
    solver: Any = newton.solvers.SolverMuJoCo(
        model,
        solver="newton",
        integrator=integrator,
        iterations=iterations,
        ls_iterations=ls_iterations,
        nconmax=1024,
        cone="elliptic",
        impratio=50.0,
        use_mujoco_cpu=False,
        use_mujoco_contacts=mujoco_contacts,
    )
    a, b = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, a)
    control = model.control()
    forces = np.zeros((2 * len(loads), 6), np.float32)
    dt = 1 / frequency
    ticks = 3 * frequency // 4
    data = np.empty((ticks, len(loads), 16), np.float64)
    last_v = a.body_qd.numpy()[ids, 2].astype(np.float64)
    np.testing.assert_allclose(box_gap(a.body_q.numpy()[ids]), 0.0, atol=1e-8)
    for t in range(ticks):
        load = (
            np.array(loads) * min(1.0, 8 * (t + 1) / frequency)
            if t < frequency // 2
            else np.zeros(len(loads))
        )
        if not mujoco_contacts:
            pipeline.collide(a, contacts)
        a.clear_forces()
        forces[ids, 2] = -load
        a.body_f.assign(forces)
        solver.step(a, b, control, contacts, dt)
        a, b = b, a
        q = a.body_q.numpy()[ids].astype(np.float64)
        vz = a.body_qd.numpy()[ids, 2].astype(np.float64)
        expected = masses * ((vz - last_v) / dt + GRAVITY) + load
        mj = solver.mjw_data
        n = int(mj.nacon.numpy()[0])
        if n > mj.naconmax or n < 0:
            raise RuntimeError("contact overflow")
        rows = mj.contact.efc_address.numpy()[:n, 0]
        w = mj.contact.worldid.numpy()[:n]
        active = rows >= 0
        support = np.zeros(len(loads))
        np.add.at(support, w[active], mj.efc.force.numpy()[w[active], rows[active]])
        # Geometry is sampled after the solve. The row distance and normal are
        # from the collision detection just before that solve.
        dist = np.zeros(len(loads))
        normal_z = np.ones(len(loads))
        np.minimum.at(dist, w[active], mj.contact.dist.numpy()[:n][active])
        np.minimum.at(
            normal_z, w[active], np.abs(mj.contact.frame.numpy()[:n, 0, 2][active])
        )
        data[t] = np.stack(
            (
                load,
                1000 * box_gap(q),
                vz,
                support,
                expected,
                support - expected,
                np.bincount(w[active], minlength=len(loads)),
                1000 * q[:, 2],
                1000 * q[:, 0],
                1000 * q[:, 1],
                q[:, 3],
                q[:, 4],
                q[:, 5],
                q[:, 6],
                1000 * dist,
                normal_z,
            ),
            axis=-1,
        )
        last_v = vz
    if not np.isfinite(data).all():
        raise ValueError("nonfinite trajectory")
    hold = data[3 * frequency // 8 : frequency // 2]
    steady = hold.mean(axis=0)
    geom = solver.mjw_model
    # The full circumscribed sphere must remain over the table footprint.
    over_table = (
        np.abs(data[:, :, 8:10] * 0.001) + math.sqrt(3) * HALF
        < np.array(TABLE_HALF[:2])
    ).all(-1)
    below = (data[:, :, 7] < 0) & over_table

    def first(mask: NDArray[Any]) -> int | None:
        indices = np.flatnonzero(mask)
        return int(indices[0] + 1) if indices.size else None

    return dict(
        device=str(model.device),
        hz=frequency,
        support_pose=support_pose,
        guided=guided,
        mujoco_contacts=mujoco_contacts,
        integrator=integrator,
        iterations=iterations,
        ls_iterations=ls_iterations,
        mass_kg=float(masses[0]),
        ke=ke,
        kd=kd,
        body_invweight0=geom.body_invweight0.numpy()[0, :, 0].tolist(),
        geom_solref=geom.geom_solref.numpy().reshape(-1, 2)[0].tolist(),
        geom_solimp=geom.geom_solimp.numpy().reshape(-1, 5)[0].tolist(),
        columns=[
            "load_n",
            "gap_mm",
            "vz_m_s",
            "support_n",
            "required_support_n",
            "imbalance_n",
            "constraint_normals",
            "center_z_mm",
            "center_x_mm",
            "center_y_mm",
            "qx",
            "qy",
            "qz",
            "qw",
            "minimum_negative_contact_distance_mm",
            "min_abs_normal_z",
        ],
        summary=[
            dict(
                load_n=force,
                first_outside_footprint_tick=first(~over_table[:, i]),
                first_center_below_surface_tick=first(below[:, i]),
                first_over_10mm_tick=first(
                    (data[:, i, 1] < -ALERT_MM) & over_table[:, i]
                ),
                mean_rows=steady[i, 6],
                min_rows=hold[:, i, 6].min(),
                max_rows=hold[:, i, 6].max(),
                mean_center_z_mm=steady[i, 7],
                hold_max_imbalance_n=np.abs(hold[:, i, 5]).max(),
                mean_gap_mm=steady[i, 1],
                mean_support_n=steady[i, 3],
                hold_max_abs_vz_m_s=np.abs(hold[:, i, 2]).max(),
                worst_gap_mm=data[:, i, 1].min(),
                final_gap_mm=data[-1, i, 1],
                peak_imbalance_n=np.abs(data[:, i, 5]).max(),
            )
            for i, force in enumerate(loads)
        ],
        ticks=data.tolist(),
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hz", type=int, nargs="+", default=[240, 480, 960])
    p.add_argument(
        "--integrators",
        choices=["implicitfast", "discrete"],
        nargs="+",
        default=["discrete", "implicitfast"],
    )
    p.add_argument("--device", default="cpu")
    p.add_argument("--support", choices=["face", "edge", "corner"], default="face")
    p.add_argument(
        "--guided",
        action="store_true",
        help="constrain rotation and horizontal translation with a prismatic joint",
    )
    p.add_argument(
        "--mujoco-contacts",
        action="store_true",
        help="use MuJoCo Warp collision detection",
    )
    p.add_argument("--loads", type=float, nargs="+", default=LOADS)
    p.add_argument("--ke", type=float, default=2500.0)
    p.add_argument("--kd", type=float, default=100.0)
    p.add_argument("--iterations", type=int, default=30)
    p.add_argument("--ls-iterations", type=int, default=10)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    results: list[dict[str, Any]] = []
    for frequency in args.hz:
        for integrator in args.integrators:
            result = run(
                frequency,
                integrator,
                device=args.device,
                support_pose=args.support,
                guided=args.guided,
                mujoco_contacts=args.mujoco_contacts,
                loads=tuple(args.loads),
                ke=args.ke,
                kd=args.kd,
                iterations=args.iterations,
                ls_iterations=args.ls_iterations,
            )
            print(
                frequency,
                integrator,
                [round(float(row["mean_gap_mm"]), 4) for row in result["summary"]],
                flush=True,
            )
            results.append(result)
    versions = {
        k: metadata.version(k) for k in ("newton", "warp-lang", "mujoco-warp", "numpy")
    }
    try:
        versions["mujoco"] = metadata.version("mujoco")
    except metadata.PackageNotFoundError:
        versions["mujoco-core"] = metadata.version("mujoco-core")
    with args.out.open("x", encoding="utf-8") as f:
        json.dump({"versions": versions, "runs": results}, f, allow_nan=False)


if __name__ == "__main__":
    main()
