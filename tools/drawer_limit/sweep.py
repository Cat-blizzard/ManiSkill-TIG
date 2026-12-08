"""Replay an isolated drawer slide at physics-step resolution using the M1 fixture."""

import argparse
import hashlib
import json
import math
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

import mujoco
import newton
import numpy as np
from protocol import load_protocol
from run_provenance import runtime_provenance

import mani_skill

sys.path.insert(
    0, str(Path(mani_skill.__file__).resolve().parents[1] / "tests/sim/newton")
)
import test_drawer_cabinet as fixture  # noqa: E402

CONFIGURATIONS = ("default", "1e6-original", "1e6-double", "1e6-zeta1")


def phases(protocol, force):
    if protocol == "idle":
        return [("idle", 1.0, 0.0)]
    stages = [
        ("open", fixture.PHASE_SECONDS, force),
        ("closed", fixture.PHASE_SECONDS, -force),
    ]
    if protocol == "legacy":
        return stages
    return [
        stages[0],
        ("unload_open", 0.5, 0.0),
        stages[1],
        ("unload_closed", 0.5, 0.0),
    ]


def configure(sim, art, cabinet, config):
    model = sim.model
    assert model.joint_dof_count == 1
    if config != "default":
        ke = 1e6
        factor = {"1e6-original": 1, "1e6-double": 2, "1e6-zeta1": math.sqrt(20)}[
            config
        ]
        kd = 2 * math.sqrt(ke * cabinet.drawer_mass) * factor
        model.joint_limit_ke.fill_(ke)
        model.joint_limit_kd.fill_(kd)
        sim.notify_model_changed(newton.ModelFlags.JOINT_DOF_PROPERTIES)

    mjw = sim._solver.mjw_model
    solref = mjw.jnt_solref.numpy().reshape(-1, 2).ravel()
    assert solref.shape == (2,)
    refsafe = not (int(mjw.opt.disableflags) & int(mujoco.mjtDisableBit.mjDSBL_REFSAFE))
    # MuJoCo Warp uses another safeguard for its discrete integrator.
    from mujoco_warp._src.types import IntegratorType

    discrete = int(mjw.opt.integrator) == int(IntegratorType.DISCRETE)
    drawer = art.find_link_by_name("drawer")
    bodies = art.physics_articulation.link_body_indices.numpy()[0]
    return {
        "device": str(model.device),
        "sim_hz": sim.cfg.sim_freq,
        "control_hz": sim.cfg.control_freq,
        "range_m": art.get_qlimits().numpy()[0, 0].tolist(),
        "drawer_mass_kg": float(model.body_mass.numpy()[bodies[drawer.index]]),
        "dof_damping_Ns_m": float(mjw.dof_damping.numpy().item()),
        "ke": float(model.joint_limit_ke.numpy()[0]),
        "kd": float(model.joint_limit_kd.numpy()[0]),
        "solref": solref.tolist(),
        "solimp": mjw.jnt_solimp.numpy().reshape(-1, 5)[0].tolist(),
        "integrator": int(mjw.opt.integrator),
        "solver": int(mjw.opt.solver),
        "iterations": int(mjw.opt.iterations),
        "ls_iterations": int(mjw.opt.ls_iterations),
        "refsafe": bool(refsafe),
        "effective_timeconst_s": (
            float(max(solref[0], 2 * sim.timestep))
            if refsafe and not discrete
            else None
        ),
        "newton_version": version("newton"),
        "mujoco_warp_version": version("mujoco-warp"),
    }


def simulate(config, protocol, force, device, replay=None):
    with tempfile.TemporaryDirectory() as directory:
        sim, art, cabinet = fixture._build(Path(directory), 1, device)
        urdf = (Path(directory) / "drawer_cabinet.urdf").read_bytes()
    try:
        settings = configure(sim, art, cabinet, config)
        hz = sim.cfg.sim_freq
        substeps = hz // sim.cfg.control_freq
        assert hz == 240 and substeps == 4
        root = art.root_pose.numpy()[0]
        if sim.model.device.is_cuda != device.startswith("cuda"):
            raise RuntimeError(
                f"Requested {device}, got Newton model on {sim.model.device}"
            )
        settings.update(
            requested_backend=f"newton_mjwarp:{device}",
            backend=f"newton_mjwarp:{sim.model.device}",
            urdf_sha256=hashlib.sha256(urdf).hexdigest(),
            gravity_m_s2=sim.model.gravity.numpy()[0].tolist(),
            timestep_s=float(sim.timestep),
            actual_initial_root_xyz=root[:3].tolist(),
            actual_initial_root_xyzw=root[3:].tolist(),
            actual_initial_q_m=float(art.get_qpos().numpy()[0, 0]),
            actual_initial_v_m_s=float(art.get_qvel().numpy()[0, 0]),
            qf_source="Newton articulation control.joint_f after set_qf, before physics_step",
        )
        if replay is None:
            schedule = [
                (name, effort, round(seconds * hz))
                for name, seconds, effort in phases(protocol, force)
            ]
        else:
            if settings["urdf_sha256"] != replay["urdf_sha256"]:
                raise ValueError("Loaded Newton URDF differs from the replay protocol")
            np.testing.assert_equal(
                [hz, sim.cfg.control_freq], [replay["sim_hz"], replay["control_hz"]]
            )
            np.testing.assert_allclose(sim.timestep, 1 / replay["sim_hz"], rtol=1e-7)
            np.testing.assert_allclose(
                root[:3], replay["root_position_m"], atol=1e-6, rtol=0
            )
            yaw = replay["root_yaw_rad"] / 2
            expected_q = [0, 0, math.sin(yaw), math.cos(yaw)]
            np.testing.assert_allclose(abs(np.dot(root[3:], expected_q)), 1, atol=1e-7)
            np.testing.assert_equal(
                [settings["actual_initial_q_m"], settings["actual_initial_v_m_s"]],
                [replay["initial_q_m"], replay["initial_v_m_s"]],
            )
            schedule = [
                (p["name"], p["force_N"], p["physics_steps"]) for p in replay["phases"]
            ]
        names, forces, qpos, qvel = [], [], [], []

        def sample(name, effort):
            names.append(name)
            forces.append(effort)
            qpos.append(float(art.get_qpos().numpy()[0, 0]))
            qvel.append(float(art.get_qvel().numpy()[0, 0]))

        sample("initial", float(art.get_qf().numpy()[0, 0]))
        for name, effort, steps in schedule:
            art.set_qf(np.full((1, 1), effort, dtype=np.float32))
            for i in range(steps):
                # Preserve control_step's collision refresh cadence and observe each substep.
                if i % substeps == 0:
                    sim._collision_pipeline.collide(sim.state, sim._contacts)
                qf = float(art.get_qf().numpy()[0, 0])
                if qf != effort:
                    raise ValueError(
                        f"Expected {effort} N in Newton control, read {qf} N"
                    )
                sim.physics_step()
                sample(name, qf)
        if not np.isfinite([qpos, qvel]).all():
            raise RuntimeError("Non-finite drawer state")
        trace = dict(
            t_s=np.arange(len(names)) / hz,
            phase=np.array(names),
            force_N=np.array(forces),
            qpos_m=np.array(qpos),
            qvel_m_s=np.array(qvel),
        )
        return settings, trace
    finally:
        sim.close()


def summarize(trace, settings):
    low, high = settings["range_m"]
    hz = settings["sim_hz"]
    metrics = {}
    for name in dict.fromkeys(trace["phase"][1:]):
        where = trace["phase"] == name
        q = trace["qpos_m"][where]
        v = trace["qvel_m_s"][where]
        data = dict(
            end_q_m=float(q[-1]),
            end_v_m_s=float(v[-1]),
            min_q_m=float(q.min()),
            max_q_m=float(q.max()),
            min_normalized=float((q.min() - low) / (high - low)),
            max_normalized=float((q.max() - low) / (high - low)),
            outside_samples=int(np.count_nonzero((q < low) | (q > high))),
        )
        if name != "idle":
            target, direction = (high, 1) if "open" in name else (low, -1)
            signed = direction * (q - target)
            data["peak_excess_mm"] = 1000 * max(0, float(signed.max()))
            hits = np.flatnonzero(signed >= 0)
            if name in ("open", "closed") and len(hits):
                first = hits[0]
                data["hit_s"] = (int(first) + 1) / hz
                data["first_crossing_excess_mm"] = float(signed[first]) * 1000
                data["hit_velocity_m_s"] = float(v[first])
                data["rebound_inside_mm"] = 1000 * max(0, -float(signed[first:].min()))
                # Remain within a 1 mm band of the specified stop for the rest of this phase.
                outside = np.flatnonzero(np.abs(signed[first:]) > 1e-3)
                first_stable = first if not len(outside) else first + outside[-1] + 1
                data["settled_after_hit_s"] = (
                    float(first_stable - first) / hz if first_stable < len(q) else None
                )
        metrics[str(name)] = data
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--protocol-file", type=Path, help="Run just the frozen direct pull/push"
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--configs", nargs="+", choices=CONFIGURATIONS, default=CONFIGURATIONS
    )
    args = parser.parse_args()
    replay = load_protocol(args.protocol_file) if args.protocol_file else None
    provenance = runtime_provenance("newton")
    args.out.mkdir(parents=True, exist_ok=True)
    cabinet = fixture.drawer_cabinet()
    (args.out / "drawer_cabinet.urdf").write_bytes(cabinet.urdf.encode("utf-8"))
    spec = dict(
        root_position=fixture.ROOT_POSITION,
        root_yaw=fixture.ROOT_YAW,
        stroke=fixture.STROKE,
        damping=fixture.DAMPING,
        drawer_mass=cabinet.drawer_mass,
    )
    (args.out / "drawer_cabinet_spec.json").write_text(
        json.dumps(spec, indent=2) + "\n"
    )
    cases = [("legacy", 10)]
    if replay is None:
        cases.extend([("release", 5), ("release", 10), ("release", 20), ("idle", 0)])
    rows = []
    for config in args.configs:
        for protocol, force in cases:
            settings, trace = simulate(config, protocol, force, args.device, replay)
            settings["provenance"] = provenance
            stem = f"{config}-{protocol}-{force}N"
            np.savez_compressed(args.out / f"{stem}.npz", **trace)
            metrics = summarize(trace, settings)
            rows.append(
                dict(
                    config=config,
                    protocol=protocol,
                    force_N=force,
                    trace=f"{stem}.npz",
                    settings=settings,
                    metrics=metrics,
                )
            )
            print(
                stem,
                {name: value.get("peak_excess_mm") for name, value in metrics.items()},
                flush=True,
            )
    (args.out / "summary.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
