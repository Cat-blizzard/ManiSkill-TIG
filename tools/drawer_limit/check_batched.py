"""Check the original drawer pull/push using the batched control-step entry point."""

import argparse
import json
import sys
import tempfile
from pathlib import Path

import newton
import numpy as np

import mani_skill

sys.path.insert(
    0, str(Path(mani_skill.__file__).resolve().parents[1] / "tests/sim/newton")
)
import test_drawer_cabinet as cabinet  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worlds", type=int, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--gains", nargs=2, type=float, metavar=("KE", "KD"))
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        sim, art, _ = cabinet._build(Path(directory), args.worlds, args.device)
    try:
        model = sim.model
        if model.joint_dof_count != args.worlds:
            raise ValueError(
                "Expected one drawer slide and no other DOF in every world"
            )
        if args.gains is not None:
            model.joint_limit_ke.fill_(args.gains[0])
            model.joint_limit_kd.fill_(args.gains[1])
            sim.notify_model_changed(newton.ModelFlags.JOINT_DOF_PROPERTIES)

        q = [art.get_qpos().numpy()[:, 0].copy()]
        phase_steps = round(cabinet.PHASE_SECONDS * sim.cfg.control_freq)
        for force in (cabinet.FORCE, -cabinet.FORCE):
            art.set_qf(np.full((args.worlds, 1), force, dtype=np.float32))
            for _ in range(phase_steps):
                sim.control_step()
                q.append(art.get_qpos().numpy()[:, 0].copy())
        trace = np.asarray(q, dtype=np.float64)
        if not np.isfinite(trace).all():
            raise RuntimeError("Non-finite drawer position")
        summary = {
            "device": str(model.device),
            "worlds": args.worlds,
            "cuda_graph": sim._control_step_graph is not None,
            "sim_hz": sim.cfg.sim_freq,
            "sample_hz": sim.cfg.control_freq,
            "force_N": cabinet.FORCE,
            "phase_s": cabinet.PHASE_SECONDS,
            "ke": np.unique(model.joint_limit_ke.numpy()).tolist(),
            "kd": np.unique(model.joint_limit_kd.numpy()).tolist(),
            "solref": np.unique(
                sim._solver.mjw_model.jnt_solref.numpy().reshape(-1, 2), axis=0
            ).tolist(),
            "open_peak_excess_mm": 1000
            * max(0, trace[: phase_steps + 1].max() - cabinet.STROKE),
            "closed_peak_excess_mm": 1000 * max(0, -trace[phase_steps:].min()),
            "max_world_spread_mm": 1000 * np.ptp(trace, axis=1).max(),
            "q_world0_m": trace[:, 0].tolist(),
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    finally:
        sim.close()


if __name__ == "__main__":
    main()
