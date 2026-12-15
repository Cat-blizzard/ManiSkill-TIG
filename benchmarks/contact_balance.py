"""Probe support geometry, angular momentum and parallel-jaw friction margins.

Run the fixed matrix with python -m benchmarks.contact_balance --out DIR.
All contact points use the poses before the solve. Each logged wrench is the
step's force on shape 0. The midpoint moment is a diagnostic approximation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from benchmarks.loaded_box import GRAVITY, box_gap
from benchmarks.solver_probe import SOLVERS, trace

Array = NDArray[Any]


def _points(pose: Array, local: Array) -> Array:
    """Apply a body pose with an xyzw quaternion to body-local witnesses."""
    xyz = pose[:, 3:6]
    uv = np.cross(xyz, local)
    return pose[:, :3] + local + 2 * (pose[:, 6:] * uv + np.cross(xyz, uv))


def support(row: dict[str, Any], data: dict[str, Array]) -> dict[str, Any]:
    """Decompose the first severe penetration into translation and rotation."""
    hz = row["hz"]
    before = data["before_pose"].astype(float)
    after = data["body_q"].astype(float)
    pre_gap = 1000 * box_gap(before[:, 1])
    dz = 1000 * (after[:, 1, 2] - before[:, 1, 2])
    rotation = 1000 * box_gap(after[:, 1]) - pre_gap - dz
    # The free cube is isotropic, so I * delta(omega)/dt is frame independent.
    inertia = data["cube_inertia"].astype(float)
    np.testing.assert_allclose(
        inertia, np.eye(3) * inertia[0, 0], rtol=1e-6, atol=1e-11
    )
    dw = data["body_qd"][:, 1, 3:].astype(float) - data["before_twist"][:, 1, 3:]
    torque = dw @ inertia * hz
    event = row["first_over_10mm"]
    # Read the step before release of the external force if no alert occurred.
    k = (event or min(hz // 2, len(after))) - 1
    ix = slice(0, int(data["candidate_count"][k]))
    ids = [data["shape_body"][data[f"shape{i}"][k, ix]] for i in (0, 1)]
    if not np.all(((ids[0] == 0) & (ids[1] == 1)) | ((ids[0] == 1) & (ids[1] == 0))):
        raise ValueError("unexpected body pair")
    sign = np.where(ids[0] == 1, 1.0, -1.0)[:, None]
    points = [_points(before[k, ids[i]], data[f"point{i}"][k, ix]) for i in (0, 1)]
    normals = -sign * data["normal"][k, ix]
    force = sign * data["wrench"][k, ix, :3]
    midpoint = 0.5 * (points[0] + points[1])
    moment = np.cross(midpoint - before[k, 1, :3], force).sum(axis=0)
    angular = np.linalg.norm(data["body_qd"][:, 1, 3:], axis=1)
    first = slice(0, k + 1)
    result: dict[str, Any] = dict(
        sample_tick=k + 1,
        candidate_count=len(ids[0]),
        pre_gap_mm=float(pre_gap[k]),
        delta_z_mm=float(dz[k]),
        rotation_mm=float(rotation[k]),
        gap_mm=float(data["gap_mm"][k]),
        upward_n=float(force[:, 2].sum()),
        applied_down_n=-float(data["command"][k, 1]),
        candidate_nz=normals[:, 2].tolist(),
        normal_load_n=np.sum(normals * force, axis=1).tolist(),
        angular_speed_rad_s=float(angular[k]),
        moment_midpoint_nm=moment.tolist(),
        angular_rate_nm=torque[k].tolist(),
        peak_angular_rad_s=float(angular[first].max()),
        peak_vertical_residual_n=float(abs(data["vertical_residual_n"][first]).max()),
    )
    if "inverse_weight" in data:
        result["invweight"] = float(data["inverse_weight"][0, :, 0].sum())
        if row["case"] != "impact":
            # Static counterfactual using the *initial* contact topology.
            # Only valid on the plateau of the impedance curve.
            tau, zeta = data["geom_solref"].reshape(-1, 2)[0].astype(float)
            dmax = float(data["geom_solimp"].reshape(-1, 5)[0, 1])
            count = {"face": 4, "edge": 2, "corner": 1}[row["case"]]
            depth = (50 + GRAVITY * row["mass_kg"]) * result["invweight"]
            depth *= (1 - dmax) * (tau * zeta) ** 2 / count
            result["fixed_support_prediction_mm"] = 1000 * depth
    return result


def _losses(hz: int, fingers: Array) -> list[int]:
    first = 3 * hz // 8
    pads = fingers[first - 1 : hz // 2, :, 0]
    if pads.shape != (hz // 2 - first + 1, 2) or not np.isfinite(pads).all():
        raise ValueError("invalid pre-load measurements")
    return (np.flatnonzero((pads[:, 0] <= 0) | (pads[:, 1] >= 0)) + first).tolist()


def pinch(row: dict[str, Any], data: dict[str, Array]) -> dict[str, Any]:
    """Evaluate the flat-pad margin using pre-load force and the final commanded pull."""
    hz = row["hz"]
    fingers = data["force_on_cube"]
    normal = (fingers[:, 0, 0] - fingers[:, 1, 0]).astype(float)
    window = slice(3 * hz // 8 - 1, hz // 2)
    if _losses(hz, fingers):
        raise ValueError("missing pre-load pinch")
    # This fixture has identical pads, no adhesion, no contact priority,
    # and no motion command along the load axis.
    materials = row["shape_mu"]
    if len(materials) != 3 or materials[0] != materials[1]:
        raise ValueError("expected identical pads and one payload")
    mu = (
        (materials[0] + materials[2]) / 2
        if row["engine"] == "steel"
        else max(materials)
    )
    preload = float(np.mean(normal[window]))
    needed = GRAVITY * row["mass_kg"] - data["command"][:, 1].astype(float)
    overloaded = np.flatnonzero(needed > mu * preload)
    return dict(
        preload_loss_ticks=[],
        normal_sum_n=preload,
        pre_vertical_n=float(fingers[window, :, 2].sum(1).mean()),
        mu=mu,
        projected_capacity_n=preload * mu,
        required_n=float(needed[-1]),
        margin_n=preload * mu - float(needed[-1]),
        first_over_static_tick=int(overloaded[0]) + 1 if len(overloaded) else None,
        normal_at_750ms_n=float(normal[3 * hz // 4 - 1]),
    )


def cases() -> list[dict[str, Any]]:
    """Vary one input at a time within the free or guided support and pinch series."""
    groups: list[dict[str, Any]] = [{"case": "impact"}]
    for case in ("face", "edge", "corner"):
        for guided in (False, True):
            groups.append(dict(case=case, guided=guided))
    for hz in (480, 960):
        groups.append(dict(case="corner", hz=hz))
    for mass in (0.064, 0.2, 0.5):
        for pull, target, mu in (
            (0.0, 0.010, None),
            (12.0, 0.010, None),
            (12.0, 0.014, None),
            (12.0, 0.010, 1.15),
            (12.0, 0.010, 2.0),
        ):
            groups.append(
                dict(
                    case="pinch", mass=mass, load=pull, jaw_target=target, matched_mu=mu
                )
            )
    return groups


def measure(out: Path, device: str) -> None:
    out.mkdir(parents=True, exist_ok=False)
    records: list[dict[str, Any]] = []
    for i, params in enumerate(cases()):
        baseline = None
        for engine in SOLVERS:
            info, data = trace(
                **params,
                solver_name=engine,
                device=device,
                ordered_contacts=True,
                capture_witnesses=True,
            )
            path = out / f"{i:02d}-{engine}.npz"
            np.savez_compressed(path, allow_pickle=False, **data)
            fields = (
                "model_sha",
                "initial_sha",
                "commands_sha",
                "initial_contacts_sha",
            )
            confirmed = {k: info[k] for k in fields}
            if baseline is not None and confirmed != baseline:
                raise ValueError(f"mismatched inputs for {path.name}")
            baseline = confirmed
            row = dict(info, **params, engine=engine, trace=path.name)
            if params["case"] == "pinch":
                lost = _losses(row["hz"], data["force_on_cube"])
                # Keep the measured outcome but never score a static margin
                # for an intermittent grip or discard the offending steps.
                if lost:
                    row["balance"] = dict(preload_loss_ticks=lost, margin_n=None)
                    print(f"{path.name}: intermittent pinch at ticks {lost}")
                else:
                    row["balance"] = pinch(row, data)
            else:
                row["balance"] = support(row, data)
            records.append(row)
        print(i, params, flush=True)
        (out / "summary.json").write_text(
            json.dumps(records, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    measure(args.out, args.device)


if __name__ == "__main__":
    main()
