"""Summarize paired Panda replays using identical collision geometry in all engines."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from replay import scene_digest
from scipy.spatial.transform import Rotation


def box_separation(link_pose, shape, cube_pose, cube_half):
    """Maximum signed gap along the 15 separating axes of two oriented boxes (m).

    Negative values give the minimum translation to separate overlapping boxes.
    Positive values give a projected gap, a lower bound on Euclidean distance.
    """
    link_rot = Rotation.from_quat(link_pose[:, 3:])
    centre = link_pose[:, :3] + link_rot.apply(shape["pose"][:3])
    a = (
        (link_rot * Rotation.from_quat(shape["pose"][3:]))
        .as_matrix()
        .transpose(0, 2, 1)
    )
    b = Rotation.from_quat(cube_pose[:, 3:]).as_matrix().transpose(0, 2, 1)
    cross = np.cross(a[:, :, None, :], b[:, None, :, :]).reshape(len(a), 9, 3)
    axes = np.concatenate((a, b, cross), axis=1)
    norms = np.linalg.norm(axes, axis=2, keepdims=True)
    axes /= np.maximum(norms, 1e-12)
    projections_a = np.abs(axes @ a.transpose(0, 2, 1)) @ shape["half_size_m"]
    projections_b = np.abs(axes @ b.transpose(0, 2, 1)).sum(axis=2) * cube_half
    gap = np.abs(np.einsum("nai,ni->na", axes, centre - cube_pose[:, :3]))
    gaps = gap - projections_a - projections_b
    return np.max(np.where(norms[:, :, 0] > 1e-8, gaps, -np.inf), axis=1)


def relative_pose(trace):
    tcp, cube = trace["tcp_pose"], trace["cube_pose"]
    inv = Rotation.from_quat(tcp[:, 3:]).inv()
    return inv.apply(cube[:, :3] - tcp[:, :3]), inv * Rotation.from_quat(cube[:, 3:])


def end(phase, name):
    # Index 0 is the settled state. Command i produces state i+1.
    return np.flatnonzero(phase == name)[-1] + 1


def metrics(trace, phase, fixture):
    cube, tcp = trace["cube_pose"][:, :3], trace["tcp_pose"][:, :3]
    cube_half = fixture["cube_half_size_m"][0]
    gap, pad_gap = [], []
    for side in ("left", "right"):
        shapes = sorted(fixture["finger_shapes"][side], key=lambda s: s["pose"][2])
        side_gaps = [
            box_separation(trace[side + "_pose"], shape, trace["cube_pose"], cube_half)
            for shape in shapes
        ]
        gap.append(np.min(side_gaps, axis=0))
        pad_gap.append(side_gaps[-1])  # Most distal collision box is the rubber tip.
    near = np.min(gap, axis=0) <= 0.002
    if "left_contact_force_n" in trace:
        for side in ("left", "right"):
            near |= np.linalg.norm(trace[side + "_contact_force_n"], axis=1) > 0.01
    approach = end(phase, "ready")
    close = end(phase, "close")
    lift, transfer = end(phase, "lift"), end(phase, "transfer")
    release_start = np.flatnonzero(phase == "release")[0]
    pos, rot = relative_pose(trace)
    height = cube[:, 2] - cube[0, 2]
    closing = slice(approach, close + 1)
    carrying = slice(lift, transfer + 1)
    first_near = np.flatnonzero(near)
    move = np.linalg.norm(cube[closing, :2] - cube[approach, :2], axis=1)
    carried = np.min(height[carrying]) >= 0.050
    released = bool(np.min(np.array(gap)[:, -1]) > 0.002 and abs(height[-1]) < 0.002)
    slip = np.linalg.norm(pos[carrying] - pos[lift], axis=1)
    overlap = np.maximum(0, -np.min(pad_gap, axis=0)) * 1000
    metrics = dict(
        closing_cube_shift_mm=float(move.max() * 1000),
        closing_pad_overlap_mm=float(overlap[closing].max()),
        max_pad_overlap_mm=float(overlap.max()),
        hold_end_pad_overlap_mm=float(overlap[end(phase, "hold")]),
        hold_peak_pad_overlap_mm=float(overlap[lift : end(phase, "hold") + 1].max()),
        closing_tcp_x_travel_mm=float((tcp[close, 0] - tcp[approach, 0]) * 1000),
        drive_readback_max_abs=float(
            np.max(np.abs(trace["drive_target"][1:] - trace["q_target"]))
        ),
        peak_finger_asymmetry_mm=float(
            np.max(np.abs(trace["qpos"][closing, 7] - trace["qpos"][closing, 8])) * 1000
        ),
        lift_end_mm=float(height[lift] * 1000),
        peak_cube_lift_mm=float(height.max() * 1000),
        min_carry_height_mm=float(np.min(height[carrying]) * 1000),
        carry_relative_drift_mm=float(slip.max() * 1000),
        carry_relative_rotation_deg=float(
            np.rad2deg((rot[lift].inv() * rot[carrying]).magnitude().max())
        ),
        carried=bool(carried),
        released_on_table=released,
        final_xy_mm=(cube[-1, :2] * 1000).tolist(),
        end_offset_from_release_tcp_xy_mm=float(
            np.linalg.norm(cube[-1, :2] - tcp[release_start, :2]) * 1000
        ),
    )
    return metrics, int(first_near[0]) if len(first_near) else len(cube), pos, rot


def read_trace(path, plan, backend, digest, expected_armature):
    with np.load(path, allow_pickle=False) as data:
        trace = dict(data)
    if (
        str(trace["backend"].item()) != backend
        or str(trace["plan_sha256"].item()) != digest
    ):
        raise ValueError(f"{path}: wrong backend or plan")
    if trace["scene_sha256"].item() != scene_digest():
        raise ValueError(f"{path}: scene signature differs")
    for key in ("q_target", "t_s", "phase"):
        np.testing.assert_array_equal(trace[key], plan[key])
    np.testing.assert_allclose(
        trace["t_state_s"],
        np.arange(len(plan["t_s"]) + 1) / int(plan["control_hz"]),
        rtol=0,
        atol=1e-7,
    )
    np.testing.assert_allclose(
        trace["finger_armatures"], [expected_armature] * 2, atol=1e-7
    )
    np.testing.assert_allclose(
        trace["drive_target"][1:], plan["q_target"], rtol=0, atol=2e-6
    )
    return trace


def summarize(directory, label, fixture):
    plan_path = directory / f"{label}.npz"
    digest = hashlib.sha256(plan_path.read_bytes()).hexdigest()
    result = {"plan_sha256": digest, "runs": {}}
    traces, starts, relative = {}, [], {}
    with np.load(plan_path, allow_pickle=False) as plan:
        for name, inertia in (("ms3", 0), ("ms4", 0), ("ms4a", 0.1)):
            trace = read_trace(
                directory / f"{name}-{label}.npz", plan, name, digest, inertia
            )
            traces[name] = trace
            values, first, pos, rot = metrics(trace, plan["phase"], fixture)
            result["runs"][name] = values
            starts.append(first)
            relative[name] = (pos, rot)
        if label == "steady":
            repeat = read_trace(
                directory / "ms3-steady-repeat.npz", plan, "ms3", digest, 0
            )
            fields = ("qpos", "cube_pose", "tcp_pose", "left_pose", "right_pose")
            result["ms3_repeat_max_component_diff"] = {
                key: float(np.max(np.abs(repeat[key] - traces["ms3"][key])))
                for key in fields
            }
        result["commands"] = len(plan["t_s"])
        result["duration_s"] = len(plan["t_s"]) / int(plan["control_hz"])
    # One common left-of-contact instant for all engines. The proximity guard is
    # deliberately larger than nominal penetration; no interpolation to a contact time.
    if min(starts) in (0, len(traces["ms3"]["qpos"])):
        raise ValueError("Cannot bracket the first approach from a separated state")
    k = min(starts) - 1
    result["precontact_time_s"] = float(traces["ms3"]["t_state_s"][k])
    for name, (pos, rot) in relative.items():
        base_pos, base_rot = relative["ms3"]
        result["runs"][name]["precontact_delta_mm"] = float(
            np.linalg.norm(pos[k] - base_pos[k]) * 1000
        )
        result["runs"][name]["precontact_delta_deg"] = float(
            np.rad2deg((base_rot[k].inv() * rot[k]).magnitude())
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--fixture",
        type=Path,
        required=True,
        help="MS3 fixture readback with link-local collision boxes",
    )
    args = parser.parse_args()
    fixture = json.loads(args.fixture.read_text())
    results = {
        mode: summarize(args.directory, mode, fixture) for mode in ("steady", "moving")
    }
    output = json.dumps(results, indent=2, allow_nan=False)
    (args.directory / "summary.json").write_text(output + "\n")
    print(output)


if __name__ == "__main__":
    main()
