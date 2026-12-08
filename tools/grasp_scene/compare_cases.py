"""Audit the Newton 0/0.1 pairs and their MS3 controls against measured case inputs."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from compare_replays import metrics, read_trace
from grasp_cases import CASES, case_digest, case_spec
from scipy.spatial.transform import Rotation


def case_rows(directory, case, mode, plan, digest, fixture):
    spec = case_spec(case)
    frames, near_indices, rows = {}, [], {}
    for backend, armature in (("ms3", 0.0), ("ms4", 0.0), ("ms4a", 0.1)):
        trace = read_trace(
            directory / case / f"{backend}-{mode}.npz", plan, backend, digest, armature
        )
        if str(trace["case"].item()) != case or str(
            trace["case_sha256"].item()
        ) != case_digest(case):
            raise ValueError(f"Case signature mismatch: {case}/{mode}/{backend}")
        mass = float(trace["cube_mass_kg"].item())
        np.testing.assert_allclose(mass * 1000, CASES[case][2], rtol=1e-5)
        spawn = trace["initial_cube_pose"]
        np.testing.assert_allclose(spawn[:3], spec["cube_spawn_xyz_m"], atol=1e-6)
        rotation = Rotation.from_euler("z", spec["cube_yaw_deg"], degrees=True)
        np.testing.assert_allclose(
            (rotation.inv() * Rotation.from_quat(spawn[3:])).magnitude(), 0, atol=1e-5
        )
        values, near, pos, rot = metrics(trace, plan["phase"], fixture)
        frames[backend] = (pos, rot)
        near_indices.append(near)
        end_xy = values.pop("final_xy_mm")
        values["final_x_mm"], values["final_y_mm"] = end_xy
        rows[backend] = dict(
            case=case,
            mode=mode,
            backend=backend,
            cube_mass_g=1000 * mass,
            yaw_deg=spec["cube_yaw_deg"],
            offset_y_mm=CASES[case][0],
            **values,
        )

    # For a miss use the start of closure as all three stay away from the cube.
    ref_idx = (
        min(near_indices) - 1
        if case != "miss"
        else np.flatnonzero(plan["phase"] == "close")[0]
    )
    if ref_idx < 0:
        raise ValueError(f"{case}: already touching at the first state")
    base, ref_rot = frames["ms3"]
    for backend, (pos, rot) in frames.items():
        rows[backend]["approach_time_s"] = ref_idx / int(plan["control_hz"])
        rows[backend]["approach_delta_mm"] = float(
            np.linalg.norm(pos[ref_idx] - base[ref_idx]) * 1000
        )
        rows[backend]["approach_delta_deg"] = float(
            np.rad2deg((ref_rot[ref_idx].inv() * rot[ref_idx]).magnitude())
        )
    return rows


def summarize(directory, plans_dir, fixture):
    rows, pairs = [], []
    for mode in ("steady", "moving"):
        plan_path = plans_dir / f"{mode}.npz"
        digest = hashlib.sha256(plan_path.read_bytes()).hexdigest()
        with np.load(plan_path, allow_pickle=False) as plan:
            for case in CASES:
                runs = case_rows(directory, case, mode, plan, digest, fixture)
                rows.extend(runs.values())
                pairs.append((runs["ms4"], runs["ms4a"]))
    with (directory / "measurements.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    positive = [(a, b) for a, b in pairs if a["case"] != "miss"]
    result = {
        "positive_pairs": len(positive),
        "total_runs": len(rows),
        "per_backend": {},
        "paired_change": {},
        "flags": [],
    }
    for name in ("ms3", "ms4", "ms4a"):
        valid = [r for r in rows if r["case"] != "miss" and r["backend"] == name]
        misses = [r for r in rows if r["case"] == "miss" and r["backend"] == name]
        stats = {
            "carried_and_released": sum(
                r["carried"] and r["released_on_table"] for r in valid
            ),
            "positive_cases": len(valid),
            "miss_false_lifts": sum(r["carried"] for r in misses),
            "miss_peak_cube_lift_mm": max(r["peak_cube_lift_mm"] for r in misses),
            "max_approach_delta_mm": max(r["approach_delta_mm"] for r in valid),
        }
        for k in (
            "closing_pad_overlap_mm",
            "hold_peak_pad_overlap_mm",
            "carry_relative_drift_mm",
            "carry_relative_rotation_deg",
            "closing_cube_shift_mm",
            "end_offset_from_release_tcp_xy_mm",
        ):
            vals = [r[k] for r in valid]
            stats[k] = {
                "median": float(np.median(vals)),
                "min": min(vals),
                "max": max(vals),
            }
        result["per_backend"][name] = stats
    for key in (
        "closing_pad_overlap_mm",
        "hold_peak_pad_overlap_mm",
        "carry_relative_drift_mm",
        "closing_cube_shift_mm",
        "end_offset_from_release_tcp_xy_mm",
    ):
        diffs = [b[key] - a[key] for a, b in positive]
        result["paired_change"][key] = {
            "lower_count": sum(x < 0 for x in diffs),
            "median_delta": float(np.median(diffs)),
            "min_delta": min(diffs),
            "max_delta": max(diffs),
        }
    for a, b in positive:
        for k in (
            "closing_cube_shift_mm",
            "carry_relative_drift_mm",
            "end_offset_from_release_tcp_xy_mm",
        ):
            if b[k] > a[k] + 1:
                result["flags"].append(
                    dict(
                        case=b["case"],
                        mode=b["mode"],
                        metric=k,
                        baseline=a[k],
                        candidate=b[k],
                    )
                )
        if (a["carried"] and a["released_on_table"]) and not (
            b["carried"] and b["released_on_table"]
        ):
            result["flags"].append(
                dict(case=b["case"], mode=b["mode"], metric="lost_success")
            )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--plans", type=Path, required=True)
    parser.add_argument("--fixture", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.directory, args.plans, json.loads(args.fixture.read_text()))
    output = json.dumps(result, indent=2, allow_nan=False)
    (args.directory / "decision.json").write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
