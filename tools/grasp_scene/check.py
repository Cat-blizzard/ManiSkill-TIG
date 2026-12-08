"""Check model readbacks and the settled cube pose across the three headless runs."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def close(label, actual, expected, tolerance):
    actual = np.asarray(actual, dtype=float)
    expected = np.asarray(expected, dtype=float)
    if actual.shape != expected.shape or not np.allclose(
        actual, expected, rtol=0.0, atol=tolerance
    ):
        raise ValueError(
            f"{label}: measured {actual}, expected {expected} ± {tolerance}"
        )


def check_pose(label, actual, expected, position_tol, angle_tol):
    close(f"{label} xyz (m)", actual[:3], expected[:3], position_tol)
    close(f"{label} quaternion norm", np.linalg.norm(actual[3:]), 1.0, 1e-5)
    rotation = Rotation.from_quat(expected[3:]).inv() * Rotation.from_quat(actual[3:])
    close(f"{label} rotation difference (rad)", rotation.magnitude(), 0, angle_tol)


def cube_in_tcp(snapshot):
    cube = np.array(snapshot["cube_pose"])
    tcp = np.array(snapshot["tcp_pose"])
    inverse = Rotation.from_quat(tcp[3:]).inv()
    return [
        *inverse.apply(cube[:3] - tcp[:3]),
        *(inverse * Rotation.from_quat(cube[3:])).as_quat(),
    ]


def check_run(label, run, scene, armature):
    engine = "ms3_physx_cpu" if label == "ms3" else "MS4 Newton MJWarp CPU"
    if run["backend"] != engine:
        raise ValueError(f"{label}: expected {engine}, measured {run['backend']}")
    half = scene["cube_half_size_m"]
    mass = scene["cube_density_kg_m3"] * (2 * half) ** 3
    expected = {
        "cube_half_size_m": [half] * 3,
        "cube_mass_kg": mass,
        "table_half_size_m": scene["table_half_size_m"],
        "table_center_xyz_m": scene["table_center_xyz_m"],
        "robot_base_xyz_m": scene["robot_base_xyz_m"],
        "cube_friction": scene["surface_friction"],
        "table_friction": scene["surface_friction"],
        "table_restitution": scene["restitution"],
        "cube_restitution": scene["restitution"],
        "finger_frictions": [scene["finger_friction"]] * 2,
        "finger_armatures": [armature] * 2,
        "physics_hz": scene["physics_hz"],
        "control_hz": scene["control_hz"],
        "gravity_m_s2": scene["gravity_m_s2"],
        "settle_steps": scene["settle_steps"],
    }
    for key, value in expected.items():
        close(f"{label}/{key}", run[key], value, 1e-5)
    for side, shapes in run["finger_shapes"].items():
        for i, shape in enumerate(shapes):
            material_keys = (
                ("static_friction", "dynamic_friction")
                if label == "ms3"
                else ("friction",)
            )
            for key in material_keys:
                close(
                    f"{label}/{side}/{i}/{key}",
                    shape[key],
                    scene["finger_friction"],
                    1e-6,
                )
            close(
                f"{label}/{side}/{i}/restitution",
                shape["restitution"],
                scene["restitution"],
                1e-6,
            )
    identity = [0, 0, 0, 1]
    for name, xyz in (
        ("table", "table_center_xyz_m"),
        ("robot_base", "robot_base_xyz_m"),
    ):
        check_pose(
            f"{label}/{name}", run[name + "_pose"], scene[xyz] + identity, 1e-5, 1e-5
        )
    initial, settled = run["initial"], run["settled"]
    spawn = scene["cube_spawn_xyz_m"]
    check_pose(f"{label}/spawn", initial["cube_pose"], spawn + identity, 1e-5, 1e-5)
    check_pose(
        f"{label}/start TCP",
        initial["tcp_pose"],
        scene["expected_tcp_pose_xyzw"],
        1e-4,
        1e-3,
    )
    close(f"{label}/start joints", initial["qpos"], scene["initial_qpos"], 1e-5)
    # Test rest on the tabletop, including lateral drift, tilt and final speeds.
    support_z = scene["table_center_xyz_m"][2] + scene["table_half_size_m"][2]
    check_pose(
        f"{label}/resting cube",
        settled["cube_pose"],
        [*spawn[:2], support_z + half, *identity],
        5e-4,
        0.01,
    )
    close(
        f"{label}/linear speed (m/s)",
        np.linalg.norm(settled["cube_linear_velocity_m_s"]),
        0,
        1e-3,
    )
    close(
        f"{label}/angular speed (rad/s)",
        np.linalg.norm(settled["cube_angular_velocity_rad_s"]),
        0,
        0.01,
    )
    close(f"{label}/held joints", settled["qpos"], scene["initial_qpos"], 1e-3)
    check_pose(
        f"{label}/held TCP",
        settled["tcp_pose"],
        scene["expected_tcp_pose_xyzw"],
        5e-4,
        0.005,
    )


def compare_fingers(reference, candidate):
    for side in ("left", "right"):
        # Shapes come from two independent engine APIs; the four centres have distinct z.
        boxes = sorted(reference[side], key=lambda s: s["pose"][2])
        other = sorted(candidate[side], key=lambda s: s["pose"][2])
        if len(boxes) != 4 or len(other) != 4:
            raise ValueError(f"{side} finger: expected four collision boxes per engine")
        for i, (box, actual) in enumerate(zip(boxes, other, strict=True)):
            close(
                f"{side}/{i}/half extents",
                actual["half_size_m"],
                box["half_size_m"],
                1e-6,
            )
            check_pose(
                f"{side}/{i}/local pose", actual["pose"], box["pose"], 1e-6, 1e-5
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "results",
        type=Path,
        help="Directory containing ms3.json, ms4.json and ms4-armature.json",
    )
    args = parser.parse_args()
    scene = json.loads(Path(__file__).with_name("scene.json").read_text())
    reference = None
    for label, armature in (("ms3", 0), ("ms4", 0), ("ms4-armature", 0.1)):
        run = json.loads((args.results / f"{label}.json").read_text())
        check_run(label, run, scene, armature)
        relative = cube_in_tcp(run["settled"])
        if reference is None:
            reference = run
        else:
            compare_fingers(reference["finger_shapes"], run["finger_shapes"])
            check_pose(
                f"{label}/settled cube in TCP vs MS3",
                relative,
                cube_in_tcp(reference["settled"]),
                5e-4,
                0.01,
            )
        print(
            f"{label}: cube z = {run['settled']['cube_pose'][2] * 1000:.3f} mm; "
            f"cube centre in TCP (mm) = {np.round(np.array(relative[:3]) * 1000, 4)}"
        )
    print("All three initial and settled scenes agree within the specified tolerances.")


if __name__ == "__main__":
    main()
