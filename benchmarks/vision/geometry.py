"""Measure metric errors on visible PickCube faces using the public cube and hand poses."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation  # pyright: ignore[reportMissingTypeStubs]

from mani_skill.envs import make
from mani_skill.vision import CameraFrame
from mani_skill.vision.newton_source import NewtonSource
from mani_skill.vision.pick_cube import pick_cube_cameras
from mani_skill.vision.rendering import Backend, make_renderer


def _pose(xyzw: NDArray[Any]) -> NDArray[np.float64]:
    """Lift a public MS4 pose row into a homogeneous rigid transform."""
    result = np.eye(4)
    result[:3, :3] = Rotation.from_quat(xyzw[3:].astype(np.float64)).as_matrix()
    result[:3, 3] = xyzw[:3]
    return result


def measure(
    env: Any,
    sample: CameraFrame,
    cube_label: int,
) -> dict[str, Any]:
    """Compare each segmented interior ray to the actual oriented cube, without the renderer.

    Exclude a one-pixel silhouette band. Other shapes may occlude the cube,
    so the synthetic scenes check complete coverage separately. No physics
    observation or solver buffers are mutated.
    """
    camera = sample.camera
    k = camera.intrinsics
    if k.lens is not None:
        raise ValueError(
            "this independent reference expects linear pinhole calibration"
        )
    images = sample.numpy()
    params = sample.parameters()
    world_poses = np.linalg.inv(params["extrinsic_cv"])
    local = sample.camera_points_numpy()
    cube = env.cube.pose.numpy()
    hands = env.agent.robot.find_link_by_name("panda_hand").pose.numpy()
    errors: list[NDArray[np.float64]] = []
    counts: list[int] = []
    transform_error = 0.0
    for w, row in enumerate(cube):
        pose = _pose(hands[w]) @ camera.pose if camera.mount else camera.pose
        expected_gl = pose @ np.diag([1, -1, -1, 1])
        np.testing.assert_allclose(
            params["cam2world_gl"][w], expected_gl, atol=2e-6, rtol=0
        )
        transform_error = max(
            transform_error, float(np.abs(pose - world_poses[w]).max())
        )
        box = _pose(row)
        mask = images["segmentation"][w, :, :, 0] == cube_label
        inside = mask.copy()
        for axis in (0, 1):
            for shift in (-1, 1):
                inside &= np.roll(mask, shift, axis)
        inside[[0, -1], :] = False
        inside[:, [0, -1]] = False
        y, x = np.nonzero(inside)
        counts.append(len(x))
        if not len(x):
            continue
        ray = np.column_stack(((x - k.cx) / k.fx, (y - k.cy) / k.fy, np.ones(len(x))))
        world_dir = ray @ pose[:3, :3].T
        box_dir = world_dir @ box[:3, :3]
        origin = (pose[:3, 3] - box[:3, 3]) @ box[:3, :3]
        half = float(env.cube_half_size)
        with np.errstate(divide="ignore"):
            a, b = (-half - origin) / box_dir, (half - origin) / box_dir
        hit = np.min(np.maximum(a, b), axis=-1)
        z = np.max(np.minimum(a, b), axis=-1)
        if not np.all((z <= hit) & (z > 0)):
            raise AssertionError(
                "segmented interior contains rays that miss the actual cube"
            )
        expected_xyz = pose[:3, 3] + world_dir * z[:, None]
        de = np.abs(images["depth"][w, y, x, 0] - z)
        points = images["pointcloud"][w, y, x]
        delta_xyz = np.asarray(points - expected_xyz, dtype=np.float64)
        pe = np.linalg.norm(delta_xyz, axis=-1)
        cv = np.asarray((points - pose[:3, 3]) @ pose[:3, :3], dtype=np.float64)
        projected = cv[:, :2] / cv[:, 2:] * [k.fx, k.fy] + [k.cx, k.cy]
        uv = np.max(np.abs(projected - np.column_stack((x, y))), axis=-1)
        delta_cv = np.asarray(local[w, y, x] - ray * z[:, None], dtype=np.float64)
        ce = np.linalg.norm(delta_cv, axis=-1)
        errors.append(np.column_stack((de, pe, uv, ce)))
    if not errors:
        raise AssertionError(f"no visible cube interior in {camera.name}")
    residuals = np.concatenate(errors, axis=0)
    limits = np.array([1e-4, 2e-4, 1e-3, 2e-4])
    maxima = np.max(residuals, axis=0)
    if not np.all(maxima < limits) or transform_error >= 2e-6:
        raise AssertionError(
            f"{camera.name} geometry outside gates: {maxima}, {transform_error}"
        )
    return {
        "interior_pixels_per_world": counts,
        "max_pose_matrix_difference": transform_error,
        **{
            name: {"mean": float(col.mean()), "max": float(col.max())}
            for name, col in zip(
                ("axial_depth_m", "world_xyz_m", "reprojection_px", "camera_xyz_m"),
                residuals.T,
                strict=True,
            )
        },
    }


def run(
    physics: str, device: str, width: int, height: int, renderer: Backend = "newton"
) -> dict[str, Any]:
    """Probe static and moving camera batches at reset and after commanded motion."""
    env = make(
        "PickCube-v1",
        num_envs=3,
        physics_backend=physics,
        control_mode="pd_joint_delta_pos",
    )
    try:
        env.reset(seed=42)
        source = NewtonSource(env)
        result: dict[str, Any] = {
            "physics": physics,
            "renderer": renderer,
            "render": device,
            "seed": 42,
            "width": width,
            "height": height,
        }
        with make_renderer(
            source.scene,
            pick_cube_cameras(width, height),
            device=device,
            renderer=renderer,
        ) as rig:
            for step in range(4):
                if step:
                    env.step(np.full((3, 8), 0.55, dtype=np.float32))
                if step in (0, 3):
                    samples = rig.capture(source.read(), copy=False)
                    result[f"step_{step}"] = {
                        name: measure(env, sample, source.scene.labels["cube"])
                        for name, sample in samples.items()
                    }
        return result
    finally:
        env.close()


def main() -> None:
    """Write a machine-readable geometry report outside the source tree."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--renderer", choices=("newton", "osmesa"), default="newton")
    parser.add_argument("--physics", default="newton.mj_warp:cpu")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=240)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.physics, args.device, args.width, args.height, args.renderer)
    text = json.dumps(report, indent=2, allow_nan=False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text + "\n", encoding="utf8")
    print(text)


if __name__ == "__main__":
    main()
