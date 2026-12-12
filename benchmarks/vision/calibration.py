"""Independent projected panels, first-hit range gates and per-pose PickCube errors."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import warp as wp
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation  # pyright: ignore[reportMissingTypeStubs]

from benchmarks.vision.geometry import run as cube_errors
from mani_skill.vision import Camera, Intrinsics, Scene, SceneFrame
from mani_skill.vision.rendering import Backend, make_renderer
from mani_skill.vision.scene import Body, Mesh, Visual

_warp: Any = wp
_K = Intrinsics(127, 94, 105.25, 99.5, 60.25, 48.375, 0.25, 1.8)


@dataclass(frozen=True)
class Panel:
    """Desired continuous pixel rectangle and axial position in metres."""

    name: str
    left: float
    top: float
    right: float
    bottom: float
    z: float


# Subpixel boundaries deliberately miss pixel centres. The foreground occludes
# the back panel. A near-invalid foreground must block the valid panel behind it.
_PANELS = (
    Panel("far_out", -1, -1, 62.5, 95, 1.82),
    Panel("back", 6.25, 5.75, 119.75, 87.25, 1.78),
    Panel("front", 20.65, 15.20, 68.65, 67.30, 0.73),
    Panel("near_in", 82.65, 69.25, 99.25, 82.25, 0.251),
    Panel("near_out", 34.25, 49.75, 80.65, 72.25, 0.249),
)


def _panels(device: str) -> tuple[SceneFrame, Camera, NDArray[np.float64]]:
    """Place independent world-space triangles and a translated parent in each world."""
    offsets = np.array([[0, 0, 0], [2.75, -1.5, 0.625], [-3.5, 2.0, 1.25]])
    rotations = Rotation.from_euler(
        "xyz", [[0, 0, 0], [0, 0, 90], [15, -28, -55]], degrees=True
    )
    local = np.eye(4)
    local[:3, 3] = [0.03, -0.06, 0.08]
    camera = Camera("motion", _K, local, mount="rig")
    world = np.broadcast_to(np.eye(4), (len(offsets), 4, 4)).copy()
    world[:, :3, :3] = rotations.as_matrix()
    world[:, :3, 3] = offsets
    optical = world @ local
    quad = Mesh(
        np.array([[-1, -1, 0], [-1, 1, 0], [1, 1, 0], [1, -1, 0]], np.float32),
        np.array([0, 1, 2, 0, 2, 3], np.int32),
    )
    visuals: list[Visual] = []
    shape_rows: list[NDArray[np.float64]] = []
    quaternions = rotations.as_quat()
    for w, transform in enumerate(optical):
        for p in _PANELS:
            x = ((p.left + p.right) / 2 - _K.cx) * p.z / _K.fx
            y = ((p.top + p.bottom) / 2 - _K.cy) * p.z / _K.fy
            centre = transform @ [x, y, p.z, 1.0]
            scale = (
                (p.right - p.left) * p.z / (2 * _K.fx),
                (p.bottom - p.top) * p.z / (2 * _K.fy),
                1.0,
            )
            visuals.append(
                Visual(
                    w,
                    p.name,
                    "mesh",
                    scale,
                    (0.7, 0.5, 0.2),
                    len(shape_rows),
                    mesh=quad,
                )
            )
            shape_rows.append(np.concatenate([centre[:3], quaternions[w]]))
    bodies = tuple(Body(i, "rig") for i in range(len(offsets)))
    scene = Scene(len(bodies), bodies, tuple(visuals), len(shape_rows))

    def poses(rows: Any) -> Any:
        return _warp.array(
            np.asarray(rows, np.float32), dtype=wp.transformf, device=device
        )

    source = SceneFrame(
        scene, poses(np.column_stack((offsets, quaternions))), poses(shape_rows), 0
    )
    return source, camera, optical


def _max_norm(delta: NDArray[Any]) -> float:
    """Largest Euclidean residual among valid rays."""
    norms: NDArray[np.float64] = np.linalg.norm(np.asarray(delta, np.float64), axis=1)
    return float(norms.max())


def panel_errors(renderer: Backend = "newton", device: str = "cpu") -> dict[str, Any]:
    """Compute expected visibility directly in pixel space without calling a renderer."""
    frame, camera, transforms = _panels(device)
    cal = camera.intrinsics
    y, x = np.mgrid[: cal.height, : cal.width]
    z = np.full(x.shape, np.inf)
    ids = np.zeros_like(x, np.int32)
    occluded = np.zeros_like(x, np.bool_)
    for panel in _PANELS:
        mask = (
            (x > panel.left)
            & (x < panel.right)
            & (y > panel.top)
            & (y < panel.bottom)
            & (panel.z < z)
        )
        occluded |= mask & (z < cal.far)
        z[mask] = panel.z
        ids[mask] = frame.scene.labels[panel.name]
    valid = (z >= cal.near) & (z <= cal.far)
    ids[~valid] = 0
    rays = np.stack(
        ((x - cal.cx) / cal.fx, (y - cal.cy) / cal.fy, np.ones_like(x)), axis=-1
    )
    local = rays[valid] * z[valid, None]
    ranges = np.linalg.norm(local, axis=1)
    beyond = int(np.sum(ranges > cal.far))
    if not beyond or not np.any(occluded & ~valid):
        raise AssertionError("fixture lost its range or occlusion challenge")
    with make_renderer(frame.scene, [camera], device=device, renderer=renderer) as rig:
        sample = rig.capture(frame, copy=False)["motion"]
        images = sample.numpy()
        camera_points = sample.camera_points_numpy()
        params = sample.parameters()
    rows: list[dict[str, Any]] = []
    for i, pose in enumerate(transforms):
        actual = images["segmentation"][i, ..., 0]
        mismatch = int(np.count_nonzero(ids != actual))
        if mismatch:
            raise AssertionError(f"world {i} has {mismatch} unexpected labels")
        for key, pixels in images.items():
            if np.any(pixels[i][~valid] != 0):
                raise AssertionError(f"nonzero {key} in invalid region")
        if np.any(camera_points[i][~valid] != 0):
            raise AssertionError("invalid local points must be zero")
        np.testing.assert_array_equal(
            params["intrinsic_cv"][i],
            [[cal.fx, 0, cal.cx], [0, cal.fy, cal.cy], [0, 0, 1]],
        )
        expected = local @ pose[:3, :3].T + pose[:3, 3]
        points = images["pointcloud"][i][valid]
        cv = (points - pose[:3, 3]) @ pose[:3, :3]
        pixels = cv[:, :2] / cv[:, 2:] * [cal.fx, cal.fy] + [cal.cx, cal.cy]
        errors = {
            "axial_depth_m": float(
                np.max(np.abs(images["depth"][i, ..., 0][valid] - z[valid]))
            ),
            "world_xyz_m": _max_norm(points - expected),
            "camera_xyz_m": _max_norm(camera_points[i][valid] - local),
            "reprojection_px": float(
                np.max(np.abs(pixels - np.column_stack((x[valid], y[valid]))))
            ),
            "extrinsic_cv": float(
                np.max(np.abs(params["extrinsic_cv"][i] - np.linalg.inv(pose)))
            ),
            "cam2world_gl": float(
                np.max(
                    np.abs(params["cam2world_gl"][i] - pose @ np.diag([1, -1, -1, 1]))
                )
            ),
        }
        gates = (1e-4, 2e-4, 2e-4, 1e-3, 2e-6, 2e-6)
        if not all(v < limit for v, limit in zip(errors.values(), gates, strict=True)):
            raise AssertionError(f"world {i} fails calibration: {errors}")
        rows.append(
            {
                "world": i,
                "optical_pose": pose.tolist(),
                "label_mismatches": mismatch,
                "maximum": errors,
            }
        )
    return {
        "width": cal.width,
        "height": cal.height,
        "near_m": cal.near,
        "far_m": cal.far,
        "background_per_world": int(np.isinf(z).sum()),
        "beyond_far_per_world": int((np.isfinite(z) & (z > cal.far)).sum()),
        "worlds": rows,
        "valid_per_world": int(valid.sum()),
        "invalid_per_world": int((~valid).sum()),
        "occluded_per_world": int(occluded.sum()),
        "near_blocked_per_world": int((occluded & ~valid).sum()),
        "valid_range_beyond_far_per_world": beyond,
        "max_range_minus_depth_m": float(np.max(ranges - z[valid])),
        "max_offset_depth_delta_m": float(
            np.max(np.abs(images["depth"] - images["depth"][:1]))
        ),
    }


def main() -> None:
    """Export the same tests separately for each backend under evaluation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--renderer", choices=("newton", "osmesa"), default="newton")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result: dict[str, Any] = {
        "renderer": args.renderer,
        "device": args.device,
        "panels": panel_errors(args.renderer, args.device),
        "pickcube": {
            solver: cube_errors(
                f"newton.{solver}:{args.device}", args.device, 320, 240, args.renderer
            )
            for solver in ("mj_warp", "steel")
        },
    }
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x", encoding="utf8") as file:
        json.dump(result, file, indent=2, allow_nan=False)
        file.write("\n")
    print(f"Verified projected panels and both PickCube solvers in {args.out}")


if __name__ == "__main__":
    main()
