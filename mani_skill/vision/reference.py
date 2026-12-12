"""Trace opaque primitives in NumPy as an independent CPU geometry reference."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .camera import Camera, Matrix
from .output import CHANNELS, CameraFrame, Channel, select_names, validate_request
from .scene import Scene, SceneFrame, Visual, host_poses


def _quadratic_entry(origin: Matrix, direction: Matrix, radius: float) -> Matrix:
    """Solve a sphere (three coordinates) or an infinite cylinder (two coordinates)."""
    a = np.sum(direction**2, axis=-1)
    b = direction @ origin
    c = origin @ origin - radius**2
    discriminant = b * b - a * c
    z = (-b - np.sqrt(np.maximum(discriminant, 0))) / np.where(a > 1e-28, a, 1)
    return np.where((a > 1e-28) & (discriminant >= 0) & (z > 0), z, np.inf)


def _round_solid(item: Visual, origin: Matrix, direction: Matrix) -> Matrix:
    """Intersect the radial wall and either circular end faces or spherical caps."""
    radius, half, _ = item.scale
    wall = _quadratic_entry(origin[:2], direction[..., :2], radius)
    dz = direction[..., 2]
    z_at_wall = origin[2] + dz * np.where(np.isfinite(wall), wall, 0)
    entry = np.where(np.abs(z_at_wall) <= half, wall, np.inf)
    for sign in (-1, 1):
        if item.kind == "capsule":
            sphere = _quadratic_entry(origin - (0, 0, sign * half), direction, radius)
            entry = np.minimum(entry, sphere)
        else:
            face = (sign * half - origin[2]) / np.where(np.abs(dz) > 1e-14, dz, 1)
            xy = origin[:2] + direction[..., :2] * face[..., None]
            inside = xy[..., 0] * xy[..., 0] + xy[..., 1] * xy[..., 1] <= radius**2
            hit = inside & (face > 0) & (dz * sign < -1e-14)
            entry = np.minimum(entry, np.where(hit, face, np.inf))
    return entry


def _hit(item: Visual, pose: Matrix, eye: Matrix, rays: Matrix) -> Matrix:
    """Solve first intersections in object space using unnormalized camera rays."""
    origin = (eye - pose[:3, 3]) @ pose[:3, :3]
    direction = rays @ pose[:3, :3]
    size = np.array(item.scale, np.float64)
    if item.kind == "box":
        parallel = np.abs(direction) < 1e-14
        safe = np.where(parallel, 1, direction)
        a, b = (-size - origin) / safe, (size - origin) / safe
        entry = np.max(np.where(parallel, -np.inf, np.minimum(a, b)), axis=-1)
        exit_z = np.min(np.where(parallel, np.inf, np.maximum(a, b)), axis=-1)
        outside = np.any(parallel & (np.abs(origin) > size), axis=-1)
        return np.where((entry <= exit_z) & (entry > 0) & ~outside, entry, np.inf)
    if item.kind == "sphere":
        return _quadratic_entry(origin, direction, item.scale[0])
    if item.kind in ("cylinder", "capsule"):
        return _round_solid(item, origin, direction)
    dz = direction[..., 2]
    z = -origin[2] / np.where(np.abs(dz) < 1e-14, 1, dz)
    xy = origin[:2] + direction[..., :2] * z[..., None]
    in_bounds = np.all((size[:2] == 0) | (2 * np.abs(xy) <= size[:2]), axis=-1)
    return np.where((dz < -1e-14) & (z > 0) & in_bounds, z, np.inf)


class ReferenceRenderer:
    """Slow CPU oracle for the front surfaces of opaque analytic primitives.

    Uses one world at a time, allocates new NumPy outputs even when copy=False,
    and rejects unsupported shapes before producing a partial view.
    """

    def __init__(
        self,
        scene: Scene,
        cameras: Sequence[Camera],
        *,
        channels: Sequence[Channel] = CHANNELS,
    ) -> None:
        """Check primitive coverage, devices and unambiguous mounts."""
        validate_request(cameras, channels)
        if scene.surfaces:
            raise NotImplementedError(
                "reference renderer does not handle dynamic surfaces"
            )
        for visual in scene.visuals:
            if visual.kind not in ("box", "sphere", "plane", "cylinder", "capsule"):
                raise NotImplementedError(
                    f"reference renderer does not handle {visual.kind}"
                )
        self.scene = scene
        self._cameras = {cam.name: cam for cam in cameras}
        self._channels = tuple(channels)
        self._mounts = {cam.name: scene.mounts(cam.mount) for cam in cameras}
        self._closed = False

    def _render(
        self, camera: Camera, bodies: Matrix, shapes: Matrix, time: float
    ) -> CameraFrame:
        """Solve each world's visibility independently and choose the nearest surface."""
        cal = camera.intrinsics
        dims = (self.scene.worlds, cal.height, cal.width)
        poses = np.zeros((self.scene.worlds, 4, 4), np.float64)
        rgb = np.zeros((*dims, 3), np.uint8)
        depth = np.zeros((*dims, 1), np.float32)
        ids = np.zeros((*dims, 1), np.int32)
        cloud = np.zeros((*dims, 3), np.float32)
        labels = self.scene.labels
        directions = cal.rays()
        for w, parent in enumerate(self._mounts[camera.name]):
            pose = camera.world_pose(bodies[parent] if parent >= 0 else None)
            poses[w] = pose
            rays = directions @ pose[:3, :3].T
            origin = pose[:3, 3]
            z = np.full(dims[1:], np.inf)
            for item in self.scene.visuals:
                if item.world not in (w, -1):
                    continue
                transform = shapes[item.pose_index]
                if item.parent >= 0:
                    transform = bodies[item.parent] @ transform
                hit = _hit(item, transform, origin, rays)
                nearer = hit < z
                ids[w, nearer, 0] = labels[item.name]
                rgb[w, nearer] = np.rint(np.clip(item.color, 0, 1) * 255).astype(
                    np.uint8
                )
                z = np.minimum(z, hit)
            valid = (z >= cal.near) & (z <= cal.far)
            depth[w, valid, 0] = z[valid]
            cloud[w, valid] = origin + z[valid, None] * rays[valid]
            rgb[w, ~valid] = 0
            ids[w, ~valid] = 0
        outputs: dict[Channel, NDArray[Any]] = {
            "rgb": rgb,
            "depth": depth,
            "segmentation": ids,
            "pointcloud": cloud,
        }
        return CameraFrame(camera, time, poses, {k: outputs[k] for k in self._channels})

    def capture(
        self,
        frame: SceneFrame,
        *,
        copy: bool = True,
        names: Sequence[str] | None = None,
    ) -> dict[str, CameraFrame]:
        """Return owned host arrays. CUDA sources require a download of the poses."""
        if self._closed:
            raise RuntimeError("renderer is closed")
        if frame.scene is not self.scene:
            raise ValueError("frame belongs to a different scene")
        selected = select_names(self._cameras, names)
        bodies, shapes = host_poses(frame.body_poses), host_poses(frame.shape_poses)
        return {
            key: self._render(self._cameras[key], bodies, shapes, frame.time)
            for key in selected
        }

    def close(self) -> None:
        """Release camera bindings and prevent further use."""
        self._closed = True
        self._cameras.clear()
        self._mounts.clear()
