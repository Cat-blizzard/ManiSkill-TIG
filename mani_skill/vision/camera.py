"""Calibrated cameras with OpenCV pixel centres and explicit optical frame changes."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .scene import Vec3

Matrix = NDArray[np.float64]
_FLIP = np.diag([1.0, -1.0, -1.0, 1.0])


def rigid(value: ArrayLike) -> Matrix:
    """Validate and own a homogeneous transform from child to parent coordinates."""
    t = np.array(value, dtype=np.float64, copy=True)
    if (
        t.shape != (4, 4)
        or not np.isfinite(t).all()
        or not np.allclose(t[3], [0, 0, 0, 1], atol=1e-7, rtol=0)
        or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=2e-6, rtol=0)
        or np.linalg.det(t[:3, :3]) < 0
    ):
        raise ValueError(
            "expected a finite right-handed rigid transform of shape (4, 4)"
        )
    t.setflags(write=False)
    return t


def change_optical_frame(camera_to_parent: ArrayLike) -> Matrix:
    """Switch a camera-to-parent pose between CV (+z, y down) and GL (-z, y up)."""
    return rigid(camera_to_parent) @ _FLIP


def look_at(eye: Vec3, target: Vec3, up: Vec3 = (0, 0, 1)) -> Matrix:
    """Construct an OpenCV camera-to-parent pose with the optical axis through target."""
    origin = np.asarray(eye, dtype=np.float64)
    forward = np.asarray(target, dtype=np.float64) - origin
    right = np.cross(forward, np.asarray(up, dtype=np.float64))
    if np.linalg.norm(forward) < 1e-12 or np.linalg.norm(right) < 1e-12:
        raise ValueError("use distinct eye and target and a non-parallel up vector")
    forward /= np.linalg.norm(forward)
    right /= np.linalg.norm(right)
    pose = np.eye(4)
    pose[:3] = np.column_stack((right, np.cross(forward, right), forward, origin))
    return rigid(pose)


class Lens(Protocol):
    """Map undistorted normalized xy coordinates to and from a calibrated lens."""

    def distort(self, xy: Matrix) -> Matrix:
        """Apply forward distortion to (..., 2) normalized coordinates."""
        ...

    def undistort(self, xy: Matrix) -> Matrix:
        """Invert distortion at (..., 2) sample positions."""
        ...


@dataclass(frozen=True, slots=True)
class BrownConrady:
    """OpenCV's five-parameter model for mild radial and tangential distortion."""

    k1: float = 0.0
    k2: float = 0.0
    p1: float = 0.0
    p2: float = 0.0
    k3: float = 0.0

    def __post_init__(self) -> None:
        """Reject nonfinite calibration coefficients."""
        if not all(map(math.isfinite, (self.k1, self.k2, self.p1, self.p2, self.k3))):
            raise ValueError("distortion coefficients must be finite")

    def distort(self, xy: Matrix) -> Matrix:
        """Apply radial gain and the two decentering terms."""
        x, y = xy[..., 0], xy[..., 1]
        r2 = x * x + y * y
        gain = 1 + r2 * (self.k1 + r2 * (self.k2 + r2 * self.k3))
        return np.stack(
            (
                x * gain + 2 * self.p1 * x * y + self.p2 * (r2 + 2 * x * x),
                y * gain + 2 * self.p2 * x * y + self.p1 * (r2 + 2 * y * y),
            ),
            axis=-1,
        )

    def undistort(self, xy: Matrix) -> Matrix:
        """Solve by fixed-point iteration and reject non-converging calibrations."""
        estimate = xy.copy()
        with np.errstate(invalid="ignore", over="ignore"):
            for _ in range(40):
                error = xy - self.distort(estimate)
                if np.max(np.abs(error), initial=0.0) < 1e-12:
                    return estimate
                estimate += error
        raise ValueError("lens inversion did not converge over these rays")


@dataclass(frozen=True, slots=True)
class Intrinsics:
    """Pinhole calibration in pixels with an optional non-linear lens and z range in metres."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    near: float = 0.01
    far: float = 10.0
    lens: Lens | None = None

    def __post_init__(self) -> None:
        """Enforce a finite calibration with a forward depth interval."""
        if any(type(n) is not int or n < 1 for n in (self.width, self.height)):
            raise ValueError("image dimensions must be positive integers")
        if (
            not all(
                map(
                    math.isfinite,
                    (self.fx, self.fy, self.cx, self.cy, self.near, self.far),
                )
            )
            or min(self.fx, self.fy) <= 0
            or not 0 < self.near < self.far
        ):
            raise ValueError(
                "expected finite intrinsics, positive focal lengths and 0 < near < far"
            )

    @classmethod
    def from_fov(
        cls,
        width: int,
        height: int,
        fov_y: float,
        *,
        near: float = 0.01,
        far: float = 10.0,
    ) -> Intrinsics:
        """Use square pixels and vertical field of view in radians, measured edge to edge."""
        if not 0 < fov_y < math.pi:
            raise ValueError("fov_y must be in (0, pi) radians")
        focal = 0.5 * height / math.tan(0.5 * fov_y)
        return cls(
            width, height, focal, focal, (width - 1) / 2, (height - 1) / 2, near, far
        )

    @property
    def matrix(self) -> Matrix:
        """Return K for (u, v) pixel coordinates with the top-left centre at (0, 0)."""
        return np.array(
            [[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1]], np.float64
        )

    @property
    def projection_gl(self) -> Matrix:
        """Return a column-vector GL projection to NDC in [-1, 1], including half pixels."""
        if self.lens is not None:
            raise ValueError(
                "a non-linear lens cannot be represented by a projection matrix"
            )
        w, h, n, f = self.width, self.height, self.near, self.far
        return np.array(
            [
                [2 * self.fx / w, 0, 1 - (2 * self.cx + 1) / w, 0],
                [0, 2 * self.fy / h, (2 * self.cy + 1) / h - 1, 0],
                [0, 0, -(f + n) / (f - n), -2 * f * n / (f - n)],
                [0, 0, -1, 0],
            ],
            np.float64,
        )

    def project(
        self, world: ArrayLike, camera_to_world: ArrayLike
    ) -> tuple[Matrix, Matrix]:
        """Project (..., 3) world points to continuous pixels and positive axial metres.

        Points outside the image or configured depth range still project. Reject
        points on or behind the optical plane.
        """
        pose = rigid(camera_to_world)
        points = np.asarray(world, dtype=np.float64)
        if points.shape[-1:] != (3,) or not np.isfinite(points).all():
            raise ValueError("expected finite (..., 3) world points")
        cv = (points - pose[:3, 3]) @ pose[:3, :3]
        z = cv[..., 2]
        if np.any(z <= 0):
            raise ValueError("projection requires positive camera depth")
        xy = cv[..., :2] / cv[..., 2:3]
        if self.lens is not None:
            xy = self.lens.distort(xy)
            if xy.shape != cv[..., :2].shape or not np.isfinite(xy).all():
                raise ValueError("lens returned invalid projected coordinates")
        return xy * (self.fx, self.fy) + (self.cx, self.cy), np.asarray(z)

    def rays(self, pixels: ArrayLike | None = None) -> Matrix:
        """Return CV directions with z=1 for continuous pixels or the complete H×W grid."""
        if pixels is None:
            y, x = np.indices((self.height, self.width), dtype=np.float64)
            pixels = np.stack((x, y), axis=-1)
        uv = np.asarray(pixels, dtype=np.float64)
        if uv.shape[-1:] != (2,) or not np.isfinite(uv).all():
            raise ValueError("expected finite (..., 2) pixel coordinates")
        xy = (uv - (self.cx, self.cy)) / (self.fx, self.fy)
        if self.lens is not None:
            xy = self.lens.undistort(xy)
        if xy.shape != uv.shape or not np.isfinite(xy).all():
            raise ValueError("lens returned invalid directions")
        return np.concatenate((xy, np.ones_like(xy[..., :1])), axis=-1)

    def unproject(
        self, pixels: ArrayLike, z: ArrayLike, camera_to_world: ArrayLike
    ) -> Matrix:
        """Lift (..., 2) pixels with scalar or (...) positive axial depths to world points."""
        depth = np.asarray(z, dtype=np.float64)
        if not np.isfinite(depth).all() or np.any(depth <= 0):
            raise ValueError("unprojection requires positive finite camera depth")
        pose = rigid(camera_to_world)
        rays = self.rays(pixels)
        depth = np.broadcast_to(depth, rays.shape[:-1])
        return (rays * depth[..., None]) @ pose[:3, :3].T + pose[:3, 3]


@dataclass(frozen=True, slots=True, eq=False)
class Camera:
    """A fixed or mounted camera. Its local transform maps optical CV to the parent."""

    name: str
    intrinsics: Intrinsics
    pose: Matrix
    mount: str | None = None

    def __post_init__(self) -> None:
        """Own the local calibration and require non-empty identifiers."""
        if not self.name or self.mount == "":
            raise ValueError("camera and mount names must be non-empty")
        object.__setattr__(self, "pose", rigid(self.pose))

    def world_pose(self, parent_to_world: ArrayLike | None = None) -> Matrix:
        """Compose the calibrated pose with one body's live world transform."""
        if self.mount is None:
            if parent_to_world is not None:
                raise ValueError("fixed camera does not take a parent transform")
            return self.pose
        if parent_to_world is None:
            raise ValueError(f"missing parent transform for {self.mount!r}")
        return rigid(parent_to_world) @ self.pose
