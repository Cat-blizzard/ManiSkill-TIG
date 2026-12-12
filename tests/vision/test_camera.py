"""Cross-check the camera equations against OpenCV, GL clip space and known points."""

import math

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation  # pyright: ignore[reportMissingTypeStubs]

from mani_skill.vision import (
    BrownConrady,
    Camera,
    Intrinsics,
    change_optical_frame,
    look_at,
)


def test_axes_pixel_centres_and_mounts() -> None:
    """Check a top-down camera, even dimensions and a rotated non-origin wrist."""
    cal = Intrinsics.from_fov(160, 120, math.pi / 2)
    pose = look_at((1, 2, 3), (1, 2, 2), (0, 1, 0))
    np.testing.assert_allclose(change_optical_frame(pose)[:3, :3], np.eye(3))
    np.testing.assert_array_equal(
        change_optical_frame(change_optical_frame(pose)), pose
    )
    fixed = Camera("top", cal, pose)
    uv, z = cal.project([[1, 2, 2], [1.5, 2, 2], [1, 1.5, 2]], fixed.world_pose())
    np.testing.assert_allclose(uv, [[79.5, 59.5], [109.5, 59.5], [79.5, 89.5]])
    np.testing.assert_array_equal(z, np.ones(3))
    parent = np.eye(4)
    parent[:3, :3] = Rotation.from_euler("z", 90, degrees=True).as_matrix()
    parent[:3, 3] = [0.4, 0.2, 0.1]
    wrist = Camera("hand", cal, pose, mount="panda/panda_hand")
    np.testing.assert_allclose(wrist.world_pose(parent)[:3, 3], [-1.6, 1.2, 3.1])
    with pytest.raises(ValueError, match="missing parent"):
        wrist.world_pose()
    with pytest.raises(ValueError, match="fixed"):
        fixed.world_pose(parent)


@pytest.mark.parametrize("distorted", [False, True])
def test_opencv_projection_and_round_trip(distorted: bool) -> None:
    """Exercise off-axis intrinsics, non-square pixels and nontrivial camera rotation."""
    coeffs = np.array(
        [-0.043, 0.007, -0.0012, 0.002, 0.00025] if distorted else [0.0] * 5
    )
    cal = Intrinsics(
        173,
        128,
        122.1,
        136.7,
        94.5,
        61,
        lens=BrownConrady(*coeffs) if distorted else None,
    )
    pose = look_at((0.5, -0.2, 0.9), (0, 0, 0.23))
    rng = np.random.default_rng(2026)
    rays = rng.uniform([-0.6, -0.4, 1], [0.55, 0.4, 1], (512, 3))
    xyz = rays * rng.uniform(0.05, 2, (512, 1))
    points = xyz @ pose[:3, :3].T + pose[:3, 3]
    pixels, z = cal.project(points, pose)
    cv = np.linalg.inv(pose)
    expected, _ = cv2.projectPoints(points, cv[:3, :3], cv[:3, 3], cal.matrix, coeffs)
    error = float(np.max(np.abs(pixels - expected[:, 0])))
    reconstructed = cal.unproject(pixels, z, pose)
    residual = float(np.max(np.linalg.norm(points - reconstructed, axis=-1)))
    print(
        f"distortion={distorted}, max_pixel={error:.9g}, max_reconstruction_m={residual:.9g}"
    )
    assert error < 1e-6
    assert residual < 1e-7
    np.testing.assert_allclose(z, xyz[:, 2], atol=1e-13)
    if distorted:
        with pytest.raises(ValueError, match="non-linear"):
            _ = cal.projection_gl


def test_gl_projection_and_depth_limits() -> None:
    """Map GL clip coordinates through viewport edges to CV pixel centres."""
    cal = Intrinsics(211, 136, 130.3, 149.2, 114.25, 55.0, 0.1, 5.3)
    camera = look_at((0.4, 0.5, 0.7), (0, 0, 0.03))
    pixels = np.array([[0.0, 0.0], [210, 135], [55.3, 78.9]])
    xyz = cal.unproject(pixels, [cal.near, cal.far, 2.0], camera)
    homogeneous = np.column_stack([xyz, np.ones(len(xyz))])
    clip = (
        cal.projection_gl @ np.linalg.inv(change_optical_frame(camera)) @ homogeneous.T
    )
    ndc = (clip[:3] / clip[3]).T
    uv = (ndc[:, :2] * [1, -1] + 1) * [cal.width / 2, cal.height / 2] - 0.5
    np.testing.assert_allclose(uv, pixels, atol=1e-10)
    np.testing.assert_allclose(ndc[:2, 2], [-1, 1], atol=1e-10)
    np.testing.assert_allclose(cal.rays()[0, 0], cal.rays([0, 0]))


def test_invalid_calibration_fails_at_the_boundary() -> None:
    """Reject singular, mirrored, nonfinite and divergent camera inputs."""
    with pytest.raises(ValueError, match="parallel"):
        look_at((0, 0, 1), (0, 0, 0))
    with pytest.raises(ValueError, match="rigid"):
        change_optical_frame(np.diag([1, 1, -1, 1]))
    with pytest.raises(ValueError, match="fov"):
        Intrinsics.from_fov(1, 1, np.pi)
    with pytest.raises(ValueError, match="near"):
        Intrinsics(2, 2, 1, 1, 0, 0, near=2, far=2)
    with pytest.raises(ValueError, match="finite"):
        Intrinsics(2, 2, float("nan"), 1, 0, 0)
    with pytest.raises(ValueError, match="converge"):
        BrownConrady(k1=100).undistort(np.ones((1, 2)))
    cal = Intrinsics.from_fov(4, 3, 1)
    with pytest.raises(ValueError, match="positive"):
        cal.project([[0, 1, -1]], np.eye(4))
    with pytest.raises(ValueError, match="positive"):
        cal.unproject([[0, 1]], [0], np.eye(4))
