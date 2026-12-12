"""Analytic examples for signed contact clearance and overlap."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation  # pyright: ignore[reportMissingTypeStubs]

from benchmarks.scenes.box_geometry import box_gap, support_gap


def test_tilted_cube_support():
    r = Rotation.from_euler("x", [[0], [45], [90]], degrees=True)
    poses = np.column_stack((np.array([[0.0, 0.0, 0.02]] * 3), r.as_quat()))
    expected = [0.0, 0.02 * (1 - np.sqrt(2)), 0.0]
    np.testing.assert_allclose(
        support_gap(poses, np.full(3, 0.02)), expected, atol=1e-14
    )


def test_box_penetration_and_separation():
    centers = np.array([[0.035, 0, 0], [0.04, 0, 0], [0.045, 0, 0]])
    half = np.full(3, 0.02)
    gap = box_gap(centers, np.eye(3), half, np.zeros(3), np.eye(3), half)
    np.testing.assert_allclose(gap, [-0.005, 0, 0.005], atol=1e-14)
    rotation = Rotation.from_euler("z", 45, degrees=True).as_matrix()
    assert box_gap(
        centers[1], rotation, half, np.zeros(3), np.eye(3), half
    ) == pytest.approx(0.02 * (1 - np.sqrt(2)))


def test_boxes_separated_only_on_an_edge_cross_axis():
    # Two thin boxes, with their nearest edges skew. The world-space normals
    # of their two long axes define a separating direction.
    a = np.eye(3)
    b = Rotation.from_euler("xyz", [0.2, 0.6, 0.8]).as_matrix()
    cross = np.cross(a[:, 0], b[:, 0])
    cross /= np.linalg.norm(cross)
    half = np.array([0.12, 0.004, 0.004])
    d = 0.016 * cross
    for axis in [*a.T, *b.T]:
        assert abs(d @ axis) < np.abs(axis @ a) @ half + np.abs(axis @ b) @ half
    assert box_gap(d, a, half, np.zeros(3), b, half) > 0
