"""Independent geometric checks on batched xyzw poses, in metres."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation  # pyright: ignore[reportMissingTypeStubs]

Array = np.ndarray[Any, Any]


def rotation(xyzw: Array) -> Array:
    """Local-to-world rotation matrices for a batch of xyzw quaternions."""
    return (
        Rotation.from_quat(xyzw.reshape(-1, 4))
        .as_matrix()
        .reshape((*xyzw.shape[:-1], 3, 3))
    )


def support_gap(poses: Array, half: Array, plane_z: float = 0.0) -> Array:
    """Signed vertical clearance above an infinite horizontal surface."""
    height = (np.abs(rotation(poses[..., 3:])[..., 2, :]) * half).sum(-1)
    return poses[..., 2] - plane_z - height


def box_gap(
    center_a: Array,
    rot_a: Array,
    half_a: Array,
    center_b: Array,
    rot_b: Array,
    half_b: Array,
) -> Array:
    """Largest signed interval gap along the 15 oriented box test axes.

    Negative values give minimum translational penetration depth. Positive
    values indicate separation and are a lower bound on Euclidean distance.
    Each rotation maps local column vectors to world coordinates.
    """
    a, b = np.broadcast_arrays(rot_a.swapaxes(-1, -2), rot_b.swapaxes(-1, -2))
    cross = np.cross(a[..., :, None, :], b[..., None, :, :]).reshape(
        (*a.shape[:-2], 9, 3)
    )
    axes = np.concatenate((a, b, cross), axis=-2)
    length = np.linalg.norm(axes, axis=-1)
    valid = length > 1e-10
    axes /= np.where(valid, length, 1.0)[..., None]
    d = np.abs((axes * (center_a - center_b)[..., None, :]).sum(-1))
    radius_a = (np.abs(axes @ rot_a) * half_a[..., None, :]).sum(-1)
    radius_b = (np.abs(axes @ rot_b) * half_b[..., None, :]).sum(-1)
    return np.where(valid, d - radius_a - radius_b, -np.inf).max(axis=-1)
