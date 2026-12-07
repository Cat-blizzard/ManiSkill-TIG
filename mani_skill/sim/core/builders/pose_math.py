# Provides small rigid-transform helpers on pose records and xyzw quaternions.

from __future__ import annotations

import math
from typing import Any

import numpy as np

from mani_skill.sim.core.builders.records import PoseRecord, Quaternion, Vector3


def quat_multiply(a: Quaternion, b: Quaternion) -> Quaternion:
    """Return the Hamilton product ``a * b`` of two xyzw quaternions."""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def quat_normalize(q: Quaternion) -> Quaternion:
    """Return a unit quaternion pointing the same way as ``q``."""
    norm = math.sqrt(sum(c * c for c in q))
    return (q[0] / norm, q[1] / norm, q[2] / norm, q[3] / norm)


def quat_rotate(q: Quaternion, v: Vector3) -> Vector3:
    """Rotate a vector by a unit quaternion."""
    qx, qy, qz, qw = q
    # t = 2 * cross(q.xyz, v); v' = v + w * t + cross(q.xyz, t)
    tx = 2.0 * (qy * v[2] - qz * v[1])
    ty = 2.0 * (qz * v[0] - qx * v[2])
    tz = 2.0 * (qx * v[1] - qy * v[0])
    return (
        v[0] + qw * tx + (qy * tz - qz * ty),
        v[1] + qw * ty + (qz * tx - qx * tz),
        v[2] + qw * tz + (qx * ty - qy * tx),
    )


def quat_from_axis_angle(axis: Vector3, angle: float) -> Quaternion:
    """Return the rotation of ``angle`` radians about a unit axis."""
    s = math.sin(0.5 * angle)
    return (axis[0] * s, axis[1] * s, axis[2] * s, math.cos(0.5 * angle))


def quat_from_rpy(roll: float, pitch: float, yaw: float) -> Quaternion:
    """Return the URDF rotation ``Rz(yaw) * Ry(pitch) * Rx(roll)``."""
    qx = quat_from_axis_angle((1.0, 0.0, 0.0), roll)
    qy = quat_from_axis_angle((0.0, 1.0, 0.0), pitch)
    qz = quat_from_axis_angle((0.0, 0.0, 1.0), yaw)
    return quat_multiply(qz, quat_multiply(qy, qx))


def quat_from_matrix(m: np.ndarray[Any, np.dtype[np.float64]]) -> Quaternion:
    """Return the unit quaternion of a 3x3 rotation matrix."""
    trace = float(m[0, 0] + m[1, 1] + m[2, 2])
    if trace > 0.0:
        s = 2.0 * math.sqrt(trace + 1.0)
        q = (
            float(m[2, 1] - m[1, 2]) / s,
            float(m[0, 2] - m[2, 0]) / s,
            float(m[1, 0] - m[0, 1]) / s,
            0.25 * s,
        )
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + float(m[0, 0] - m[1, 1] - m[2, 2]))
        q = (
            0.25 * s,
            float(m[0, 1] + m[1, 0]) / s,
            float(m[0, 2] + m[2, 0]) / s,
            float(m[2, 1] - m[1, 2]) / s,
        )
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + float(m[1, 1] - m[0, 0] - m[2, 2]))
        q = (
            float(m[0, 1] + m[1, 0]) / s,
            0.25 * s,
            float(m[1, 2] + m[2, 1]) / s,
            float(m[0, 2] - m[2, 0]) / s,
        )
    else:
        s = 2.0 * math.sqrt(1.0 + float(m[2, 2] - m[0, 0] - m[1, 1]))
        q = (
            float(m[0, 2] + m[2, 0]) / s,
            float(m[1, 2] + m[2, 1]) / s,
            0.25 * s,
            float(m[1, 0] - m[0, 1]) / s,
        )
    return quat_normalize(q)


def quat_to_matrix(q: Quaternion) -> np.ndarray[Any, np.dtype[np.float64]]:
    """Return the 3x3 rotation matrix of a unit quaternion."""
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def quat_x_to_axis(axis: Vector3) -> Quaternion:
    """Return the shortest rotation that maps the x-axis onto a unit axis.

    The opposite axis ``-x`` maps through a half turn about z.
    """
    dot = axis[0]
    if dot < -1.0 + 1e-12:
        return (0.0, 0.0, 1.0, 0.0)
    # cross((1, 0, 0), axis) = (0, -axis_z, axis_y)
    return quat_normalize((0.0, -axis[2], axis[1], 1.0 + dot))


def compose_poses(a: PoseRecord, b: PoseRecord) -> PoseRecord:
    """Return the pose ``a * b`` of two pose records."""
    rotated = quat_rotate(a.orientation, b.position)
    return PoseRecord(
        position=(
            a.position[0] + rotated[0],
            a.position[1] + rotated[1],
            a.position[2] + rotated[2],
        ),
        orientation=quat_normalize(quat_multiply(a.orientation, b.orientation)),
    )


def invert_pose(pose: PoseRecord) -> PoseRecord:
    """Return the inverse of a pose record."""
    x, y, z, w = pose.orientation
    inverse_rotation = (-x, -y, -z, w)
    p = quat_rotate(inverse_rotation, pose.position)
    return PoseRecord(position=(-p[0], -p[1], -p[2]), orientation=inverse_rotation)
