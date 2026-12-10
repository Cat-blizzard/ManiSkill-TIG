"""NumPy-only trajectory summary used by the separate MS3 and MS4 interpreters."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

Array = np.ndarray[Any, Any]


def rotation_angle(a: Array, b: Array) -> Array:
    """Angle (rad) between xyzw quaternions, accurate for tiny angles."""
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    ax, aw = a[..., :3], a[..., 3:]
    bx, bw = b[..., :3], b[..., 3:]
    # r = conj(a) * b
    rw = (aw * bw + (ax * bx).sum(-1, keepdims=True))[..., 0]
    rx = aw * bx - bw * ax - np.cross(ax, bx)
    return 2 * np.arctan2(np.linalg.norm(rx, axis=-1), np.abs(rw))


def summarize_worlds(
    qpos: list[Array],
    bodies: list[Array],
    reference_world: int,
    prismatic: Sequence[int],
) -> dict[str, Array]:
    """The reference world's trajectory, and per control step the largest difference
    of any world from it (meaningful for an "identical" run)."""
    q = np.stack(qpos)  # (T+1, N, dof)
    b = np.stack(bodies)  # (T+1, N, nb, 7)
    ref_q = q[:, reference_world]
    ref_b = b[:, reference_world]
    bad = ~np.isfinite(q).all(axis=2) | ~np.isfinite(b).all(axis=(2, 3))
    first_bad = np.where(bad.any(axis=0), bad.argmax(axis=0), -1)
    equal = np.ones(len(q), dtype=bool)
    for values in (q, b):
        raw = (
            np.ascontiguousarray(values).view(np.uint8).reshape(len(q), q.shape[1], -1)
        )
        equal &= (raw == raw[:, reference_world : reference_world + 1]).all(axis=(1, 2))
    dq = np.abs(q.astype(np.float64) - ref_q[:, None].astype(np.float64))
    arm = [j for j in range(q.shape[2]) if j not in prismatic]
    fingers = [j for j in prismatic if j < q.shape[2]]
    zero = np.zeros(len(q))
    if b.shape[2]:
        dp = np.linalg.norm(
            b[..., :3].astype(np.float64) - ref_b[:, None, :, :3], axis=-1
        )
        dr = rotation_angle(
            b[..., 3:], np.broadcast_to(ref_b[:, None, :, 3:], b[..., 3:].shape)
        )
        spread_m, spread_rad = dp.max(axis=(1, 2)), dr.max(axis=(1, 2))
    else:
        spread_m, spread_rad = zero, zero
    return {
        "first_nonfinite": first_bad,
        "worlds_bitwise_equal": equal,
        "qpos": ref_q,
        "bodies": ref_b,
        "spread_joint_rad": dq[:, :, arm].max(axis=(1, 2)),
        "spread_finger_m": dq[:, :, fingers].max(axis=(1, 2)) if fingers else zero,
        "spread_body_m": spread_m,
        "spread_body_rad": spread_rad,
    }
