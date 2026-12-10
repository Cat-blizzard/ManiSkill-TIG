"""ManiSkill 3.0.1's ``evaluate()["success"]`` of PickCube, PushCube, PullCube and
StackCube, on the state after the last action (Goal 5 design 6.3).

numpy only: ``benchmarks/ms3/run.py`` imports it in ManiSkill 3's interpreter and
``benchmarks/scenes/tasks.py`` in MS4's, so every side is judged by the same code.
``final`` holds, per seed, what the checks read: ``final_poses`` (objects, 7: p and
wxyz), ``final_linear`` and ``final_angular`` (objects, 3), ``arm_speed`` (the largest
arm joint speed), ``finger_force`` and ``finger_direction`` (2, 3: each finger's
contact force on the first object and its opening direction).
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import numpy.typing as npt

Array = npt.NDArray[np.float64]

HALF = 0.02
"""Half size of the tasks' cubes."""


def require_finite(name: str, values: npt.ArrayLike) -> None:
    """Reject invalid saved states before reducing them to a task success flag."""
    arr = np.asarray(values)
    valid = np.isfinite(arr)
    if not valid.all():
        index = tuple(int(axis[0]) for axis in np.nonzero(~valid))
        raise ValueError(f"non-finite {name} at index {index}")


def is_grasping(
    finger_force: Array,
    finger_direction: Array,
    min_force: float = 0.5,
    max_angle: float = 85.0,
) -> npt.NDArray[np.bool_]:
    """ManiSkill 3's Panda ``is_grasping``: each finger pushed by at least ``min_force``
    within ``max_angle`` of its opening direction."""
    force = np.asarray(finger_force, np.float64)
    direction = np.asarray(finger_direction, np.float64)
    size = np.linalg.norm(force, axis=-1)
    cosine = (force * direction).sum(-1) / np.maximum(
        size * np.linalg.norm(direction, axis=-1), 1e-12
    )
    angle = np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))
    return ((size >= min_force) & (angle <= max_angle)).all(axis=1)


def success(
    task: str, final: Mapping[str, npt.ArrayLike], goal: npt.ArrayLike
) -> npt.NDArray[np.bool_]:
    """Whether each seed succeeded, as ManiSkill 3's ``evaluate()`` after its last
    action (``res[-1]["success"]`` of the motion planning solutions)."""
    for key, value in final.items():
        require_finite(key, value)
    require_finite("goal", goal)
    p = np.asarray(final["final_poses"], np.float64)[:, :, :3]
    target = np.asarray(goal, np.float64)
    if task == "PickCube-v1":
        placed = np.linalg.norm(target - p[:, 0], axis=1) <= 0.025
        return placed & (np.asarray(final["arm_speed"], np.float64) <= 0.2)
    if task == "PushCube-v1":
        near = np.linalg.norm(p[:, 0, :2] - target[:, :2], axis=1) < 0.1
        return near & (p[:, 0, 2] < HALF + 5e-3)
    if task == "PullCube-v1":
        return np.linalg.norm(p[:, 0, :2] - target[:, :2], axis=1) < 0.1
    if task != "StackCube-v1":
        raise ValueError(f"no success check for {task}")
    offset = p[:, 0] - p[:, 1]
    on = (
        np.linalg.norm(offset[:, :2], axis=1) <= np.linalg.norm([HALF, HALF]) + 0.005
    ) & (np.abs(offset[:, 2] - 2 * HALF) <= 0.005)
    linear = np.asarray(final["final_linear"], np.float64)[:, 0]
    angular = np.asarray(final["final_angular"], np.float64)[:, 0]
    static = (np.linalg.norm(linear, axis=1) <= 1e-2) & (
        np.linalg.norm(angular, axis=1) <= 0.5
    )
    force = np.asarray(final["finger_force"], np.float64)
    direction = np.asarray(final["finger_direction"], np.float64)
    return on & static & ~is_grasping(force, direction)
