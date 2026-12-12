"""Shared, lossless validation for indexed writes and episode resets."""

from typing import Any, cast

import numpy as np
import warp as wp
from numpy.typing import NDArray


def world_indices(
    values: Any, count: int, *, name: str = "env_idx"
) -> NDArray[np.int64]:
    """Reject aliases and lossy casts before dispatching a scatter or full reset."""
    raw: Any = cast(Any, values).numpy() if isinstance(values, wp.array) else values
    ids = np.asarray(raw)
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in "iu"):
        raise ValueError(f"{name} must be a one-dimensional sequence of integers")
    if isinstance(raw, (list, tuple)) and any(
        isinstance(i, (bool, np.bool_)) for i in cast(tuple[Any, ...] | list[Any], raw)
    ):
        raise ValueError(f"{name} must contain integers, not booleans")
    if ids.size and (ids.min() < 0 or ids.max() >= count):
        raise ValueError(f"{name} out of range for {count} environments")
    if np.unique(ids).size != ids.size:
        raise ValueError(f"{name} must not contain duplicates")
    return ids.astype(np.int64, copy=False)


def scene_indices(values: Any, count: int) -> list[int]:
    """World IDs for a built entity, preserving the builder's explicit row order."""
    ids = world_indices(values, count, name="scene_idxs")
    if not ids.size:
        raise ValueError("scene_idxs must be nonempty")
    return ids.tolist()
