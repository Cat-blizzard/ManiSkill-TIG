# Describes box action spaces without depending on gymnasium.

from __future__ import annotations

import importlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

FloatArray = np.ndarray[Any, np.dtype[np.float32]]


@dataclass(frozen=True, eq=False)
class BoxSpec:
    """A box of float32 values with per-element bounds, like ``gymnasium.spaces.Box``.

    gymnasium is an optional dependency of ManiSkill, so agents and controllers describe
    their action spaces with this class; :meth:`to_gymnasium` converts it when needed.
    """

    low: FloatArray
    high: FloatArray

    @classmethod
    def create(
        cls,
        low: float | Sequence[float] | np.ndarray[Any, Any],
        high: float | Sequence[float] | np.ndarray[Any, Any],
        shape: Sequence[int] | None = None,
    ) -> BoxSpec:
        """Create a box from bounds, broadcasting scalars to ``shape``.

        Raises:
            ValueError: If the bounds have different shapes or a lower bound is above
                its upper bound.
        """
        low_array = np.asarray(low, dtype=np.float32)
        high_array = np.asarray(high, dtype=np.float32)
        try:
            if shape is None:
                shape = np.broadcast_shapes(low_array.shape, high_array.shape)
            low_array = np.broadcast_to(low_array, tuple(shape)).copy()
            high_array = np.broadcast_to(high_array, tuple(shape)).copy()
        except ValueError as error:
            raise ValueError(
                f"bounds of shapes {low_array.shape} and {high_array.shape} do not "
                f"broadcast to {shape}"
            ) from error
        if np.any(low_array > high_array):
            raise ValueError("a lower bound is above its upper bound")
        return cls(low_array, high_array)

    @property
    def shape(self) -> tuple[int, ...]:
        """Shape of one element of the box."""
        return tuple(self.low.shape)

    @property
    def dtype(self) -> np.dtype[np.float32]:
        """Data type of the box."""
        return np.dtype(np.float32)

    def contains(self, value: Any) -> bool:
        """Return whether a value has the box's shape and lies within its bounds."""
        array = np.asarray(value, dtype=np.float32)
        return array.shape == self.shape and bool(
            np.all(array >= self.low) and np.all(array <= self.high)
        )

    def batched(self, count: int) -> BoxSpec:
        """Return the box of ``count`` stacked elements."""
        return BoxSpec(
            np.broadcast_to(self.low, (count, *self.shape)).copy(),
            np.broadcast_to(self.high, (count, *self.shape)).copy(),
        )

    def to_gymnasium(self) -> Any:
        """Return the equivalent ``gymnasium.spaces.Box``.

        Raises:
            ImportError: If gymnasium is not installed.
        """
        try:
            spaces: Any = importlib.import_module("gymnasium.spaces")
        except ImportError as error:
            raise ImportError(
                "gymnasium is needed for gymnasium spaces; install it with "
                "`pip install mani-skill[gymnasium]`"
            ) from error
        return spaces.Box(self.low, self.high, dtype=np.float32)

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, BoxSpec)
            and np.array_equal(self.low, other.low)
            and np.array_equal(self.high, other.high)
        )

    def __hash__(self) -> int:
        return hash((self.shape, self.low.tobytes(), self.high.tobytes()))

    def __repr__(self) -> str:
        return f"BoxSpec(low={self.low}, high={self.high})"


def concatenate(
    boxes: dict[str, BoxSpec],
) -> tuple[BoxSpec, dict[str, tuple[int, int]]]:
    """Concatenate one-dimensional boxes into one, in order.

    Args:
        boxes: Boxes by name.

    Returns:
        The flat box and the ``(start, end)`` columns of each named box in it.

    Raises:
        ValueError: If a box is not one-dimensional.
    """
    mapping: dict[str, tuple[int, int]] = {}
    lows: list[FloatArray] = []
    highs: list[FloatArray] = []
    offset = 0
    for name, box in boxes.items():
        if len(box.shape) != 1:
            raise ValueError(f"box {name!r} is not one-dimensional: {box.shape}")
        mapping[name] = (offset, offset + box.shape[0])
        offset += box.shape[0]
        lows.append(box.low)
        highs.append(box.high)
    if not lows:
        return BoxSpec.create([], []), mapping
    return BoxSpec(np.concatenate(lows), np.concatenate(highs)), mapping
