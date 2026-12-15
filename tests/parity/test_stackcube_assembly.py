"""Validate the intervention, including failure cleanup and seed pairing."""

from typing import Any

import numpy as np
import pytest

from benchmarks.stackcube_assembly import _compare, _rotate


def test_rotate_terms_together_and_restore_on_error() -> None:
    jacobian = np.arange(3 * 9 * 27).reshape(3, 9, 27)
    diagonal = jacobian[:, :, 0].copy()
    state = np.arange(27).reshape(3, 9)
    arrays = [jacobian, diagonal, state]
    snapshots = [a.copy() for a in arrays]
    rows = [np.array([1, 2, 7]), np.array([], dtype=int), np.array([1, 6])]
    with pytest.raises(RuntimeError, match="assembly failed"):
        with _rotate(arrays, rows, 1):
            for a, old in zip(arrays, snapshots, strict=True):
                np.testing.assert_array_equal(a[0], old[0, [0, 7, 1, 3, 4, 5, 6, 2, 8]])
                np.testing.assert_array_equal(a[1], old[1])
                np.testing.assert_array_equal(a[2], old[2, [0, 6, 2, 3, 4, 5, 1, 7, 8]])
            raise RuntimeError("assembly failed")
    for a, old in zip(arrays, snapshots, strict=True):
        np.testing.assert_array_equal(a, old)


def test_no_op_seeds_are_retained_and_inputs_are_paired() -> None:
    one: dict[str, Any] = dict(
        input=["a", "b", "c"],
        terms=["x", "y", "z"],
        trajectory=["d", "e", "f"],
        rows=[0, 12, 48],
        done=[False] * 3,
        matrix=np.ones((3, 2)),
        qvel=np.ones((3, 2)),
        xy_mm=[5.0, 3.0, 20.0],
        success=[True, True, False],
    )
    seeds = [21, 4, 0]
    two = dict(one, success=[True, True, True], xy_mm=[5.0, 3.0, 1.0])
    result = _compare(seeds, one, two)
    assert [p["seed"] for p in result] == seeds
    assert [p["effective"] for p in result] == [False, False, True]
    assert not result[-1]["native"] and result[-1]["shifted"]
    for key in ("terms", "input", "rows", "done"):
        with pytest.raises(ValueError, match="unpaired"):
            _compare(seeds, one, two | {key: None})
