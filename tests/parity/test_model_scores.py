"""Check the native oracle decisions without running a simulator."""

import math

import pytest

from benchmarks.common.digits import same_as_printed
from benchmarks.common.model_scores import (
    parameter_scores,
    table_scores,
    trajectory_scores,
)


@pytest.mark.parametrize(
    "reference,actual,miss",
    [
        ("0.1", 0.13, False),
        ("≤ 1e-6", 1.001e-6, False),
        ("< 1e-6", 1e-6, True),
        ("−0.001", 0.0, True),
    ],
)
def test_table_preserves_original_rounding(reference: str, actual: float, miss: bool):
    values = table_scores("test", actual, reference, same_as_printed(actual, reference))
    assert any(m.failed for m in values) == miss


def test_model_counts_are_not_confused_with_sizes():
    values = parameter_scores(
        "fixture",
        [(math.inf, 0, True), (12, 2, False), (0.002, 0.001, True), (1, 0, False)],
    )
    assert [v.value for v in values] == [4, 2, 1, 1, 6]
    assert [s.key for s in parameter_scores("fixture", [])] == [s.key for s in values]
    assert not any(s.failed for s in parameter_scores("fixture", []))
    with pytest.raises(ValueError):
        parameter_scores("fixture", [(math.nan, 1, False)])


def test_unmatched_bodies_are_explicit_and_not_scored_as_zero_error():
    (missing,) = trajectory_scores("fixture", True, math.inf, 1e-5)
    assert missing.metric == "unmatched bodies" and missing.failed
    assert not any(m.failed for m in trajectory_scores("fixture", False, 1e-5, 1e-5))
    with pytest.raises(ValueError):
        trajectory_scores("fixture", False, math.nan, 1e-5)
