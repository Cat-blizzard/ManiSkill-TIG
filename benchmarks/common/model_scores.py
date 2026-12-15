"""Structured scores for fixed tables and for sparse lists of model mismatches."""

from __future__ import annotations

import math
from typing import Iterable

from benchmarks.report import Metric, finite_number


def table_scores(
    case: str, observed: float, reference: str, matches: bool
) -> list[Metric]:
    """Keep the original rounding/bound test authoritative, including signed zero.

    The reference is the M1 fixture itself, never text from a generated report.
    Only measure distance from a missed fixture. A value at a strict upper bound
    may have zero distance and still fail the first metric.
    """
    if not finite_number(observed):
        raise ValueError(f"invalid table observation: {case}")
    expected = float(reference.strip().lstrip("≤<").replace("−", "-"))
    return [
        Metric(case, "mismatch", "flag", int(not matches), 0, "max"),
        Metric(
            case,
            f"distance when missing {reference}",
            "table units",
            0 if matches else abs(observed - expected),
            0,
            "max",
        ),
    ]


def parameter_scores(
    case: str, differences: Iterable[tuple[float, float, bool]]
) -> list[Metric]:
    """The importers emit only violations. Include each *model* even with zero misses.

    Parameters have different units. Compare a magnitude only for numeric values
    with a positive tolerance. A missing element, differing type or incompatible
    array may carry the importer's +inf sentinel. Keep those counts separate.
    """
    total = unknown = incompatible = exact = 0
    largest = 0.0
    for error, threshold, explained in differences:
        if (
            not finite_number(threshold)
            or threshold < 0
            or math.isnan(error)
            or error < 0
        ):
            raise ValueError(f"invalid parameter difference for {case}")
        total += 1
        unknown += int(not explained)
        if math.isinf(error):
            incompatible += 1
        elif threshold == 0:
            exact += 1
        else:
            largest = max(largest, error / threshold)
    return [
        Metric(case, "parameter differences", "count", total, 0, "max"),
        Metric(case, "unexplained parameters", "count", unknown, 0, "max"),
        Metric(case, "incompatible parameters", "count", incompatible, 0, "max"),
        Metric(case, "exact parameter mismatches", "count", exact, 0, "max"),
        Metric(
            case,
            "worst relative to tolerance",
            "tolerance multiples",
            largest,
            1,
            "max",
        ),
    ]


def trajectory_scores(
    case: str, contact: bool, deviation: float, threshold: float
) -> list[Metric]:
    """An unmatched body set gives +inf in the importers, never a JSON infinity."""
    label = f"{case} / {'contact' if contact else 'free'}"
    missing = deviation == math.inf
    scores = [Metric(label, "unmatched bodies", "flag", int(missing), 0, "max")]
    if not missing:
        scores.append(
            Metric(
                label,
                "max trajectory deviation",
                "m or rad",
                deviation,
                threshold,
                "max",
            )
        )
    return scores
