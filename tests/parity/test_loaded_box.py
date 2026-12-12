"""Separate a static compliance check from the free corner stress test."""

import numpy as np
import pytest

from benchmarks.layers.loaded_box import violation
from benchmarks.loaded_box import GRAVITY, run


@pytest.mark.parametrize(
    ("pose", "guided", "normals"), [("face", False, 4), ("corner", True, 1)]
)
def test_support_balances_the_load_and_predicts_the_static_gap(
    pose: str, guided: bool, normals: int
) -> None:
    result = run(240, "discrete", loads=(0.0, 50.0), support_pose=pose, guided=guided)
    mass = result["mass_kg"]
    empty, loaded = result["summary"]
    assert not violation(empty) and not violation(loaded)
    assert loaded["min_rows"] == loaded["max_rows"] == normals
    # Compare mean vertical support impulse with the imposed impulse. Use
    # the same 1e-6 N s float32 momentum budget as the first-impact test.
    force = 50.0 + mass * GRAVITY
    assert abs(loaded["mean_support_n"] - force) / 240 < 1e-6
    # At rest on the impedance plateau, the constraint reference and
    # regularizer give penetration = F_per_row * invweight * (1-d) * (tau*zeta)^2.
    # A guided prismatic body has 1/3 of the translational inverse weight
    # of a free body. Neither its mass nor the applied force has changed.
    invweight = sum(result["body_invweight0"])
    assert invweight == pytest.approx((1 / 3 if guided else 1) / mass, rel=1e-5)
    timeconst, zeta = result["geom_solref"]
    _, d, width, *_ = result["geom_solimp"]
    depth = (force / normals) * invweight * (1 - d) * (timeconst * zeta) ** 2
    assert depth > width
    assert loaded["mean_gap_mm"] * 0.001 == pytest.approx(-depth, abs=1e-5)
    # The load is removed, so the box must settle near the no-load depth.
    assert loaded["final_gap_mm"] * 0.001 == pytest.approx(
        empty["final_gap_mm"] * 0.001, abs=1e-5
    )


def test_corner_report_preserves_the_first_crossings_even_after_release():
    result = run(240, "discrete", loads=(50.0,), support_pose="corner")
    data = np.array(result["ticks"])[:, 0]
    row = result["summary"][0]
    assert np.isfinite(data).all()
    assert row["first_outside_footprint_tick"] is None
    # A future solver can improve. Never require an unphysical crossing
    # to pass this test. Independently check the diagnostic when it occurs.
    for key, column, limit in (
        ("first_center_below_surface_tick", 7, 0.0),
        ("first_over_10mm_tick", 1, -10.0),
    ):
        indices = np.flatnonzero(data[:, column] < limit)
        assert row[key] == (indices[0] + 1 if len(indices) else None)
    assert bool(violation(row)) == bool((data[:, 1] < -10.0).any())
    crossing = dict(row, first_over_10mm_tick=29, first_center_below_surface_tick=39)
    assert "tick 29" in violation(crossing)
    assert "tick 39" in violation(crossing)
