"""Cross-check force signs, pre-step frames, and independent slide criteria."""

import math
from typing import Any

import numpy as np
import pytest

from benchmarks.contact_balance import _losses, _points, cases, pinch, support
from benchmarks.solver_probe import trace


def test_body_local_witness_uses_xyzw_rotation_and_translation() -> None:
    v = math.sqrt(0.5)
    pose = np.array([[0.1, -0.2, 0.3, 0, 0, v, v]])
    p = _points(pose, np.array([[1.0, 0, 0]]))
    np.testing.assert_allclose(p, [[0.1, 0.8, 0.3]], atol=1e-12)


@pytest.mark.parametrize("guided", [False, True])
def test_support_matches_the_step_and_free_or_guided_regularizer(guided: bool) -> None:
    info, data = trace(
        "face",
        "implicitfast",
        guided=guided,
        capture_witnesses=True,
        ordered_contacts=True,
    )
    sample = support(dict(info, case="face"), data)
    i = sample["sample_tick"] - 1
    np.testing.assert_array_equal(data["before_pose"][1:], data["body_q"][:-1])
    assert sample["upward_n"] == pytest.approx(data["force_on_cube"][i, 0, 2], abs=1e-5)
    assert sample["invweight"] == pytest.approx(
        (1 / 3 if guided else 1) / 0.064, rel=1e-5
    )
    assert sample["candidate_count"] == 4
    assert sample["gap_mm"] == pytest.approx(
        -sample["fixed_support_prediction_mm"], abs=0.01
    )
    assert sample["pre_gap_mm"] + sample["rotation_mm"] + sample[
        "delta_z_mm"
    ] == pytest.approx(sample["gap_mm"], abs=1e-5)


def test_pinch_does_not_infer_a_drop_from_load_margin() -> None:
    row: dict[str, Any] = dict(
        engine="steel", mass_kg=0.2, hz=240, shape_mu=[2.0, 2.0, 0.3]
    )
    forces = np.zeros((240, 2, 3))
    forces[:, 0, 0] = 4.0
    forces[:, 1, 0] = -4.0
    command = np.zeros((240, 2))
    command[179:, 1] = -12
    sample = pinch(row, dict(force_on_cube=forces, command=command))
    assert sample["mu"] == pytest.approx(1.15)
    assert sample["normal_sum_n"] == 8.0
    assert sample["first_over_static_tick"] == 180
    assert sample["margin_n"] == pytest.approx(9.2 - 12 - 0.2 * 9.81)
    assert "first_drop_40mm_tick" not in sample
    forces[100, :, :] = 0
    forces[118, 0, 0] = 0
    assert _losses(240, forces) == [101, 119]
    with pytest.raises(ValueError, match="pre-load"):
        pinch(row, dict(force_on_cube=forces, command=command))


def test_probe_matrix_keeps_all_masses_and_original_settings() -> None:
    assert len(cases()) == 24
    for mass in (0.064, 0.2, 0.5):
        matched = [
            p for p in cases() if p.get("mass") == mass and p.get("matched_mu") is None
        ]
        assert {(p["load"], p["jaw_target"]) for p in matched} == {
            (0, 0.010),
            (12, 0.010),
            (12, 0.014),
        }
    with pytest.raises(ValueError, match="guided motion"):
        trace("pinch", "steel", guided=True)
    with pytest.raises(ValueError, match="jaw target"):
        trace("pinch", "steel", jaw_target=0.025)
