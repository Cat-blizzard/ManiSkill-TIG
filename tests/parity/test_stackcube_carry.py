"""Time, force and event conventions for the StackCube carry diagnostic."""

import json

import numpy as np
import pytest

from benchmarks.stackcube_carry import Trace, _before_open, _events, measure


def test_stop_at_first_release_after_closing() -> None:
    a = np.ones((12, 8))
    with pytest.raises(ValueError, match="missing closing"):
        _before_open(a)
    a[3:, 7] = -1
    with pytest.raises(ValueError, match="missing release"):
        _before_open(a)
    a[9, 7] = 1
    assert _before_open(a) == 9
    a[5, 7] = 0
    with pytest.raises(ValueError, match="uninterrupted"):
        _before_open(a)


def _carry() -> Trace:
    direction = np.tile([[1.0, 0, 0], [-1.0, 0, 0]], (6, 1, 1))
    force = direction.copy()
    # The cube's own weight acts downward on the two fingers.
    force[:, :, 2] = -0.064 * 9.81 / 2
    return {
        "direction": direction,
        "force_on_finger_world_N": force,
        "velocity": np.zeros((6, 3)),
        "z": np.array([0.02, 0.04, 0.05, 0.04, 0.03, 0.03]),
        "support": np.zeros((6, 3)),
        "flags": np.zeros(6, dtype=np.int32),
        "q": np.zeros((6, 2)),
        "witness_count": np.ones((6, 2)),
        "active_count": np.ones((6, 2)),
        "penetration_m": np.zeros((6, 2)),
    }


def test_force_direction_bilateral_contact_and_lateral_jump_are_distinct() -> None:
    x = _carry()
    x["force_on_finger_world_N"][3:, :, 0] *= -1
    x["force_on_finger_world_N"][-1, 0] = 0
    x["velocity"][4:, 0] = 1.25
    row = _events(x, 1 / 240, 0.064)
    assert row["low"] and row["first_lift_tick"] == 2
    assert row["last_grasp_tick"] == 3
    assert row["after_last_grasp"]["continuous_bilateral_ticks"] == 2
    assert row["last_bilateral_tick"] == 5
    assert row["first_jump"]["tick"] == 5
    assert not row["first_jump"]["grasp_before"]
    balance = row["vertical_balance"]
    assert balance["ticks"] == 2 and balance["peak_signed_N"] == pytest.approx(0)
    x["support"][3, 2] = 1
    assert _events(x, 1 / 240, 0.064)["first_jump"] is None


def test_residual_belongs_to_end_of_tick_and_no_lift_is_explicit() -> None:
    x = _carry()
    x["velocity"][3:, 2] = 0.1
    x["flags"][3] = 1024
    result = _events(x, 1 / 240, 0.064)["vertical_balance"]
    assert result["peak_tick"] == 4
    assert result["peak_signed_N"] == pytest.approx(0.064 * 0.1 * 240)
    assert result["above_0p1_N"] == 1
    assert result["above_0p1_N_without_flags"] == 0
    x["force_on_finger_world_N"][:] = 0
    row = _events(x, 1 / 240, 0.064)
    assert row["first_lift_tick"] is None and row["last_grasp_tick"] is None
    assert row["vertical_balance"] is None and row["first_jump"] is None


def test_invalid_integrator_is_rejected() -> None:
    with pytest.raises(ValueError, match="integrator"):
        measure("unsupported")


@pytest.mark.slow
def test_recorded_carry_uses_per_world_cutoffs() -> None:
    report = measure("implicitfast", [3, 1])
    json.dumps(report, allow_nan=False)
    assert report["dt_s"] == 1 / 240
    assert report["mass_kg"] == pytest.approx(0.064)
    assert [(s["seed"], s["before_open_tick"]) for s in report["samples"]] == [
        (3, 1204),
        (1, 1020),
    ]
