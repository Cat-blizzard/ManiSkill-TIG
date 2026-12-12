"""The onset probe must match solver inputs without assuming the observed defect."""

import json

import numpy as np
import pytest

from benchmarks.stackcube_onset import ENGINES, _control, probe


def test_requires_continuous_closure() -> None:
    a = np.zeros((8, 8))
    with pytest.raises(ValueError, match="missing"):
        _control(a)
    a[4:, 7] = -0.01
    with pytest.raises(ValueError, match="consecutive"):
        _control(a)
    a[1, 7] = -0.01
    with pytest.raises(ValueError, match="consecutive"):
        _control(a)
    a[2:4, 7] = -0.01
    assert _control(a) == 5


def test_comparison_uses_matched_contacts_and_reference_commands() -> None:
    report = probe("implicitfast", "cpu", [10, 1])
    json.dumps(report, allow_nan=False)
    assert report["dt_s"] == 1 / 240
    assert [s["seed"] for s in report["samples"]] == [10, 1]
    assert len(report["groups"]) == 2
    for sample in report["samples"]:
        group = report["groups"][str(sample["physics_steps_before"])]
        assert group["same_row_order"]
        assert len(set(group["contact_sha256"].values())) == 1
        assert len(group["input_sha256"]) == 64
        assert sample["action"][7] == -1.0
        assert sample["target_m"] == pytest.approx([-0.01, -0.01])
        for key in ("witness_count", "penetration_m", "drive_N"):
            np.testing.assert_allclose(
                sample[f"implicitfast/{key}"], sample[f"discrete/{key}"], atol=1e-6
            )
        for engine in ENGINES:
            assert report["forks"][engine]["integrator"] == engine
            assert np.shape(sample[f"{engine}/force_on_finger_world_N"]) == (2, 3)
            assert len(sample[f"{engine}/v_next_m_s"]) == 2
            assert np.all(np.asarray(sample[f"{engine}/active_count"]) > 0)
