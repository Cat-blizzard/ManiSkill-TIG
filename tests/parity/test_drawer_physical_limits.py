from pathlib import Path

import numpy as np
import pytest

from benchmarks.layers.m1_drawer import physical_impact
from benchmarks.scenes import drawer


@pytest.mark.parametrize("two_step", [False, True], ids=["native", "two-step"])
def test_drawer_profile_on_every_physics_step(tmp_path: Path, two_step: bool) -> None:
    replay = drawer.run_pull_and_push(
        tmp_path, 2, "cpu", two_step_limit=two_step, sample_physics=True
    )
    q = replay["physics_qpos"]
    assert q.shape == (2, 721)
    np.testing.assert_array_equal(q[:, ::4], replay["qpos"])
    np.testing.assert_array_equal(q[0], q[1])
    assert (
        tmp_path / "drawer_cabinet.urdf"
    ).read_bytes() == drawer.drawer_cabinet().urdf.encode()
    np.testing.assert_allclose(
        replay["solref"], (2 / 240, 1.5) if two_step else (0.02, 1)
    )
    impact = physical_impact(q)
    assert impact.all_reached
    assert impact.passes == two_step
    if two_step:
        assert 0 < impact.opening <= 2e-3 and 0 < impact.closing <= 2e-3
        assert np.abs(q[:, 360] - drawer.STROKE).max() < 1e-3
        assert np.abs(q[:, -1]).max() < 1e-3
    else:
        assert impact.opening > 2e-3 and impact.closing > 2e-3


def test_gate_catches_a_stalled_world_and_a_peak_between_control_samples() -> None:
    q = np.zeros((2, 721))
    q[0, 360] = drawer.STROKE
    assert not physical_impact(q).all_reached
    q[1, 357] = drawer.STROKE + 0.003
    impact = physical_impact(q)
    assert impact.all_reached and not impact.passes
    assert impact.opening == pytest.approx(0.003)


def test_gate_rejects_incomplete_or_nonfinite_traces() -> None:
    with pytest.raises(ValueError, match="721"):
        physical_impact(np.zeros((1, 720)))
    q = np.zeros((1, 721))
    q[0, 17] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        physical_impact(q)
