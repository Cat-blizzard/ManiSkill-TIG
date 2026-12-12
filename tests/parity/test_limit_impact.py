# Checks layer 2's joint limit impact scene (benchmarks/scenes/limit.py): its metrics,
# a smoke run of MS4 on the CPU (Goal 5 design 4), and the cause of MS4's soft limits
# that the report gives (benchmarks/layers/limit.py), so that a change in it is noticed.

import json
import math
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest

from benchmarks import report
from benchmarks.scenes import limit


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("signal", ["position", "velocity"])
def test_invalid_measurement_is_never_a_better_score(bad: float, signal: str) -> None:
    """Reject corrupt input even before touch, after touch or on an untouched trace."""
    q = np.full(limit.STEPS + 1, limit.UPPER)
    v = np.zeros_like(q)
    v[1] = -0.6
    assert limit.metrics(q, v, 1.0)["rebound"] == 0.6
    (q if signal == "position" else v)[0] = bad
    with pytest.raises(ValueError, match=f"non-finite {signal} at step 0"):
        limit.metrics(q, v, 1.0)
    q[1:] = 0
    with pytest.raises(ValueError, match="non-finite"):
        limit.metrics(q, v, 1.0)


@pytest.mark.parametrize("speed", [0.0, -1.0, np.inf, np.nan])
def test_limit_metrics_require_a_valid_impact_speed(speed: float) -> None:
    """An invalid denominator cannot define a rebound fraction."""
    with pytest.raises(ValueError, match="impact speed"):
        limit.metrics(np.zeros(3), np.zeros(3), speed)


@pytest.mark.parametrize("shape", [(0,), (1,), (3, 1), (1, 3)])
def test_limit_metrics_reject_incomplete_or_broadcast_traces(
    shape: tuple[int, ...],
) -> None:
    """Only one paired sample per physics step can be scored."""
    with pytest.raises(ValueError, match="matching nonempty"):
        limit.metrics(np.zeros(3), np.zeros(shape), 1.0)
    if shape != (1,):
        with pytest.raises(ValueError, match="matching nonempty"):
            limit.metrics(np.zeros(shape), np.zeros(shape), 1.0)


@pytest.mark.parametrize("signal", ["position", "velocity"])
@pytest.mark.parametrize("world", [0, 1])
def test_limit_rejects_a_bad_world_before_reduction(
    monkeypatch: pytest.MonkeyPatch, signal: str, world: int
) -> None:
    """Inject a single corrupt frame into a two-world rig and check cleanup."""
    sim, joint = Mock(), Mock()
    monkeypatch.setattr(limit, "build_rig", Mock(return_value=(sim, joint)))
    q, v = np.zeros((2, 1)), np.zeros((2, 1))
    joint.get_qpos.return_value.numpy.return_value = q
    joint.get_qvel.return_value.numpy.return_value = v

    def step() -> None:
        """Only the second physics step writes invalid data."""
        field = q if signal == "position" else v
        field[world, 0] = np.nan if sim.control_step.call_count == 2 else 0.0

    sim.control_step.side_effect = step
    with pytest.raises(
        ValueError, match=f"non-finite {signal} at step 2, world {world}"
    ):
        limit.run_ms4(limit.QUICK_CASE, limit.DEFAULT, 2, "cpu")
    sim.close.assert_called_once_with()


def test_limit_sampling_rejects_a_missing_world(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A single row must never broadcast across the expected world count."""
    sim, joint = Mock(), Mock()
    monkeypatch.setattr(limit, "build_rig", Mock(return_value=(sim, joint)))
    joint.get_qpos.return_value.numpy.return_value = np.zeros((1, 1))
    with pytest.raises(ValueError, match="position shape"):
        limit.run_ms4(limit.QUICK_CASE, limit.DEFAULT, 2, "cpu")
    sim.close.assert_called_once_with()


@pytest.mark.parametrize("corrupt", [True, False])
def test_limit_report_distinguishes_unsettled_and_invalid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, corrupt: bool
) -> None:
    """The CLI must report invalid samples as an execution failure."""
    q = np.full(limit.STEPS + 1, limit.UPPER)
    v = np.full_like(q, -0.3)
    if corrupt:
        v[-1] = np.nan
    monkeypatch.setattr(limit, "run_ms4", Mock(return_value=(q, v, 0.0)))
    out = tmp_path / "joint-limit.md"
    assert report.main(["--only", "limit", "--out", str(out)]) == int(corrupt)
    data = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    json.dumps(data, allow_nan=False)
    if corrupt:
        assert [c["status"] for c in data["checks"]] == ["error"]
        assert "non-finite velocity at step 480" in out.read_text(encoding="utf-8")
        assert not data["measurements"]
    else:
        rows = data["measurements"]["Layer 2: joint limit impact"]
        assert len(rows) == 4
        newton = [row for key, row in rows.items() if "MS4" in key]
        assert len(newton) == 2
        assert all(
            row["settled"] is False and row["settle_s"] is None for row in newton
        )
        assert all(row["rebound"] == pytest.approx(0.6) for row in newton)


def test_metrics_of_a_hard_stop() -> None:
    q = np.array([0.0, 0.05, 0.1, 0.1, 0.1])
    v = np.array([0.5, 0.5, 0.0, 0.0, 0.0])
    values = limit.metrics(q, v, 0.5)
    assert values["overshoot"] == pytest.approx(0.0)
    assert values["settle"] == 0.0
    assert values["rebound"] == 0.0


def test_metrics_of_a_bounce() -> None:
    q = np.array([0.0, 0.1, 0.105, 0.1, 0.09, 0.08])
    v = np.array([0.5, 0.5, 0.0, -0.3, -0.3, -0.3])
    values = limit.metrics(q, v, 0.5)
    assert values["overshoot"] == pytest.approx(0.005)
    assert values["settle"] == math.inf
    assert values["rebound"] == pytest.approx(0.6)
    assert values["retreat"] == pytest.approx(0.02)


def test_stop_short_of_limit_has_no_overshoot() -> None:
    q = np.array([0.0, 0.05, 0.08])
    values = limit.metrics(q, np.array([0.5, 0.1, 0.0]), 0.5)
    assert values["overshoot"] == 0.0
    assert math.isinf(values["settle"])


def test_stiff_limit_overshoot_is_of_the_order_of_m1s_drawer() -> None:
    # A smoke check, not a pass line: M1's drawer at 0.5 m/s with ke 1e5 and critical
    # damping went 5.9 mm past its limit.
    q, v, _ = limit.run_ms4(limit.QUICK_CASE, limit.STIFF, 1, "cpu")
    overshoot = limit.metrics(q, v, limit.QUICK_CASE.speed)["overshoot"]
    assert 1e-3 < overshoot < 2e-2


def test_newton_passes_the_limit_damping_ratio_scaled_by_sqrt_one_minus_dmax() -> None:
    # benchmarks/layers/limit.py (GAINS_SCALED) explains MS4's soft limits with this;
    # update it when Newton changes how it hands ke and kd to MuJoCo.
    sim, _ = limit.build_rig(1.0, limit.STIFF, 1, "cpu")
    solver: Any = sim._solver  # pyright: ignore[reportPrivateUsage]
    damping_ratio = float(solver.mjw_model.jnt_solref.numpy()[0, 0, 1])
    dmax = float(solver.mjw_model.jnt_solimp.numpy()[0, 0, 1])
    sim.close()
    assert damping_ratio == pytest.approx(math.sqrt(1.0 - dmax), rel=1e-4)


def test_unconfigured_limit_keeps_mujocos_native_response() -> None:
    sim, _ = limit.build_rig(1.0, limit.DEFAULT, 1, "cpu")
    try:
        solver: Any = sim._solver  # pyright: ignore[reportPrivateUsage]
        np.testing.assert_allclose(
            solver.mjw_model.jnt_solref.numpy()[0, 0], [0.02, 1.0]
        )
    finally:
        sim.close()
