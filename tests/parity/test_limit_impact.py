# Checks layer 2's joint limit impact scene (benchmarks/scenes/limit.py): its metrics,
# a smoke run of MS4 on the CPU (Goal 5 design 4), and the cause of MS4's soft limits
# that the report gives (benchmarks/layers/limit.py), so that a change in it is noticed.

import math
from typing import Any

import numpy as np
import pytest

from benchmarks.scenes import limit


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
