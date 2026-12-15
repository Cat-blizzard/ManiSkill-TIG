"""The diagnostic separates free retreat from ongoing work by the drive."""

import numpy as np
import pytest

from benchmarks import limit_response as response
from benchmarks.scenes import limit


def test_free_drift_after_a_single_limit_impulse() -> None:
    case = limit.LimitCase(1.0, 0.5)
    q = np.array([0.099, 0.101, 0.10075, 0.1005])
    v = np.array([0.5, 0.5, -0.06, -0.06])
    constraint = np.array([0.0, -0.56 / response.DT, 0.0])
    other = np.zeros(3)
    s = response._summary(q, v, constraint, other, case)
    assert s["first_force_tick"] == s["last_force_tick"] == 2
    assert s["free_ticks"] == 1
    assert s["free_endpoint_error_m"] == pytest.approx(0, abs=1e-12)
    assert s["limit_impulse_ns"] == pytest.approx(-0.56)
    assert s["final_energy_ratio"] == pytest.approx(0.12**2)
    assert s["settle_s"] is None
    other[-1] = 1
    assert response._summary(q, v, constraint, other, case)["free_ticks"] == 0
    constraint[0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        response._summary(q, v, constraint, other, case)


def test_limit_comparison_uses_active_solver_parameters() -> None:
    case = limit.QUICK_CASE
    passive = response.run(case, limit.STIFF, "passive")
    control = response.run(case, limit.STIFF, "zero_gain")
    assert passive["compiled"] == control["compiled"]
    assert passive["touch_tick"] == control["touch_tick"]
    assert passive["other_impulse_ns"] == control["other_impulse_ns"] == 0
    assert passive["max_native_step_delta_v_m_s"] is not None
    assert passive["max_native_step_delta_f_n"] is not None
    assert control["max_native_step_delta_v_m_s"] is None
    np.testing.assert_allclose(passive["compiled"]["dof_invweight0"], [1.0])
    assert response.run(case, limit.DEFAULT, "push")["other_impulse_ns"] > 0
    servo = response.run(case, limit.DEFAULT, "servo")
    assert servo["other_impulse_ns"] != 0
    assert servo["servo_velocity_bias"] == -40.0
    assert servo["max_step_momentum_residual_ns"] < servo["max_explicit_residual_ns"]
