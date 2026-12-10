# Checks layer 2's first scenes (benchmarks/scenes/basic.py): the reference solutions
# and metrics, MS4 on the CPU against its tolerances, and the differences the report
# explains (benchmarks/layers/basic.py KNOWN), so that a change in them is noticed.

import math

import numpy as np
import pytest

from benchmarks.layers.basic import KNOWN, CaseResult, _check, limit, slug
from benchmarks.report import REFERENCE_DIR
from benchmarks.scenes import basic
from benchmarks.tolerances import BASIC


def test_fall_reference_is_semi_implicit_euler() -> None:
    dt = 1.0 / basic.SIM_FREQ
    p = np.array(basic.FALL_START)
    v = np.array(basic.FALL_VELOCITY)
    for _ in range(60 * basic.SIM_FREQ // basic.CONTROL_FREQ):
        v = v + np.array([0.0, 0.0, -basic.GRAVITY]) * dt
        p = p + v * dt
    expected_p, expected_v, _ = basic.fall_expected(60)
    np.testing.assert_allclose(expected_p, p, rtol=0, atol=1e-12)
    np.testing.assert_allclose(expected_v, v, rtol=0, atol=1e-12)


def test_rotation_angle_resolves_small_angles() -> None:
    half = 0.35
    q = np.array([0.0, 0.0, math.sin(half), math.cos(half)])
    r = np.array([0.0, 0.0, math.sin(half + 5e-7), math.cos(half + 5e-7)])
    assert basic.rotation_angle(q, r) == pytest.approx(1e-6, rel=1e-6)
    assert basic.rotation_angle(q, -q) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("angle", [15.0, 33.0, 45.0])
def test_incline_cube_starts_on_the_slope_face(angle: float) -> None:
    a = math.radians(angle)
    normal = np.array([math.sin(a), 0.0, math.cos(a)])
    centre = np.array(basic._incline_start(angle))  # pyright: ignore[reportPrivateUsage]
    assert centre @ normal == pytest.approx(basic.INCLINE_HALF[2] + basic.HALF)
    assert centre @ basic.downhill(angle) == pytest.approx(basic.INCLINE_START)


def _still(case: basic.BasicCase, offsets: np.ndarray) -> basic.Trajectory:
    """A trajectory in which the cubes keep their start, plus ``offsets`` (nb, 3)."""
    frames = case.steps + 1
    start = np.array(
        [[0.0, 0.0, basic.HALF + 2 * basic.HALF * k] for k in range(len(case.cubes))]
    )
    p = np.tile(start + offsets, (frames, 1, 1)).astype(np.float32)
    zeros = np.zeros_like(p)
    q = np.tile(np.array([0.0, 0.0, 0.0, 1.0], np.float32), (*p.shape[:2], 1))
    return basic.Trajectory(p=p, q=q, v=zeros, w=zeros, spread=np.zeros(frames))


def test_still_cubes_give_zero_rest_and_stack_numbers() -> None:
    rest = basic.metrics(
        basic.rest_case(1.0), _still(basic.rest_case(1.0), np.zeros((1, 3)))
    )
    assert all(value == pytest.approx(0.0, abs=1e-7) for value in rest.values())
    stack = basic.stack_case(3)
    values = basic.metrics(stack, _still(stack, np.zeros((3, 3))))
    assert values["stack_toppled"] == 0.0
    assert values["stack_drift"] == 0.0


def test_a_shifted_cube_counts_as_toppled() -> None:
    stack = basic.stack_case(3)
    shifted = np.zeros((3, 3))
    shifted[2, 0] = basic.TOPPLE_OFFSET + 1e-3
    assert basic.metrics(stack, _still(stack, shifted))["stack_toppled"] == 1.0


def test_ms4_cpu_free_fall_is_within_tolerance() -> None:
    case = basic.fall_case()
    trajectory = basic.run_ms4(case, 1, "cpu")
    values = basic.metrics(case, trajectory)
    for number in ("fall_position", "fall_velocity"):
        assert values[number] <= BASIC[number].value, number
    # The rotation is over its tolerance by the float32 spin-up the report explains
    # (KNOWN): 1.2e-4 rad, the spin 3.00023 rad/s after 1 s. Notice if that changes.
    assert ("fall", "fall_rotation") in KNOWN
    assert values["fall_rotation"] < 2e-4
    spin = float(np.linalg.norm(trajectory.w[-1, 0]))
    assert spin == pytest.approx(basic.FALL_SPIN[2], abs=1e-3)


def test_ms4_cpu_cube_rests_within_tolerance() -> None:
    case = basic.rest_case(1.0)
    values = basic.metrics(case, basic.run_ms4(case, 1, "cpu"))
    for number in ("rest_drift", "rest_penetration", "rest_linear_speed"):
        assert values[number] <= limit(case, number), number


def test_friction_combination_differs_as_the_report_states() -> None:
    # MuJoCo takes the larger friction coefficient of the two shapes, PhysX averages.
    case = basic.incline_case(33.0, basic.MIXED_FRICTION, "record")
    ms4 = basic.metrics(case, basic.run_ms4(case, 1, "cpu"))
    assert abs(ms4["incline_slide_m"]) < BASIC["incline_hold"].value
    data = np.load(REFERENCE_DIR / "basic" / f"{slug(case)}_cpu.npz")
    physx = basic.metrics(case, basic.Trajectory.from_npz(data))
    average = basic.slide_acceleration(case, sum(case.friction) / 2)
    assert physx["incline_fitted"] == pytest.approx(average, rel=0.01)


def test_tumbling_cube_is_still_a_known_difference() -> None:
    # benchmarks/layers/basic.py KNOWN explains this; update it when it changes.
    case = basic.incline_case(35.0)
    values = basic.metrics(case, basic.run_ms4(case, 1, "cpu"))
    assert values["incline_acceleration"] > limit(case, "incline_acceleration")
    assert values["incline_tilt_deg"] > 45.0
    assert (case.name, "incline_acceleration") in KNOWN


def test_incline_tilt_ignores_yaw_and_flight_beyond_slope() -> None:
    case = basic.incline_case(35)
    t = _still(case, np.zeros((1, 3)))
    t.p[:, 0] = basic._incline_start(case.angle_deg)
    half = math.radians(case.angle_deg) / 2
    # Local yaw of 90 degrees after aligning the cube with the slope.
    sin, cos = math.sin(half) / math.sqrt(2), math.cos(half) / math.sqrt(2)
    t.q[:, 0] = [sin, sin, cos, cos]
    t.p[-1, 0] = 6 * basic.downhill(case.angle_deg)
    t.q[-1, 0] = [1, 0, 0, 0]
    assert basic.incline_tilt_deg(case, t) < 1e-4
    t.q[20, 0] = basic.slope_rotation(case.angle_deg + 10)
    assert basic.incline_tilt_deg(case, t) == pytest.approx(10, abs=1e-4)


def test_tilt_fails_even_when_sliding_acceleration_matches() -> None:
    case = basic.incline_case(28)
    result = CaseResult(
        case, {"ms4_cpu": {"incline_tilt_deg": 60, "incline_acceleration": 0}}, None
    )
    check = _check(result)
    assert check.status == "exceeds" and "incline_tilt_deg" in check.detail


def test_nonfinite_basic_trajectory_cannot_pass() -> None:
    case = basic.fall_case()
    t = _still(case, np.zeros((1, 3)))
    t.p[1, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite p"):
        basic.metrics(case, t)
