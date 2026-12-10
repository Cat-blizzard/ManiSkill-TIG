# Checks layer 2's first scenes (benchmarks/scenes/basic.py): the reference solutions
# and metrics, MS4 on the CPU against its tolerances, and the differences the report
# explains (benchmarks/layers/basic.py KNOWN), so that a change in them is noticed.

import math
from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest
import warp as wp

from benchmarks.layers.basic import KNOWN, CaseResult, _check, limit, slug
from benchmarks.report import REFERENCE_DIR
from benchmarks.scenes import basic
from benchmarks.tolerances import BASIC
from mani_skill.sim.core.builders.actor import ActorBuilder
from mani_skill.sim.newton.sim import NewtonSimConfig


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


def test_mixed_friction_is_recorded_independent_of_material_order() -> None:
    for pair in ((0.8, 0.3), (0.3, 0.8)):
        assert basic.incline_case(33, pair).expected == "record"
    case = basic.incline_case(15, expected="slide")
    with pytest.raises(ValueError, match="positive reference acceleration"):
        basic.metrics(case, _still(case, np.zeros((1, 3))))


def test_tumbling_cube_is_still_a_known_difference() -> None:
    # benchmarks/layers/basic.py KNOWN explains this; update it when it changes.
    case = basic.incline_case(35.0)
    values = basic.metrics(case, basic.run_ms4(case, 1, "cpu"))
    assert values["incline_acceleration"] > limit(case, "incline_acceleration")
    assert values["incline_tilt_deg"] > 45.0
    assert (case.name, "incline_acceleration") in KNOWN


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu_sim)]
)
@pytest.mark.parametrize("angle", [25, 30, 35, 45])
def test_opt_in_sliding_on_a_fixed_surface(angle: int, device: str) -> None:
    if device == "cuda" and not wp.is_cuda_available():
        pytest.skip("CUDA is not available")
    case = basic.incline_case(angle)
    cfg = NewtonSimConfig(collide_every_substep=True, correct_static_surface_slip=True)
    trace = basic.run_ms4(case, 2, device, cfg)
    values = basic.metrics(case, trace)
    motion = "incline_hold" if case.expected == "hold" else "incline_acceleration"
    for key in ("incline_tilt_deg", motion):
        assert values[key] <= limit(case, key)


def test_fixed_surface_slip_correction_skips_kinematic_shapes() -> None:
    case = basic.incline_case(35)
    original_actors = case.spec.actors

    def actors(new: Callable[[], ActorBuilder]) -> list[ActorBuilder]:
        slope, cube = original_actors(new)
        slope.body_type = "kinematic"
        return [slope, cube]

    case = replace(case, steps=40, spec=replace(case.spec, actors=actors))
    default = NewtonSimConfig(collide_every_substep=True)
    trial = replace(default, correct_static_surface_slip=True)
    stock = basic.run_ms4(case, 1, "cpu", default)
    corrected = basic.run_ms4(case, 1, "cpu", trial)
    np.testing.assert_array_equal(corrected.q, stock.q)
    np.testing.assert_array_equal(corrected.v, stock.v)


@pytest.mark.parametrize("speed", [1.0, 4.0])
def test_slip_correction_preserves_oblique_impact(speed: float) -> None:
    case = basic.rest_case(0.064)
    build = case.spec.actors

    def actors(new: Callable[[], ActorBuilder]) -> list[ActorBuilder]:
        ground, cube = build(new)
        cube.initial_pose = replace(cube.initial_pose, position=(0.0, 0.0, 0.06))
        return [ground, cube]

    case = replace(
        case,
        spec=replace(case.spec, actors=actors),
        steps=80,
        start_velocity={"cube": (speed, 0.0, -1.0, 0.0, 0.0, 0.0)},
    )
    # Record every physics step, including the bottom of the first impact.
    cfg = NewtonSimConfig(sim_freq=240, control_freq=240, collide_every_substep=True)
    depths: list[float] = []
    rebound_speeds: list[float] = []
    for enabled in (False, True):
        t = basic.run_ms4(
            case, 1, "cpu", replace(cfg, correct_static_surface_slip=enabled)
        )
        x, y, z, w = t.q[:, 0].T
        # Vertical extent of an oriented box from the last row of its rotation matrix.
        extent = basic.HALF * (
            np.abs(2 * (x * z - w * y))
            + np.abs(2 * (y * z + w * x))
            + np.abs(1 - 2 * (x * x + y * y))
        )
        depths.append(float(np.max(extent - t.p[:, 0, 2])))
        rebound_speeds.append(float(np.max(t.v[:, 0, 2])))
    assert depths[0] > 0.001
    assert rebound_speeds[0] > 0.1
    assert depths[1] == pytest.approx(depths[0], rel=0.05)
    assert rebound_speeds[1] == pytest.approx(rebound_speeds[0], rel=0.05)


def test_fast_horizontal_slide_stays_level() -> None:
    case = replace(basic.rest_case(0.064), start_velocity={"cube": (4, 0, 0, 0, 0, 0)})
    cfg = NewtonSimConfig(collide_every_substep=True, correct_static_surface_slip=True)
    trace = basic.run_ms4(case, 1, "cpu", cfg)
    x, y = trace.q[:, 0, 0], trace.q[:, 0, 1]
    tilt = np.rad2deg(np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1)))
    assert np.max(tilt) < 2.0
    assert np.min(trace.p[:, 0, 2]) > basic.HALF - 0.002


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


def test_incline_acceleration_excludes_flight_after_leaving_side_edge() -> None:
    case = basic.incline_case(35)
    t = _still(case, np.zeros((1, 3)))
    s = (
        0.5
        * basic.slide_acceleration(case)
        * (np.arange(case.steps + 1) / basic.CONTROL_FREQ) ** 2
    )
    t.p[:, 0] = basic._incline_start(35) + s[:, None] * basic.downhill(35)
    t.q[:, 0] = basic.slope_rotation(35)
    t.p[40:, 0, 1] = 1.0
    t.p[40:, 0, 2] -= 15.0
    numbers = basic.metrics(case, t)
    assert numbers["incline_acceleration"] < 1e-4
    assert numbers["incline_slide_m"] == pytest.approx(s[39], abs=1e-6)
    t.p[2:, 0, 1] = 1.0
    with pytest.raises(ValueError, match="on-slope frames"):
        basic.metrics(case, t)


def test_truncated_stack_trajectory_cannot_report_a_stable_stack() -> None:
    case = basic.stack_case(5)
    t = _still(case, np.zeros((5, 3)))
    t.p = t.p[:1]
    with pytest.raises(ValueError, match="p has shape"):
        basic.metrics(case, t)
