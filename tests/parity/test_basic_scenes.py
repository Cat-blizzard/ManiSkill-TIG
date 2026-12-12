# Checks layer 2's first scenes (benchmarks/scenes/basic.py): the reference solutions
# and metrics, MS4 on the CPU against its tolerances, and the differences the report
# explains (benchmarks/layers/basic.py KNOWN), so that a change in them is noticed.

import math
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import warp as wp

from benchmarks.layers import contact_frequency
from benchmarks.layers.basic import KNOWN, CaseResult, _check, limit, slug
from benchmarks.report import REFERENCE_DIR, Context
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
    spin = float(np.linalg.norm(np.asarray(trajectory.w[-1, 0], dtype=np.float64)))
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
@pytest.mark.parametrize(
    ("angle", "initial_speed"),
    [(25, 0), (30, 0), (35, 0), (45, 0), pytest.param(45, 2, id="downhill-exit")],
)
def test_opt_in_sliding_on_a_fixed_surface(
    angle: int, initial_speed: int, device: str
) -> None:
    if device == "cuda" and not wp.is_cuda_available():
        pytest.skip("CUDA is not available")
    case = basic.incline_case(angle)
    if initial_speed:
        velocity = tuple(initial_speed * float(axis) for axis in basic.downhill(angle))
        case = replace(case, start_velocity={"cube": (*velocity, 0, 0, 0)})
    cfg = NewtonSimConfig(collide_every_substep=True, correct_static_surface_slip=True)
    trace = basic.run_ms4(case, 2, device, cfg)
    values = basic.metrics(case, trace)
    column = "ms4_cpu" if device == "cpu" else "ms4_gpu_1"
    check = _check(CaseResult(case, {column: values}, None))
    assert check.status == "pass", check.detail
    if initial_speed:
        furthest = float((trace.p[:, 0] @ basic.downhill(angle)).max())
        assert furthest > basic.INCLINE_HALF[0] + math.sqrt(3) * basic.HALF


def test_lateral_throw_off_incline_fails() -> None:
    # Match the analytical downhill acceleration while throwing the cube to the left.
    case = replace(
        basic.incline_case(35, (0.01, 0.01)),
        start_velocity={"cube": (0, -1, 0, 0, 0, 0)},
    )
    trace = basic.run_ms4(case, 1, "cpu")
    values = basic.metrics(case, trace)
    for key in ("incline_acceleration", "incline_tilt_deg"):
        assert values[key] <= limit(case, key)
    check = _check(CaseResult(case, {"ms4_cpu": values}, None))
    assert check.status == "exceeds" and "incline_bad_exit" in check.detail


def test_early_lateral_throw_is_scored_without_a_fit() -> None:
    case = replace(
        basic.incline_case(35, (0.01, 0.01)),
        start_velocity={"cube": (0, -4, 0, 0, 0, 0)},
    )
    trace = basic.run_ms4(case, 1, "cpu")
    numbers = basic.metrics(case, trace)
    assert numbers.keys() == {"incline_bad_exit", "incline_slide_m", "incline_tilt_deg"}
    check = _check(CaseResult(case, {"ms4_cpu": numbers}, None))
    assert check.status == "exceeds" and "incline_bad_exit" in check.detail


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


def test_incline_check_scores_acceleration_when_first_column_has_no_fit() -> None:
    case = basic.incline_case(35)
    result = CaseResult(
        case,
        {
            "ms4_cpu": {"incline_bad_exit": 1},
            "ms4_gpu_1": {"incline_acceleration": 0.1},
        },
        None,
    )
    check = _check(result)
    assert check.status == "exceeds"
    assert "incline_bad_exit on MS4 CPU" in check.detail
    assert "incline_acceleration on MS4 GPU 1" in check.detail


def test_nonfinite_basic_trajectory_cannot_pass() -> None:
    case = basic.fall_case()
    t = _still(case, np.zeros((1, 3)))
    t.p[1, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite p"):
        basic.metrics(case, t)


def _analytic_incline_slide(case: basic.BasicCase) -> basic.Trajectory:
    t = _still(case, np.zeros((1, 3)))
    s = (
        0.5
        * basic.slide_acceleration(case)
        * (np.arange(case.steps + 1) / basic.CONTROL_FREQ) ** 2
    )
    t.p[:, 0] = basic._incline_start(case.angle_deg) + s[:, None] * basic.downhill(
        case.angle_deg
    )
    t.q[:, 0] = basic.slope_rotation(case.angle_deg)
    return t


def test_incline_acceleration_excludes_flight_after_leaving_side_edge() -> None:
    case = basic.incline_case(35)
    t = _analytic_incline_slide(case)
    t.p[40:, 0, 1] = 1.0
    t.p[40:, 0, 2] -= 15.0
    numbers = basic.metrics(case, t)
    check = _check(CaseResult(case, {"ms4_cpu": numbers}, None))
    assert numbers["incline_acceleration"] < 1e-4
    assert numbers["incline_slide_m"] == pytest.approx(
        0.5 * basic.slide_acceleration(case) * (39 / basic.CONTROL_FREQ) ** 2,
        abs=1e-6,
    )
    assert check.status == "exceeds" and "incline_bad_exit" in check.detail


def test_incline_rejects_a_short_trajectory_without_a_bad_exit() -> None:
    case = replace(basic.incline_case(35), steps=2)
    t = _analytic_incline_slide(case)
    with pytest.raises(ValueError, match="on-slope frames"):
        basic.metrics(case, t)


def test_contact_frequency_reports_an_incline_with_no_fit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    case = basic.incline_case(35)
    normal = _analytic_incline_slide(case)
    side_exit = _analytic_incline_slide(case)
    side_exit.p[8:, 0, 1] = 1.0

    def run_ms3(*_: object) -> basic.Trajectory:
        return normal

    def run_ms4(
        _case: basic.BasicCase,
        _worlds: int,
        _device: str,
        cfg: NewtonSimConfig | None = None,
    ) -> basic.Trajectory:
        return side_exit if cfg is None else normal

    monkeypatch.setattr(contact_frequency.basic_layer, "run_ms3", run_ms3)
    monkeypatch.setattr(basic, "run_ms4", run_ms4)
    context = Context("full", tmp_path, REFERENCE_DIR, None, False, None)
    lines, check = contact_frequency._basic(context, case)
    assert check.status == "recorded"
    row = next(line for line in lines if line.startswith("| incline_acceleration |"))
    assert row.split("|")[3].strip() == ""


def test_incline_allows_downhill_departure_and_later_flight() -> None:
    case = basic.incline_case(60, (0.0, 0.0))
    t = _analytic_incline_slide(case)
    # The analytical slide clears the downhill edge around 1.5 s. Its subsequent
    # flight can move sideways and below the slope without counting as a side exit.
    t.p[100:, 0, 1] = 1.0
    t.p[100:, 0, 2] -= 15.0
    t.q[100:, 0] = [1, 0, 0, 0]
    numbers = basic.metrics(case, t)
    check = _check(CaseResult(case, {"ms4_cpu": numbers}, None))
    assert numbers["incline_acceleration"] < 1e-4
    assert check.status == "pass", check.detail


def test_incline_allows_partial_side_overhang() -> None:
    case = basic.incline_case(35)
    t = _analytic_incline_slide(case)
    # The center is beyond the side, but half of the half-width is still over it.
    t.p[40:, 0, 1] = basic.INCLINE_HALF[1] + basic.HALF / 2
    numbers = basic.metrics(case, t)
    assert numbers["incline_acceleration"] < 1e-4
    check = _check(CaseResult(case, {"ms4_cpu": numbers}, None))
    assert check.status == "pass", check.detail


@pytest.mark.parametrize("direction", ["uphill", "underside"])
def test_incline_counts_other_ways_of_losing_support(direction: str) -> None:
    case = basic.incline_case(35)
    t = _analytic_incline_slide(case)
    downhill = basic.downhill(case.angle_deg)
    normal = np.array([-downhill[2], 0, downhill[0]])
    t.p[40:, 0] -= 2 * downhill if direction == "uphill" else 0.2 * normal
    numbers = basic.metrics(case, t)
    assert numbers["incline_acceleration"] < 1e-4
    check = _check(CaseResult(case, {"ms4_cpu": numbers}, None))
    assert check.status == "exceeds" and "incline_bad_exit" in check.detail


def test_truncated_stack_trajectory_cannot_report_a_stable_stack() -> None:
    case = basic.stack_case(5)
    t = _still(case, np.zeros((5, 3)))
    t.p = t.p[:1]
    with pytest.raises(ValueError, match="p has shape"):
        basic.metrics(case, t)


@pytest.mark.parametrize("damping", [0.0, 0.05])
def test_steel_free_body_spin_uses_the_configured_damping(damping: float) -> None:
    from mani_skill.sim.newton.steel import SteelSimConfig

    cfg = SteelSimConfig(free_body_angular_damping=damping)
    case = basic.fall_case()
    trace = basic.run_ms4(case, 1, "cpu", cfg)
    ticks = cfg.sim_freq
    final = trace.w[cfg.control_freq, 0, 2]
    expected = basic.FALL_SPIN[2] * (1 - damping / cfg.sim_freq) ** ticks
    assert final == pytest.approx(expected, abs=1e-4)
    if damping == 0:
        assert basic.metrics(case, trace)["fall_rotation"] < 1e-4
