# Layer 4's bookkeeping: rotation angles, the reference world's trajectory and the
# spread over worlds, bitwise comparison, first differing step and bounds.

import math
from typing import Any, cast

import numpy as np
import pytest

from benchmarks.layers import determinism
from benchmarks.scenes.determinism import CHECK_STEPS, STEPS


def _quat_z(angle: float) -> list[float]:
    return [0.0, 0.0, math.sin(angle / 2), math.cos(angle / 2)]


def test_rotation_angle_is_accurate_for_tiny_angles() -> None:
    a = np.array([_quat_z(0.3)])
    for angle in (1e-9, 1e-6, 0.5):
        b = np.array([_quat_z(0.3 + angle)])
        assert math.isclose(determinism.rotation_angle(a, b)[0], angle, rel_tol=1e-6)
    # q and -q are the same rotation.
    assert determinism.rotation_angle(a, -a)[0] == 0.0


def _trajectory(
    worlds: int, seed: int = 0
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    rng = np.random.default_rng(seed)
    qpos = [rng.normal(size=(worlds, 9)).astype(np.float32) for _ in range(STEPS + 1)]
    pose = np.tile(np.array([0.1, 0.2, 0.3, *_quat_z(0.2)], np.float32), (worlds, 2, 1))
    bodies = [pose.copy() for _ in range(STEPS + 1)]
    return qpos, bodies


def test_summary_keeps_the_reference_world_and_measures_the_spread() -> None:
    qpos, bodies = _trajectory(3)
    for q in qpos:
        q[0] = q[1]
        q[2] = q[1]
    qpos[7][2, 8] += 1e-3  # a finger of world 2
    bodies[9][0, 1, :3] += [3e-4, 0.0, 4e-4]  # a cube of world 0
    summary = determinism.summarize(qpos, bodies, reference_world=1)
    assert np.array_equal(summary["qpos"], np.stack(qpos)[:, 1])
    assert summary["spread_joint_rad"].max() == 0.0
    assert np.flatnonzero(summary["spread_finger_m"]).tolist() == [7]
    assert math.isclose(summary["spread_finger_m"][7], 1e-3, rel_tol=1e-3)
    assert np.flatnonzero(summary["spread_body_m"]).tolist() == [9]
    assert math.isclose(summary["spread_body_m"][9], 5e-4, rel_tol=1e-3)
    row = determinism.spread("identical", summary)
    assert row.bitwise is False and row.first_step == 7


def test_comparison_finds_the_first_differing_step_and_the_bounds() -> None:
    qpos, bodies = _trajectory(1)
    a = determinism.summarize(qpos, bodies, reference_world=0)
    assert determinism.compare("same", a, a).bitwise is True
    b = {k: v.copy() for k, v in a.items()}
    b["qpos"][10:, 3] += 2e-6  # an arm joint from step 10 on
    b["bodies"][60:, 1, 3:] = _quat_z(0.2 + 1e-5)
    # The float32 difference actually stored, not 2e-6 (float32 steps are ~1e-7).
    stored = abs(float(b["qpos"][10, 3]) - float(a["qpos"][10, 3]))
    row = determinism.compare("differs", a, b)
    assert row.bitwise is False and row.first_step == 10
    assert row.at[1]["joint_rad"] == 0.0
    assert row.at[10]["joint_rad"] == stored
    assert math.isclose(stored, 2e-6, rel_tol=0.25)
    assert row.at[10]["body_rad"] == 0.0
    assert math.isclose(row.at[60]["body_rad"], 1e-5, rel_tol=1e-2)
    assert sorted(row.at) == list(CHECK_STEPS)


def test_bitwise_comparison_distinguishes_equivalent_rotations_and_signed_zero() -> (
    None
):
    qs, bs = _trajectory(2)
    for q in qs:
        q[1] = q[0]
    qs[1][0, 0], qs[1][1, 0] = 0.0, -0.0
    bs[2][1, :, 3:] *= -1
    a = determinism.summarize(qs, bs, reference_world=0)
    b = determinism.summarize(qs, bs, reference_world=1)
    for row in (determinism.spread("worlds", a), determinism.compare("runs", a, b)):
        assert row.bitwise is False and row.first_step == 1
        assert row.at[1]["joint_rad"] == 0
    assert not a["worlds_bitwise_equal"][2]  # geometrically equivalent quaternions


def test_nonfinite_nonreference_world_makes_determinism_check_fail() -> None:
    qs, bs = _trajectory(3)
    qs[12][2, 0] = float("nan")
    a = determinism.summarize(qs, bs, reference_world=0)
    assert a["first_nonfinite"].tolist() == [-1, -1, 12]
    for row in (determinism.spread("worlds", a), determinism.compare("runs", a, a)):
        assert row.bitwise is None
        check = determinism._validity_check("D1", [row])
        assert check.status == "exceeds" and "world 2 at step 12" in check.detail


def test_legacy_rows_do_not_certify_raw_equality() -> None:
    old: dict[str, Any] = {"name": "old", "bitwise": True, "first_step": None, "at": {}}
    row = determinism.row_from_json(old)
    assert "legacy numeric" in " ".join(determinism.table([row]))
    assert determinism._validity_check("old", [row]).status == "recorded"


def test_unpowered_panda_remains_finite_in_all_perturbed_worlds() -> None:
    from benchmarks.scenes.determinism import d1

    summary, _ = determinism.record_ms4(d1(), determinism.SAME, "cpu")
    np.testing.assert_array_equal(summary["first_nonfinite"], np.full(16, -1))


def test_first_velocity_failure_preserves_joint_and_contact_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import warp as wp

    from benchmarks.scenes.determinism import d1
    from mani_skill.sim.newton.entities.articulation import NewtonArticulation

    real_get = NewtonArticulation.get_qvel

    def read_with_invalid_velocity(robot: NewtonArticulation) -> wp.array[Any]:
        """Inject one invalid component into a detached sample on the original device."""
        value = real_get(robot)
        qd = cast(np.ndarray[Any, Any], value.numpy()).copy()
        qd[1, 2] = np.nan
        return wp.array(qd, dtype=value.dtype, device=cast("wp.Device", value.device))

    monkeypatch.setattr(determinism, "STEPS", 1)
    monkeypatch.setattr(NewtonArticulation, "get_qvel", read_with_invalid_velocity)
    trace, _ = determinism.record_ms4(d1(), determinism.Run("diagnostic", 2), "cpu")
    np.testing.assert_array_equal(trace["first_nonfinite"], [-1, 0])
    assert np.isnan(trace["first_failure_world_1_qvel"][2])
    assert np.isfinite(trace["first_failure_world_1_qpos"]).all()
    assert trace["first_failure_world_1_contact_geom"].shape == (0, 2)
