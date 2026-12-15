"""The MS3 readback adapter may reconcile FK only after proving reset isolation."""

import json
from pathlib import Path

import numpy as np
import pytest

from examples.baselines.ppo.physx_state import ResetAudit


@pytest.mark.parametrize("partial", [0, 3])
def test_reset_audits_for_two_roles_survive_close_in_reverse_order(
    tmp_path: Path, partial: int
) -> None:
    train = ResetAudit(cleared_stale_grasps=2, partial_resets=partial)
    evaluation = ResetAudit(cleared_stale_grasps=6, partial_resets=partial)
    evaluation.save(tmp_path, role="eval")
    train.save(tmp_path, role="train")
    for role, count in (("train", 2), ("eval", 6)):
        path = tmp_path / f"physx_{role}_reset_audit.json"
        record = json.loads(path.read_text())
        assert record["cleared_stale_grasps"] == count
        assert record["partial_resets"] == partial


def _sibling():
    # On a 1024-world grid a 1 ULP reread at 80 m is 7.6 micrometres.
    obs = np.zeros((2, 42), np.float32)
    obs[:, 19] = 0.03
    obs[:, 29] = 0.085
    obs[:, 36] = obs[:, 29] - obs[:, 19]
    new = obs.copy()
    new[0] = 1
    new[1, 19] += np.spacing(np.float32(80))
    new[1, 36] = new[1, 29] - new[1, 19]
    state = np.zeros((2, 60), np.float32)
    after = state.copy()
    after[0] = 2.0
    return (
        obs,
        new,
        np.array([False, True]),
        state,
        after,
        np.array([[0, 0, 0], [80, 0, 0]], dtype=np.float32),
    )


def test_only_identical_physics_can_reuse_tcp() -> None:
    data = _sibling()
    audit = ResetAudit()
    audit.reconcile(*data)
    np.testing.assert_array_equal(data[1][1], data[0][1])
    assert np.all(data[1][0] == 1)
    assert audit.partial_resets == 1 and audit.reread_worlds == 1
    assert 7e-6 < audit.max_position_difference_m < 8e-6


@pytest.mark.parametrize(
    ("array", "col", "delta", "error"),
    [
        (4, 10, 1e-8, "physical state"),
        (1, 18, 1, "observation changed"),
        (1, 36, 0.2, "inconsistent"),
        (1, 23, 0.01, "precision"),
    ],
)
def test_reset_cannot_hide_other_changes(
    array: int, col: int, delta: float, error: str
) -> None:
    data = _sibling()
    data[array][1, col] += delta
    before = data[1].copy()
    with pytest.raises(RuntimeError, match=error):
        ResetAudit().reconcile(*data)
    np.testing.assert_array_equal(before, data[1])


def test_reject_large_coherent_change_in_derived_pose():
    data = _sibling()
    new = data[1]
    new[1, 19] += 0.001
    new[1, 36] = new[1, 29] - new[1, 19]
    with pytest.raises(RuntimeError, match="precision"):
        ResetAudit().reconcile(*data)


def test_reset_invalidates_only_selected_contact_samples():
    obs = np.zeros((3, 42), dtype=np.float32)
    obs[:, 18] = 1.0
    audit = ResetAudit()
    audit.begin_episode(obs, np.array([True, False, True]))
    np.testing.assert_array_equal(obs[:, 18], [1.0, 0.0, 1.0])
    assert audit.cleared_stale_grasps == 1
    audit.begin_episode(obs, np.zeros(3, dtype=bool))
    assert not obs[:, 18].any()
    assert audit.cleared_stale_grasps == 3
