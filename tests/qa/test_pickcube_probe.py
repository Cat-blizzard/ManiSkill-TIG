"""Inject replay and evidence faults without loading either optional integration branch."""

import json
from pathlib import Path

import numpy as np
import pytest

from tools.qa import pickcube as probe


def test_exact_replays_detect_internal_drift_and_event_changes() -> None:
    """Flag both a difference between builds and a defect shared by every build."""
    values = np.zeros((3, 2), dtype=np.bool_)
    changed = values.copy()
    changed[1, 1] = True
    assert probe._measure(values, values, True)["status"] == "pass"
    assert probe._measure(values, changed, True)["status"] == "fail"
    assert probe._measure(changed, changed, True)["status"] == "fail"


def test_cuda_uses_matching_coordinates() -> None:
    """Large variation in one world cannot absorb a repeatable shift in another."""
    a = np.array([[100, 0], [0, 0], [1, 0]], np.float32)
    b = a[::-1].copy()
    report = probe._measure(a, b, False)
    assert report["status"] == "pass"
    assert report["repeat_max"] == [100, 100]
    assert report["paired_max"] == 99
    b[:, 1] += 1e-6
    report = probe._measure(a, b, False)
    assert report["status"] == "review"
    assert report["disjoint_count"] == 1
    assert report["gap_max"] == pytest.approx(1e-6)


def test_invalid_arrays_cannot_pass_by_broadcasting() -> None:
    """Reject missing repetitions, nonfinite values and incompatible shape or precision."""
    a = np.zeros((3, 2), np.float32)
    for bad in (a[:, :1], a[:2], a.astype(np.float64), a + np.nan):
        with pytest.raises(ValueError):
            probe._measure(a, bad, False)


@pytest.mark.parametrize(
    "device,field,expected",
    [
        ("cpu", "reward", 1),
        ("cuda", "reward", 2),
        ("cuda", "clock", 1),
        ("cuda", "terminated", 1),
        ("cpu", None, 0),
    ],
)
def test_joint_only_regression(
    tmp_path: Path, device: str, field: str | None, expected: int
) -> None:
    """Expose a failure that only appears with assets and vision enabled together."""
    for case in "ABCD":
        dest = tmp_path / case
        dest.mkdir()
        runtime = {"env_id": "PickCube-v1"}
        if case in "CD":
            runtime["vision"] = "newton"
            np.savez(dest / "frames.npz", rgb=np.zeros((2, 3), dtype=np.uint8))
        if case in "BD":
            (dest / "assets.json").write_text("{}", encoding="utf-8")
        arrays = {
            key: np.zeros((3, 5, 2), dtype=np.float32)
            for key in (*probe.CONTINUOUS, "clock", "elapsed")
        }
        for key in ("terminated", "truncated", "success"):
            arrays[key] = np.zeros((3, 3, 2), dtype=np.bool_)
        if case == "D" and field:
            arrays[field][:, 1, 0] = 1
        np.save(dest / "actions.npy", np.zeros((3, 2, 8), dtype=np.float32))
        np.savez(dest / "trajectory.npz", **arrays)
        probe._save(
            dest / "runtime.json",
            {
                "device": device,
                "case": case,
                "runtime": runtime,
                "seeds": probe.SEEDS,
                "sha256": {p.name: probe._digest(p) for p in dest.iterdir()},
            },
        )
    assert probe._compare(device, tmp_path) == expected
    result = json.loads((tmp_path / "comparison.json").read_text(encoding="utf-8"))
    assert result["status"] == ("pass", "fail", "review")[expected]
    if field:
        assert result["pairs"]["AC"][field]["status"] == "pass"
        assert result["pairs"]["AD"][field]["status"] == result["status"]
    (tmp_path / "D" / "trajectory.npz").write_bytes(b"corrupt")
    with pytest.raises(AssertionError, match="trajectory.npz"):
        probe._compare(device, tmp_path)
    result = json.loads((tmp_path / "comparison.json").read_text(encoding="utf-8"))
    assert result["status"] == "incomplete"
