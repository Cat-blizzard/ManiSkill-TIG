"""Inject replay and evidence faults without loading either optional integration branch."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from tools.qa import pickcube as probe


def test_rebuild_tracks_only_the_visual_binding() -> None:
    """Keep prior cores valid and preserve the original generation as evidence."""
    native = {"solver": "mj_warp"}
    legacy = {**native, "vision": {"width": 80}}
    initial = {**native, "vision": {"width": 80, "binding_generation": 1}}
    rebuilt = {**native, "vision": {"width": 80, "binding_generation": 2}}
    probe._check_rebuild(native, native.copy())
    probe._check_rebuild(legacy, legacy.copy())
    probe._check_rebuild(initial, rebuilt)
    assert initial["vision"] == {"width": 80, "binding_generation": 1}
    for before, after in (
        (legacy, rebuilt),
        (initial, legacy),
        (initial, native),
        (initial, {**rebuilt, "solver": "steel"}),
        (initial, {**rebuilt, "extra": 1}),
        (initial, {**native, "vision": {"width": 81, "binding_generation": 2}}),
    ):
        with pytest.raises(AssertionError):
            probe._check_rebuild(before, after)


@pytest.mark.parametrize(
    "first,second", [(0, 1), (2, 3), (1, 1), (1, 3), (True, 2), (1, 2.0)]
)
def test_reject_invalid_binding_generations(first: int, second: int | float) -> None:
    """Only integer generations one and two are valid for a single rebuild."""
    with pytest.raises(AssertionError):
        probe._check_rebuild(
            {"vision": {"binding_generation": first}},
            {"vision": {"binding_generation": second}},
        )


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
    a = np.array([[100, 0], [0, 0], [1, 0], [2, 0]], np.float32)
    b = a[[1, 0, 2, 3]]
    report = probe._measure(a, b, False)
    assert report["status"] == "pass"
    assert report["repeat_max"] == [100, 100]
    assert report["paired_max"] == 100
    b[:, 1] += 1e-6
    report = probe._measure(a, b, False)
    assert report["status"] == "review"
    assert report["disjoint_count"] == 1
    assert report["gap_max"] == pytest.approx(1e-6)


@pytest.mark.parametrize("mode", ["restored", "rebuilt"])
def test_replay_cannot_widen_controls(mode: str) -> None:
    """A shared replay defect needs review even if every combination is identical."""
    values = np.array([[1], [2], [1], [1]], np.float32)
    values[probe.MODES["cuda"].index(mode)] = 50
    report = probe._measure(values, values, False)
    assert report["status"] == "review"
    assert report["repeat_max"] == [1, 1]
    assert report["outside_controls"][mode] == [1, 1]


def test_invalid_arrays_cannot_pass_by_broadcasting() -> None:
    """Reject missing repetitions, nonfinite values and incompatible shape or precision."""
    a = np.zeros((4, 2), np.float32)
    for bad in (a[:, :1], a[:2], a.astype(np.float64), a + np.nan):
        with pytest.raises(ValueError):
            probe._measure(a, bad, False)
    with pytest.raises(ValueError, match="independent reset"):
        probe._measure(a[:3], a[:3], False)


def test_rejected_pose_keeps_evidence_and_strict_cloud_check() -> None:
    """Keep the raw wrist matrix and reject a mismatched cloud even on API failure."""
    transform = np.stack([np.eye(4, dtype=np.float32)] * 2)
    transform[0, 0, 0] = 1.000002
    cal = SimpleNamespace(
        near=0.01,
        far=2.0,
        unproject=Mock(side_effect=ValueError("invalid camera pose")),
        rays=Mock(return_value=np.array([[1.0, 0, 1.0]])),
    )
    frame = SimpleNamespace(
        camera=SimpleNamespace(intrinsics=cal),
        camera_to_world=SimpleNamespace(numpy=lambda: transform),
        time=0.05,
    )
    native = SimpleNamespace(
        scene=SimpleNamespace(physics_sim=SimpleNamespace(sim_time=0.05)),
        elapsed_steps=np.array([2, 3]),
    )
    env = SimpleNamespace(
        capture=lambda: {"front": frame, "wrist": frame},
        env=native,
        labels={"cube": 1},
    )
    images = {
        key: np.zeros((2, 60, 80, width), dtype=dtype)
        for key, (width, dtype) in probe.CHANNELS.items()
    }
    for channel in ("rgb", "depth", "segmentation"):
        images[channel][:, 0, 0] = 1
    images["pointcloud"][:, 0, 0] = [[transform[0, 0, 0], 0, 1], [1, 0, 1]]
    obs = {"sensor_data": {"front": images, "wrist": images}}
    errors: list[probe.CameraError] = []
    probe._images(env, obs, errors)
    assert len(errors) == 4
    assert errors[2]["camera"] == "wrist" and errors[2]["world"] == 0
    assert errors[2]["orthogonality_error"] > 2e-6
    np.testing.assert_array_equal(errors[2]["camera_to_world"], transform[0])
    images["pointcloud"][0, 0, 0, 0] += 3e-6
    with pytest.raises(AssertionError):
        probe._images(env, obs, [])


@pytest.mark.parametrize(
    "device,field,expected",
    [
        ("cpu", "reward", 1),
        ("cuda", "reward", 2),
        ("cuda", "clock", 1),
        ("cuda", "terminated", 1),
        ("cpu", "unproject", 1),
        ("cpu", None, 0),
    ],
)
def test_joint_only_regression(
    tmp_path: Path, device: str, field: str | None, expected: int
) -> None:
    """Expose a failure that only appears with assets and vision enabled together."""
    n = len(probe.MODES[device])
    for case in "ABCD":
        dest = tmp_path / case
        dest.mkdir()
        runtime = {"env_id": "PickCube-v1"}
        bad_pose = case == "D" and field == "unproject"
        if case in "CD":
            runtime["vision"] = "newton"
            np.savez(dest / "frames.npz", rgb=np.zeros((2, 3), dtype=np.uint8))
            errors: dict[str, list[dict[str, str]]] = {
                mode: [] for mode in probe.MODES[device]
            }
            if bad_pose:
                errors["original"].append({"camera": "wrist"})
            probe._save(dest / "camera-errors.json", errors)
        if case in "BD":
            (dest / "assets.json").write_text("{}", encoding="utf-8")
        arrays: probe.Arrays = {
            key: np.zeros((n, 5, 2), dtype=np.float32)
            for key in (*probe.CONTINUOUS, "clock", "elapsed")
        }
        for key in ("terminated", "truncated", "success"):
            arrays[key] = np.zeros((n, 3, 2), dtype=np.bool_)
        if case == "D" and field and not bad_pose:
            arrays[field][:, 1, 0] = 1
        np.save(dest / "actions.npy", np.zeros((3, 2, 8), dtype=np.float32))
        np.savez(dest / "trajectory.npz", allow_pickle=False, **arrays)
        probe._save(
            dest / "runtime.json",
            {
                "device": device,
                "case": case,
                "camera_errors": int(bad_pose),
                "status": "fail" if bad_pose else "pass",
                "runtime": runtime,
                "seeds": probe.SEEDS,
                "modes": probe.MODES[device],
                "clock_origin_ticks": [0, 12, 0, 0] if device == "cuda" else [0] * 3,
                "sha256": {p.name: probe._digest(p) for p in dest.iterdir()},
            },
        )
    assert probe._compare(device, tmp_path) == expected
    result = json.loads((tmp_path / "comparison.json").read_text(encoding="utf-8"))
    assert result["status"] == ("pass", "fail", "review")[expected]
    if field == "unproject":
        assert result["trajectory_status"] == "pass"
        assert result["camera_errors"] == {"C": 0, "D": 1}
    elif field:
        assert result["pairs"]["AC"][field]["status"] == "pass"
        assert result["pairs"]["AD"][field]["status"] == result["status"]
    (tmp_path / "D" / "trajectory.npz").write_bytes(b"corrupt")
    with pytest.raises(AssertionError, match="trajectory.npz"):
        probe._compare(device, tmp_path)
    result = json.loads((tmp_path / "comparison.json").read_text(encoding="utf-8"))
    assert result["status"] == "incomplete"
