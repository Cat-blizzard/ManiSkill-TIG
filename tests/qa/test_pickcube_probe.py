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
        numpy=lambda: images,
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
    _record(tmp_path, device, field)
    assert probe.compare_cases(device, tmp_path) == expected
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
        probe.compare_cases(device, tmp_path)
    result = json.loads((tmp_path / "comparison.json").read_text(encoding="utf-8"))
    assert result["status"] == "incomplete"


def _record(tmp_path: Path, device: str, field: str | None = None) -> None:
    n = len(probe.MODES[device])
    for case in "ABCD":
        dest = tmp_path / case
        dest.mkdir()
        runtime: dict[str, object] = {"env_id": "PickCube-v1"}
        bad_pose = case == "D" and field == "unproject"
        if case in "CD":
            runtime["vision"] = {"renderer": "newton"}
            frames: probe.Arrays = {"hand_pose": np.zeros((n, 5, 2, 7), np.float32)}
            frames["hand_pose"][..., -1] = 1
            for name in ("front", "wrist"):
                for channel, (width, dtype) in probe.CHANNELS.items():
                    frames[f"{name}_{channel}"] = np.zeros(
                        (n, 5, 2, 60, 80, width), dtype
                    )
                poses = np.broadcast_to(np.eye(4), (n, 5, 2, 4, 4))
                frames[f"{name}_camera_to_world"] = poses.astype(np.float32)
                frames[f"{name}_expected"] = poses
            np.savez_compressed(dest / "frames.npz", allow_pickle=False, **frames)
            errors: dict[str, list[dict[str, str]]] = {
                mode: [] for mode in probe.MODES[device]
            }
            if bad_pose:
                errors["original"].append({"camera": "wrist"})
            probe._save(dest / "camera-errors.json", errors)
        if case in "BD":
            (dest / "assets.json").write_text("{}", encoding="utf-8")
        arrays: probe.Arrays = {
            "state": np.zeros((n, 5, 2, 42), np.float32),
            "body_q": np.zeros((n, 5, 36, 7), np.float32),
            "body_qd": np.zeros((n, 5, 36, 6), np.float32),
            "joint_q": np.zeros((n, 5, 46), np.float32),
            "joint_qd": np.zeros((n, 5, 42), np.float32),
            "clock": np.zeros((n, 5), np.float64),
            "elapsed": np.zeros((n, 5, 2), np.int64),
            "reward": np.zeros((n, 3, 2), np.float32),
        }
        for key in ("terminated", "truncated", "success"):
            arrays[key] = np.zeros((n, 3, 2), dtype=np.bool_)
        arrays["clock"][:] = np.array([0, 4, 4, 8, 12]) * (1 / 240)
        arrays["elapsed"][:] = [[0, 0], [1, 1], [0, 1], [1, 2], [2, 3]]
        arrays["truncated"][:, -1, 1] = True
        # Zero arm speed and TCP at the object. Only world 0 starts at the goal.
        state = arrays["state"]
        state[..., 26] = state[..., 39] = 0.1
        state[:, :2, 0, 26] = state[:, :2, 0, 39] = 0
        arrays["success"][:, 0, 0] = arrays["terminated"][:, 0, 0] = True
        arrays["reward"][:] = 0.2
        arrays["reward"][:, 0, 0] = 1
        if case == "D" and field == "reward":
            # A genuine reward change follows a different TCP, including on CUDA.
            state[:, 3, :, 19] = 2
            state[:, 3, :, 36] = -2
            arrays["reward"][:, 1] = 0
        elif case == "D" and field and not bad_pose:
            arrays[field][:, 1] = 1
        np.save(dest / "actions.npy", probe.fixed_actions())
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
                "camera_boundaries": [
                    "initial",
                    "step1",
                    "partial_reset",
                    "step2",
                    "step3",
                ],
                "modes": probe.MODES[device],
                "clock_origin_ticks": [0, 12, 0, 0] if device == "cuda" else [0] * 3,
                "sha256": {p.name: probe.file_sha256(p) for p in dest.iterdir()},
            },
        )


def _replace(folder: Path, name: str, arrays: probe.Arrays) -> None:
    np.savez_compressed(folder / name, allow_pickle=False, **arrays)
    meta = json.loads((folder / "runtime.json").read_text())
    meta["sha256"][name] = probe.file_sha256(folder / name)
    probe._save(folder / "runtime.json", meta)


@pytest.mark.parametrize(
    "device,mode,boundary,channel,drift,verdict",
    [
        ("cpu", "original", "step1", "front_rgb", False, "fail"),
        ("cpu", "restored", "partial_reset", "wrist_depth", False, "fail"),
        ("cpu", "rebuilt", "step3", "wrist_segmentation", False, "fail"),
        ("cuda", "reset", "step2", "front_rgb", False, "fail"),
        ("cuda", "rebuilt", "step3", "front_rgb", True, "review"),
        ("cuda", "original", "step1", "wrist_segmentation", True, "review"),
    ],
)
def test_report_changed_late_pixels(
    tmp_path: Path,
    device: str,
    mode: str,
    boundary: str,
    channel: str,
    drift: bool,
    verdict: str,
) -> None:
    """Expose late C/D divergence even if the evidence files have matching receipts."""
    _record(tmp_path, device)
    target = tmp_path / "D"
    i = probe.MODES[device].index(mode)
    j = ["initial", "step1", "partial_reset", "step2", "step3"].index(boundary)
    with np.load(target / "frames.npz") as saved:
        frames = dict(saved)
    frames[channel][i, j, 1, 0, 0, 0] += 1
    _replace(target, "frames.npz", frames)
    if drift:
        with np.load(target / "trajectory.npz") as trajectory:
            trace = dict(trajectory)
        trace["body_q"][i, j, -1, 0] += 1e-5
        trace["state"][i, j, 1, 0] += 1e-5
        _replace(target, "trajectory.npz", trace)
    assert probe.compare_cases(device, tmp_path) == (1 if verdict == "fail" else 2)
    result = json.loads((tmp_path / "comparison.json").read_text())
    assert result["status"] == result["frame_status"] == verdict
    row = result["frames"][mode][boundary]
    assert row["status"] == verdict
    assert row["C"] != row["D"] and channel in row["changed"]
    assert row["changed"][channel] == [0, 1]
    assert result["semantic_status"] == ("pass" if drift else "fail")
    if drift:
        assert result["numeric_status"] == "review"


@pytest.mark.parametrize(
    "fault", ["missing", "nonfinite", "wrong_shape", "wrong_modes"]
)
def test_jointly_corrupt_timeline_cannot_pass(tmp_path: Path, fault: str) -> None:
    """Identical C/D corruption must not disappear behind identical hashes."""
    _record(tmp_path, "cpu")
    for case in "CD":
        folder = tmp_path / case
        with np.load(folder / "frames.npz") as saved:
            frames = dict(saved)
        if fault == "missing":
            del frames["wrist_rgb"]
        elif fault == "nonfinite":
            frames["wrist_expected"][2, 4, 0, 0, 0] = np.nan
        elif fault == "wrong_shape":
            frames["front_rgb"] = frames["front_rgb"][:, :1]
        else:
            meta = json.loads((folder / "runtime.json").read_text())
            meta["modes"].reverse()
            probe._save(folder / "runtime.json", meta)
        _replace(folder, "frames.npz", frames)
    with pytest.raises(ValueError):
        probe.compare_cases("cpu", tmp_path)
    assert (
        json.loads((tmp_path / "comparison.json").read_text())["status"] == "incomplete"
    )


def test_cuda_grasp_is_discrete_even_inside_float_state(tmp_path: Path) -> None:
    _record(tmp_path, "cuda")
    target = tmp_path / "D"
    with np.load(target / "trajectory.npz") as trajectory:
        trace = dict(trajectory)
    trace["state"][-1, 4, 0, 18] = 1
    _replace(target, "trajectory.npz", trace)
    assert probe.compare_cases("cuda", tmp_path) == 1
    result = json.loads((tmp_path / "comparison.json").read_text())
    assert result["semantic_status"] == "fail"
    assert result["pairs"]["AD"]["is_grasped"]["status"] == "fail"


@pytest.mark.parametrize(
    "fault",
    [
        "body_q",
        "reward",
        "dtype",
        "clock",
        "elapsed",
        "truncated",
        "success",
        "actions",
    ],
)
def test_all_cases_can_share_the_same_bad_recording(tmp_path: Path, fault: str) -> None:
    """Equal hashes across cases do not establish a complete, coherent trajectory."""
    _record(tmp_path, "cpu")
    for case in "ABCD":
        folder = tmp_path / case
        if fault == "actions":
            path = folder / "actions.npy"
            np.save(path, np.load(path)[:1])
            meta = json.loads((folder / "runtime.json").read_text())
            meta["sha256"][path.name] = probe.file_sha256(path)
            probe._save(folder / "runtime.json", meta)
            continue
        with np.load(folder / "trajectory.npz") as f:
            trace = dict(f)
        if fault in ("body_q", "reward"):
            trace[fault] = trace[fault][:, :1]
        elif fault == "dtype":
            trace["success"] = trace["success"].astype(np.int32)
        elif fault == "elapsed":
            trace["elapsed"][:, 2, 0] = 1
        elif fault == "clock":
            trace["clock"][:] = 0
        elif fault == "success":
            trace["success"][:, 0, 0] = False
        else:
            trace["truncated"][:] = False
        _replace(folder, "trajectory.npz", trace)
    if fault in ("body_q", "reward", "dtype", "actions"):
        with pytest.raises(ValueError, match="invalid (trajectory|actions)"):
            probe.compare_cases("cpu", tmp_path)
    else:
        assert probe.compare_cases("cpu", tmp_path) == 1
        report = json.loads((tmp_path / "comparison.json").read_text())
        assert report["semantic_status"] == "fail"
        assert set(report["protocol_errors"]) == set("ABCD")


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("fault", ["reward", "success_and_termination", "geometry"])
def test_consistent_but_wrong_task_outputs(
    tmp_path: Path, device: str, fault: str
) -> None:
    """Derive the task outcomes even if all A–D files share the same wrong values."""
    _record(tmp_path, device)
    for case in "ABCD":
        directory = tmp_path / case
        with np.load(directory / "trajectory.npz") as archive:
            trace = dict(archive)
        if fault == "reward":
            trace["reward"][:, 1, 0] = np.float32(0.42)
        elif fault == "success_and_termination":
            trace["success"][:] = False
            trace["terminated"][:] = False
        else:
            trace["state"][:, 3, 0, 36] += 0.01
        _replace(directory, "trajectory.npz", trace)
    assert probe.compare_cases(device, tmp_path) == 1
    report = json.loads((tmp_path / "comparison.json").read_text())
    assert report["semantic_status"] == "fail"
    assert set(report["protocol_errors"]) == set("ABCD")


@pytest.mark.parametrize("modes", [3, 4])
def test_recompute_each_transition_in_its_own_replay(modes: int) -> None:
    """Include a moving arm and one grasp, even when replay and step counts match."""
    state = np.zeros((modes, 5, 2, 42), np.float32)
    success = np.ones((modes, 3, 2), np.bool_)
    reward = np.ones((modes, 3, 2), np.float32)
    # Equality at both PickCube success thresholds is inclusive.
    state[:, 1, 0, 26] = state[:, 1, 0, 39] = 0.025
    state[:, 1, 0, 9] = 0.2
    # At step two the object is at the goal but the arm is moving. In
    # replay zero only, grasping contributes two extra points out of five.
    state[:, 3, 1, 9] = 2
    state[0, 3, 1, 18] = 1
    success[:, 1, 1] = False
    reward[:, 1, 1] = 0.2
    reward[0, 1, 1] = 0.6
    trace: probe.Arrays = {"state": state, "reward": reward, "success": success}
    assert probe._task_errors(trace) == []
    reward[0, 1, 1] = 0.2
    assert probe._task_errors(trace) == ["normalized reward from state"]


@pytest.mark.parametrize("repeat", [False, True])
def test_motion_elsewhere_does_not_explain_a_pixel_change(
    tmp_path: Path, repeat: bool
) -> None:
    """World 0 has an altered image while only world 1 moves."""
    _record(tmp_path, "cuda")
    mode = "restored" if repeat else "original"
    index = probe.MODES["cuda"].index(mode)
    for case in "CD" if repeat else "D":
        directory = tmp_path / case
        with np.load(directory / "frames.npz") as camera:
            frames = dict(camera)
        with np.load(directory / "trajectory.npz") as archive:
            trace = dict(archive)
        frames["front_rgb"][index, 1, 0, 16, 20, 1] ^= 1
        trace["body_q"][index, 1, -1, 0] += 1e-5
        _replace(directory, "frames.npz", frames)
        _replace(directory, "trajectory.npz", trace)
    assert probe.compare_cases("cuda", tmp_path) == 1
    report = json.loads((tmp_path / "comparison.json").read_text())
    assert report["semantic_status"] == report["frame_status"] == "fail"
    row = report["frames"][mode]["step1"]
    assert row["status"] == "fail"
    if repeat:
        assert not row["changed"]
        for case in "CD":
            assert row["repeats"][case] == {"front_rgb": [1, 0]}
    else:
        assert row["changed"] == {"front_rgb": [1, 0]}
