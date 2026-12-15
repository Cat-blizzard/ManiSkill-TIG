"""Replay the same PickCube actions in isolated core, asset, vision and joint exports."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Literal, NotRequired, TypedDict

import numpy as np
from numpy.typing import NDArray

ROOT = Path(__file__).resolve().parents[2]
# One cube starts within 6 mm of its goal, the other over 20 cm away.
SEEDS = [2800, 45]
CASES = "ABCD"
PAIRS = ("AB", "AC", "AD", "BD", "CD")
BOUNDARIES = ["initial", "step1", "partial_reset", "step2", "step3"]
CAMERAS = ("front", "wrist")
POSE_ATOL = 2e-6
CHANNELS = {
    "rgb": (3, np.uint8),
    "depth": (1, np.float32),
    "segmentation": (1, np.int32),
    "pointcloud": (3, np.float32),
}
PHYSICS = ("body_q", "body_qd", "joint_q", "joint_qd")
CONTINUOUS = ("state", *PHYSICS, "reward")
DISCRETE = ("clock", "elapsed", "success", "terminated", "truncated", "is_grasped")
MODES = {
    "cpu": ["original", "restored", "rebuilt"],
    "cuda": ["original", "reset", "restored", "rebuilt"],
}

Arrays = dict[str, NDArray[Any]]
Verdict = Literal["pass", "fail", "review"]


class CameraError(TypedDict):
    """Retain each rejected public camera transform at its observation boundary."""

    kind: Literal["unproject", "extrinsics"]
    expected_camera_to_world: NotRequired[list[list[float]]]
    camera: str
    world: int
    time: float
    elapsed: list[int]
    error: str
    camera_to_world: list[list[float]]
    dtype: str
    determinant: float
    orthogonality_error: float


class ReplayMetric(TypedDict):
    """Describe one field in two runs and their same-configuration controls."""

    status: Verdict
    repeat_max: list[float]
    paired_max: float
    disjoint_count: int
    gap_max: float
    outside_controls: dict[str, list[int]]


def _save(path: Path, data: dict[str, Any]) -> None:
    """Write portable readback and reject NaN or infinite summary metrics."""
    path.write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def file_sha256(path: Path) -> str:
    """Bind a file to its producing run."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evidence_files(case: str, out: Path) -> dict[str, str]:
    """Require the complete evidence set for the requested combination."""
    paths = ["actions.npy", "trajectory.npz"]
    if case in "CD":
        paths.extend(["frames.npz", "camera-errors.json"])
    if case in "BD":
        paths.append("assets.json")
    return {name: file_sha256(out / name) for name in paths}


def _physics(raw: Any) -> Arrays:
    """Copy all live rigid and joint poses and velocities before the next mutation."""
    state = raw.scene.physics_sim.state
    return {name: getattr(state, name).numpy().copy() for name in PHYSICS}


def _camera_error(
    raw: Any,
    name: str,
    world: int,
    pose: NDArray[Any],
    message: str,
    expected: NDArray[Any] | None = None,
) -> CameraError:
    rotation = pose[:3, :3].astype(np.float64)
    error: CameraError = {
        "kind": "unproject" if expected is None else "extrinsics",
        "camera": name,
        "world": world,
        "time": raw.scene.physics_sim.sim_time,
        "elapsed": raw.elapsed_steps.tolist(),
        "error": message,
        "camera_to_world": pose.tolist(),
        "dtype": str(pose.dtype),
        "determinant": float(np.linalg.det(rotation)),
        "orthogonality_error": float(np.abs(rotation.T @ rotation - np.eye(3)).max()),
    }
    if expected is not None:
        error["expected_camera_to_world"] = expected.tolist()
    return error


def _physical_poses(raw: Any) -> Arrays:
    """Read the live link before capture. Never derive a mount from renderer metadata."""
    from mani_skill.sim.core.builders.pose_math import quat_normalize, quat_to_matrix
    from mani_skill.vision.pick_cube import pick_cube_cameras

    hand = raw.agent.robot.find_link_by_name("panda_hand").pose.numpy().copy()
    assert hand.shape == (2, 7) and hand.dtype == np.float32 and np.isfinite(hand).all()
    mount = np.broadcast_to(np.eye(4), (2, 4, 4)).copy()
    for world, pose in enumerate(hand):
        x, y, z, w = map(float, pose[3:])
        mount[world, :3, :3] = quat_to_matrix(quat_normalize((x, y, z, w)))
    mount[:, :3, 3] = hand[:, :3]
    fixed, wrist = pick_cube_cameras(80, 60)
    assert fixed.mount is None and wrist.mount == "panda/panda_hand"
    return {
        "hand_pose": hand,
        "front_expected": np.broadcast_to(fixed.pose, mount.shape).copy(),
        "wrist_expected": mount @ wrist.pose,
    }


def _images(env: Any, obs: Any, errors: list[CameraError]) -> Arrays:
    """Check both views against live timing, label and calibrated world XYZ contracts."""
    data: dict[str, Arrays] = {
        name: {key: array.copy() for key, array in channels.items()}
        for name, channels in obs["sensor_data"].items()
    }
    frames = env.capture()
    assert data.keys() == frames.keys() == set(CAMERAS)
    result: Arrays = {}
    for name, images in data.items():
        frame = frames[name]
        assert frame.time == env.env.scene.physics_sim.sim_time
        observed: Arrays = frame.numpy()
        assert images.keys() == observed.keys() == CHANNELS.keys()
        for channel, (width, dtype) in CHANNELS.items():
            array = images[channel]
            assert array.shape == (2, 60, 80, width) and array.dtype == dtype
            assert np.isfinite(array).all()
            np.testing.assert_array_equal(
                array, observed[channel], strict=True, err_msg=f"{name}/{channel}"
            )
            result[f"{name}_{channel}"] = array
        z = images["depth"][..., 0]
        labels: NDArray[np.int32] = images["segmentation"][..., 0]
        assert set(np.unique(labels)) <= {0, *env.labels.values()}
        np.testing.assert_array_equal(z > 0, labels > 0)
        intr = frame.camera.intrinsics
        for value in images.values():
            assert not np.any(value[z == 0])
        poses = frame.camera_to_world.numpy().copy()
        assert (
            poses.shape == (2, 4, 4)
            and poses.dtype == np.float32
            and np.isfinite(poses).all()
        )
        result[f"{name}_camera_to_world"] = poses
        for world, pose in enumerate(poses):
            y, x = np.nonzero(z[world])
            assert len(y) and np.ptp(images["rgb"][world]) > 0
            depth = z[world, y, x]
            assert np.all((depth >= intr.near) & (depth <= intr.far))
            uv = np.column_stack((x, y))
            try:
                xyz = intr.unproject(uv, depth, pose)
            except ValueError as exc:
                # A renderer pose rejected by its own calibration API fails the
                # run. Still test every pixel using the unmodified matrix.
                rotation = pose[:3, :3].astype(np.float64)
                errors.append(_camera_error(env.env, name, world, pose, str(exc)))
                xyz = (intr.rays(uv) * depth[:, None]) @ rotation.T + pose[:3, 3]
            # Same metre-scale geometric check as the vision usage example.
            np.testing.assert_allclose(
                images["pointcloud"][world, y, x], xyz, atol=2e-6, rtol=0
            )
    return result


def _sample(
    env: Any,
    raw: Any,
    obs: Any,
    step: int,
    elapsed: list[int],
    origin_ticks: int,
    errors: list[CameraError],
) -> tuple[Arrays, Arrays]:
    """Sample a committed boundary and verify that camera reads leave physics untouched."""
    state = raw.get_obs()
    assert state.shape == (2, 42) and state.dtype == np.float32
    physical = _physics(raw)
    images: Arrays = {}
    if env is raw:
        np.testing.assert_array_equal(obs, state)
    else:
        expected = _physical_poses(raw)
        images = _images(env, obs, errors)
        images.update(expected)
        for name in CAMERAS:
            for world, pose in enumerate(images[f"{name}_camera_to_world"]):
                reference = expected[f"{name}_expected"][world]
                if not np.allclose(pose, reference, atol=POSE_ATOL, rtol=0):
                    errors.append(
                        _camera_error(
                            raw,
                            name,
                            world,
                            pose,
                            "camera pose disagrees with physics",
                            reference,
                        )
                    )
        for key, value in _physics(raw).items():
            np.testing.assert_array_equal(value, physical[key], err_msg=key)
    clock = raw.scene.physics_sim.sim_time
    if hasattr(raw, "get_observation_clock"):
        boundary = env.get_observation_clock()
        assert boundary == raw.get_observation_clock()
        assert boundary["elapsed_steps"] == elapsed
        assert boundary["sim_time_seconds"] == clock
        assert boundary["physics_steps"] == origin_ticks + 4 * step
    # An ordinary reset leaves the global simulator clock running.
    assert clock == (origin_ticks + 4 * step) * (1 / 240)
    relative = (round(clock * 240) - origin_ticks) * (1 / 240)
    np.testing.assert_array_equal(raw.elapsed_steps, elapsed)
    return dict(
        state=state.copy(),
        **physical,
        clock=np.array(relative),
        elapsed=raw.elapsed_steps.copy(),
    ), images


def _rollout(
    env: Any,
    raw: Any,
    obs: Any,
    actions: NDArray[np.float32],
    origin_ticks: int,
    errors: list[CameraError],
) -> tuple[Arrays, Arrays]:
    """Reset only row zero after step one and drive row one to its time limit."""
    worlds = raw.scene.physics_sim.model.body_world.numpy()
    np.testing.assert_array_equal(worlds, np.repeat([0, 1], len(worlds) // 2))
    initial, images = _sample(env, raw, obs, 0, [0, 0], origin_ticks, errors)
    samples = [initial]
    frames = [images]
    events: list[Arrays] = []
    for step, action in enumerate(actions, 1):
        obs, reward, done, timeout, info = env.step(action.copy())
        elapsed = [1 if step == 1 else step - 1, step]
        sample, views = _sample(env, raw, obs, step, elapsed, origin_ticks, errors)
        samples.append(sample)
        frames.append(views)
        assert reward.shape == (2,) and reward.dtype == np.float32
        assert np.all((reward >= 0) & (reward <= 1))
        np.testing.assert_array_equal(info["elapsed_steps"], elapsed)
        np.testing.assert_array_equal(done, info["success"])
        np.testing.assert_array_equal(timeout, [False, step == 3])
        assert done.dtype == timeout.dtype == np.bool_
        events.append(
            dict(
                reward=reward,
                success=info["success"],
                terminated=done,
                truncated=timeout,
            )
        )
        if step == 1:
            # No explicit seed here. Snapshot restore must recover the per-world RNG.
            reset, _ = env.reset(env_idx=[0])
            partial, updated = _sample(
                env, raw, reset, step, [0, 1], origin_ticks, errors
            )
            samples.append(partial)
            frames.append(updated)
            np.testing.assert_array_equal(partial["state"][1], sample["state"][1])
            assert not np.array_equal(partial["state"][0], sample["state"][0])
            for key in views:
                np.testing.assert_array_equal(updated[key][1], views[key][1])
            if views:
                assert not np.array_equal(
                    updated["wrist_rgb"][0], views["wrist_rgb"][0]
                )
    trace = {
        key: np.stack([row[key] for row in rows])
        for rows in (samples, events)
        for key in rows[0]
    }
    assert all(np.isfinite(a).all() for a in trace.values())
    assert len(frames) == len(samples) == len(BOUNDARIES)
    return trace, {key: np.stack([frame[key] for frame in frames]) for key in images}


def _check_rebuild(initial: dict[str, Any], rebuilt: dict[str, Any]) -> None:
    """Require identical readback except for one successful visual rebind."""
    expected = initial
    vision = initial.get("vision", {})
    if "binding_generation" in vision:
        first = vision["binding_generation"]
        second = rebuilt.get("vision", {}).get("binding_generation")
        assert type(first) is int and first == 1, "invalid initial vision binding"
        assert type(second) is int and second == first + 1, "invalid visual rebind"
        expected = {**initial, "vision": {**vision, "binding_generation": first + 1}}
    assert rebuilt == expected, "unexpected runtime configuration change on rebuild"


def _run(case: str, device: str, out: Path) -> int:
    """Record, restore, then rebuild and replay a short trajectory from disk."""
    from mani_skill import PACKAGE_DIR
    from mani_skill.envs import make

    assert PACKAGE_DIR == ROOT / "mani_skill", PACKAGE_DIR
    out.mkdir(parents=True, exist_ok=True)
    if (out / "runtime.json").exists():
        raise FileExistsError(f"use a fresh output directory: {out}")
    target = "cpu" if device == "cpu" else "cuda:0"

    def build() -> Any:
        """Create a native state task even when a visual policy wrapper is used."""
        return make(
            "PickCube-v1",
            physics_backend=f"newton.mj_warp:{target}",
            obs_mode="state",
            num_envs=2,
            control_mode="pd_joint_delta_pos",
            max_episode_steps=3,
        )

    recorder = None
    if case in "BD":
        from mani_skill.asset_manager import AssetRecorder

        recorder = AssetRecorder()
        raw = recorder.build_environment(build, "panda", "table")
    else:
        raw = build()
    env = raw
    evidence: dict[str, Any] = {"case": case, "device": device, "seeds": SEEDS}
    errors: dict[str, list[CameraError]] = {}
    try:
        if case in "CD":
            from mani_skill.vision.env import VisionEnv
            from mani_skill.vision.pick_cube import pick_cube_cameras

            env = VisionEnv(raw, pick_cube_cameras(80, 60), obs_mode="+".join(CHANNELS))
        obs, info = env.reset(seed=SEEDS)
        np.testing.assert_array_equal(info["success"], [True, False])
        runtime = env.get_runtime_config()
        compiled = runtime["simulation"]["compiled"]
        assert compiled["model_device"] == target
        assert compiled["solver_implementation"] == "SolverMuJoCo"
        if env is not raw:
            assert runtime["vision"]["render_device"] == target
        evidence["runtime"] = runtime
        saved = env.capture_episode()
        actions = fixed_actions()
        np.save(out / "actions.npy", actions)
        results: list[Arrays] = []
        timelines: list[Arrays] = []
        evidence["modes"] = MODES[device]
        clock_origins: list[int] = []
        evidence["clock_origin_ticks"] = clock_origins
        for mode in MODES[device]:
            origin_ticks = 12 if mode == "reset" else 0
            clock_origins.append(origin_ticks)
            if mode == "reset":
                obs, _ = env.reset(seed=SEEDS)
            if mode == "restored":
                env.restore_episode(saved)
                obs = env.get_obs()
            if mode == "rebuilt":
                old = raw.scene
                obs, _ = env.reset(seed=SEEDS, reconfigure=True)
                assert raw.scene is not old
                if hasattr(raw, "get_observation_clock"):
                    assert env.get_observation_clock()["scene_generation"] == 2
                rebuilt = env.get_runtime_config()
                _check_rebuild(runtime, rebuilt)
                evidence["rebuilt_runtime"] = rebuilt
                if recorder is not None:
                    recorder.observe_environment(raw, "panda", "table")
            errors[mode] = []
            try:
                trace, images = _rollout(
                    env,
                    raw,
                    obs,
                    np.load(out / "actions.npy"),
                    origin_ticks,
                    errors[mode],
                )
            finally:
                if env is not raw:
                    _save(out / "camera-errors.json", errors)
            if results:
                for key in ("state", *PHYSICS):
                    np.testing.assert_array_equal(trace[key][0], results[0][key][0])
                for key in images:
                    np.testing.assert_array_equal(images[key][0], timelines[0][key][0])
            if images:
                timelines.append(images)
            results.append(trace)
        if recorder is not None:
            from mani_skill.asset_manager import verify_manifest

            path = out / "assets.json"
            recorder.save(path)
            verify_manifest(path).require_match()
            manifest = recorder.manifest()
            versions = {a["id"]: a["version"] for a in manifest["assets"]}
            assert versions.keys() == {"panda", "table"}
            evidence.update(
                assets=versions, manifest_sha256=manifest["manifest_sha256"]
            )
    finally:
        env.close()
    for owned in (raw, env):
        try:
            owned.get_runtime_config()
        except RuntimeError as exc:
            assert "closed" in str(exc)
        else:
            raise AssertionError("environment still usable after close")
    arrays: Arrays = {k: np.stack([row[k] for row in results]) for k in results[0]}
    np.savez_compressed(out / "trajectory.npz", allow_pickle=False, **arrays)
    if timelines:
        evidence["camera_boundaries"] = BOUNDARIES
        frames = {k: np.stack([t[k] for t in timelines]) for k in timelines[0]}
        np.savez_compressed(out / "frames.npz", allow_pickle=False, **frames)
    evidence["sha256"] = evidence_files(case, out)
    count = sum(map(len, errors.values()))
    evidence.update(camera_errors=count, status="fail" if count else "pass")
    _save(out / "runtime.json", evidence)
    if count:
        print(f"{count} camera errors recorded in {out / 'camera-errors.json'}")
    return int(count > 0)


def _measure(left: NDArray[Any], right: NDArray[Any], exact: bool) -> ReplayMetric:
    """Compare repeated observations per coordinate, retaining unmatched CUDA ranges."""
    if (
        left.shape != right.shape
        or left.dtype != right.dtype
        or left.shape[0] not in (3, 4)
    ):
        raise ValueError("incompatible replay arrays")
    a, b = left.astype(np.float64), right.astype(np.float64)
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("non-finite evidence")
    delta = float(np.abs(a - b).max())
    excursions: dict[str, list[int]] = {}
    if not exact:
        # Only two ordinary seeded resets are controls. A restore or rebuild
        # defect must never widen the interval it is evaluated against.
        if len(a) != 4:
            raise ValueError("CUDA requires independent reset controls")
        for name, test_a, test_b in zip(
            ("restored", "rebuilt"), a[2:], b[2:], strict=True
        ):
            excursions[name] = [
                int(((test < pair.min(axis=0)) | (test > pair.max(axis=0))).sum())
                for test, pair in ((test_a, a[:2]), (test_b, b[:2]))
            ]
        a, b = a[:2], b[:2]
    lo = np.maximum(a.min(axis=0), b.min(axis=0))
    hi = np.minimum(a.max(axis=0), b.max(axis=0))
    span_a = float(np.ptp(a, axis=0).max())
    span_b = float(np.ptp(b, axis=0).max())
    status: Verdict = "pass"
    if exact and max(span_a, span_b, delta) > 0:
        status = "fail"
    elif np.any(lo > hi) or any(any(counts) for counts in excursions.values()):
        status = "review"
    return {
        "status": status,
        "repeat_max": [span_a, span_b],
        "paired_max": delta,
        "disjoint_count": int((lo > hi).sum()),
        "gap_max": float(np.maximum(lo - hi, 0).max()),
        "outside_controls": excursions,
    }


class FrameRow(TypedDict):
    """Keep C/D frame digests, world-level changes and same-case repetitions."""

    C: str
    D: str
    status: Verdict
    changed: dict[str, list[int]]
    max_abs: dict[str, float]
    repeats: dict[str, dict[str, list[int]]]
    bad_poses: list[str]


def worst_status(statuses: set[Verdict]) -> Verdict:
    return (
        "fail" if "fail" in statuses else "review" if "review" in statuses else "pass"
    )


def _read_frames(folder: Path, modes: int) -> Arrays:
    """An old reset-only archive cannot establish equality on the other boundaries."""
    shape = (modes, len(BOUNDARIES), 2)
    layout: dict[str, tuple[tuple[int, ...], type[Any]]] = {
        "hand_pose": ((*shape, 7), np.float32)
    }
    for name in CAMERAS:
        for channel, (width, dtype) in CHANNELS.items():
            layout[f"{name}_{channel}"] = ((*shape, 60, 80, width), dtype)
        layout[f"{name}_camera_to_world"] = ((*shape, 4, 4), np.float32)
        layout[f"{name}_expected"] = ((*shape, 4, 4), np.float64)
    with np.load(folder / "frames.npz", allow_pickle=False) as saved:
        if sorted(saved.files) != sorted(layout):
            raise ValueError(f"missing, repeated or unknown frame fields in {folder}")
        frames: Arrays = dict(saved)
    for key, (dimensions, dtype) in layout.items():
        field = frames[key]
        if (
            field.shape != dimensions
            or field.dtype != dtype
            or not np.isfinite(field).all()
        ):
            raise ValueError(f"invalid frame evidence {folder}/{key}")
    return frames


def _frame_digest(frame: Arrays) -> str:
    """Hash canonical channel names and payloads after validating the fixed layout."""
    digest = hashlib.sha256()
    for key, field in sorted(frame.items()):
        digest.update(key.encode())
        digest.update(field.tobytes())
    return digest.hexdigest()


def _frame_delta(left: Arrays, right: Arrays) -> dict[str, list[int]]:
    """Count different scalar samples by world, retaining exact floating-point bits."""
    changed: dict[str, list[int]] = {}
    for key, a in left.items():
        b = right[key]
        bits = np.dtype(f"u{a.dtype.itemsize}")
        mask = a.view(bits) != b.view(bits)
        if mask.any():
            changed[key] = mask.reshape(2, -1).sum(axis=1).tolist()
    return changed


def _frame_row(
    device: str,
    frames: dict[str, Arrays],
    runs: dict[str, Arrays],
    mode: int,
    boundary: int,
) -> FrameRow:
    current = {
        case: {k: v[mode, boundary] for k, v in batch.items()}
        for case, batch in frames.items()
    }
    c, d = current["C"], current["D"]
    changed = _frame_delta(c, d)
    row: FrameRow = {
        "C": _frame_digest(c),
        "D": _frame_digest(d),
        "status": "pass",
        "changed": changed,
        "max_abs": {
            k: float(np.abs(c[k].astype(np.float64) - d[k]).max())
            for k in changed
            if c[k].dtype.kind == "f"
        },
        "repeats": {},
        "bad_poses": [],
    }
    statuses: set[Verdict] = set()

    def classify(a: str, first: int, b: str, delta: dict[str, list[int]]) -> Verdict:
        if device == "cpu" or boundary == 0:
            return "fail"
        # Newton stores each replicated world's bodies contiguously. A changed
        # pixel must be accounted for by motion in that particular world.
        left = runs[a]["body_q"][first, boundary].reshape(2, -1)
        right = runs[b]["body_q"][mode, boundary].reshape(2, -1)
        for world in range(2):
            if any(counts[world] for counts in delta.values()) and np.array_equal(
                left[world], right[world]
            ):
                return "fail"
        return "review"

    if changed:
        statuses.add(classify("C", mode, "D", changed))
    for case, sample in current.items():
        for name in CAMERAS:
            if not np.allclose(
                sample[f"{name}_camera_to_world"],
                sample[f"{name}_expected"],
                rtol=0,
                atol=POSE_ATOL,
            ):
                row["bad_poses"].append(f"{case}/{name}")
                statuses.add("fail")
        if mode:
            original = {k: v[0, boundary] for k, v in frames[case].items()}
            if delta := _frame_delta(original, sample):
                row["repeats"][case] = delta
                statuses.add(classify(case, 0, case, delta))
    row["status"] = worst_status(statuses)
    return row


def with_events(trace: Arrays) -> Arrays:
    """Split the grasp bit out of the fixed 42-value PickCube state for strict gating."""
    state = trace["state"]
    if state.ndim != 4 or state.shape[1:] != (len(BOUNDARIES), 2, 42):
        raise ValueError("PickCube state layout mismatch")
    grasp = state[..., 18]
    if not np.isin(grasp, (0, 1)).all():
        raise ValueError("invalid grasp state")
    return {
        **trace,
        "state": np.delete(state, 18, axis=-1),
        "is_grasped": grasp.astype(np.bool_),
    }


def fixed_actions() -> NDArray[np.float32]:
    """Recreate the declared action stream even when all files share a defect."""
    actions = np.random.default_rng(36).uniform(-0.4, 0.4, (3, 2, 8)).astype(np.float32)
    actions[0, 0] = [0] * 7 + [1]
    return actions


def _task_errors(trace: Arrays) -> list[str]:
    """Check this fixed PickCube-v1 task independently of the environment's info."""
    state = trace["state"]
    tcp, goal, cube = state[..., 19:22], state[..., 26:29], state[..., 29:32]
    reach, remaining = cube - tcp, goal - cube
    errors: list[str] = []
    if not np.array_equal(reach, state[..., 36:39]) or not np.array_equal(
        remaining, state[..., 39:42]
    ):
        errors.append("object displacement")

    # Only post-action observations carry rewards. The partial reset at index
    # two shares a clock with step one but is not another action.
    steps = [1, 3, 4]
    post = state[:, steps]
    arm = post[..., 9:16]
    grasp = post[..., 18].astype(np.bool_)
    distance = np.linalg.norm(remaining[:, steps], axis=-1)
    placed = distance <= 0.025
    success = placed & (np.max(np.abs(arm), axis=-1) <= 0.2)
    if not np.array_equal(success, trace["success"]):
        errors.append("success from state")

    # The task computes normalized dense reward on the host on both devices.
    # Check each run against its own state before comparing continuous values.
    reaching = 1 - np.tanh(5 * np.linalg.norm(reach[:, steps], axis=-1))
    score = (
        reaching
        + (2 - np.tanh(5 * distance)) * grasp
        + (1 - np.tanh(5 * np.linalg.norm(arm, axis=-1))) * placed
    )
    expected = np.where(success, 5, score).astype(np.float32) / np.float32(5)
    if not np.array_equal(expected, trace["reward"]):
        errors.append("normalized reward from state")
    return errors


def _protocol(trace: Arrays, modes: int) -> list[str]:
    """Validate the five observations and three transitions independently of case A."""
    n = len(BOUNDARIES)
    layout: dict[str, tuple[tuple[int, ...], type[Any]]] = {
        "state": ((modes, n, 2, 42), np.float32),
        "elapsed": ((modes, n, 2), np.int64),
        "clock": ((modes, n), np.float64),
        "reward": ((modes, 3, 2), np.float32),
        **{
            name: ((modes, 3, 2), np.bool_)
            for name in ("terminated", "truncated", "success")
        },
    }
    if set(trace) != set(layout).union(PHYSICS):
        raise ValueError("invalid trajectory fields")
    for name in PHYSICS:
        shape = trace[name].shape
        if len(shape) < 3 or shape[2] == 0:
            raise ValueError(f"invalid trajectory dimensions for {name}")
        if name in ("body_q", "body_qd"):
            if shape[2] % 2:
                raise ValueError(f"invalid trajectory world layout for {name}")
            width = 7 if name == "body_q" else 6
            layout[name] = ((modes, n, trace["body_q"].shape[2], width), np.float32)
        else:
            layout[name] = ((modes, n, shape[2]), np.float32)
    for name, (dimensions, dtype) in layout.items():
        if (
            trace[name].shape != dimensions
            or trace[name].dtype != dtype
            or not np.isfinite(trace[name]).all()
        ):
            raise ValueError(f"invalid trajectory evidence for {name}")
    errors = _task_errors(trace)
    if not np.all(trace["clock"] == np.array([0, 4, 4, 8, 12]) * (1 / 240)):
        errors.append("clock")
    if not np.all(trace["elapsed"] == [[0, 0], [1, 1], [0, 1], [1, 2], [2, 3]]):
        errors.append("elapsed")
    if not np.array_equal(trace["success"], trace["terminated"]):
        errors.append("success/terminated")
    if not np.all(
        trace["truncated"] == [[False, False], [False, False], [False, True]]
    ):
        errors.append("truncated")
    if np.any((trace["reward"] < 0) | (trace["reward"] > 1)):
        errors.append("reward range")
    return errors


def compare_cases(device: str, out: Path) -> int:
    """Fail on changed CPU outputs or events. Flag disjoint CUDA ranges for review."""
    # A failed second comparison must never leave a stale success at this path.
    _save(out / "comparison.json", dict(device=device, status="incomplete"))
    runs: dict[str, Arrays] = {}
    frames: dict[str, Arrays] = {}
    configs: dict[str, dict[str, Any]] = {}
    camera_errors: dict[str, int] = {}
    protocol_errors: dict[str, list[str]] = {}
    for case in CASES:
        directory = out / case
        meta = json.loads((directory / "runtime.json").read_text(encoding="utf-8"))
        assert (meta["case"], meta["device"], meta["seeds"]) == (case, device, SEEDS)
        modes = MODES[device]
        if meta.get("modes") != modes or meta["clock_origin_ticks"] != [
            12 if name == "reset" else 0 for name in modes
        ]:
            raise ValueError(f"wrong mode order or clock origins for {device}/{case}")
        files = evidence_files(case, directory)
        assert meta["sha256"].keys() == files.keys(), case
        for name, digest in files.items():
            assert meta["sha256"][name] == digest, (case, name)
        if case in "CD":
            if meta.get("camera_boundaries") != BOUNDARIES:
                raise ValueError(f"incomplete camera timeline for {device}/{case}")
            frames[case] = _read_frames(directory, len(modes))
            path = directory / "camera-errors.json"
            errors = json.loads(path.read_text(encoding="utf-8"))
            assert list(errors) == MODES[device]
            camera_errors[case] = sum(map(len, errors.values()))
            assert meta["camera_errors"] == camera_errors[case]
            assert meta["status"] == ("fail" if camera_errors[case] else "pass")
        configs[case] = meta["runtime"]
        vision = configs[case].get("vision", {})
        if "rebuilt_runtime" in meta or "binding_generation" in vision:
            _check_rebuild(configs[case], meta["rebuilt_runtime"])
        with np.load(directory / "trajectory.npz") as saved:
            trace: Arrays = dict(saved)
            if len(trace) != len(saved.files):
                raise ValueError("invalid trajectory with duplicate fields")
        if problems := _protocol(trace, len(modes)):
            protocol_errors[case] = problems
        runs[case] = with_events(trace)
        actions = np.load(directory / "actions.npy")
        if actions.dtype != np.float32 or not np.array_equal(actions, fixed_actions()):
            raise ValueError(f"invalid actions for {case}")
    for case in "BCD":
        assert {k: v for k, v in configs[case].items() if k != "vision"} == configs["A"]
    assert configs["C"]["vision"] == configs["D"]["vision"]
    assert file_sha256(out / "B/assets.json") == file_sha256(out / "D/assets.json")
    comparisons: dict[str, dict[str, ReplayMetric]] = {}
    semantic: set[Verdict] = {"fail"} if protocol_errors else set()
    numeric: set[Verdict] = set()
    for left, right in PAIRS:
        metrics: dict[str, ReplayMetric] = {}
        for key in (*CONTINUOUS, *DISCRETE):
            a, b = runs[left][key], runs[right][key]
            assert len(a) == len(MODES[device]), key
            if key in ("state", *PHYSICS):
                np.testing.assert_array_equal(a[:, 0], b[:, 0], err_msg=key)
            item = _measure(a, b, device == "cpu" or key in DISCRETE)
            metrics[key] = item
            (semantic if key in DISCRETE else numeric).add(item["status"])
        comparisons[left + right] = metrics
    trajectory_status = worst_status(semantic | numeric)
    timeline = {
        mode: {
            boundary: _frame_row(device, frames, runs, i, j)
            for j, boundary in enumerate(BOUNDARIES)
        }
        for i, mode in enumerate(MODES[device])
    }
    frame_outcomes: set[Verdict] = {
        row["status"] for rows in timeline.values() for row in rows.values()
    }
    if any(camera_errors.values()) or "fail" in frame_outcomes:
        semantic.add("fail")
        frame_outcomes.add("fail")
    if "review" in frame_outcomes:
        numeric.add("review")
    status = worst_status(semantic | numeric)
    _save(
        out / "comparison.json",
        dict(
            device=device,
            status=status,
            pairs=comparisons,
            trajectory_status=trajectory_status,
            frames=timeline,
            frame_status=worst_status(frame_outcomes),
            semantic_status=worst_status(semantic),
            numeric_status=worst_status(numeric),
            camera_errors=camera_errors,
            protocol_errors=protocol_errors,
        ),
    )
    print(f"{device}: {status} ({out / 'comparison.json'})")
    return {"pass": 0, "fail": 1, "review": 2}[status]


# Earlier QA fault fixtures run against the probe installed into archived trees.
_compare = compare_cases
_digest = file_sha256


def main() -> int:
    """Run a single source export or compare a complete A/B/C/D evidence directory."""
    if not __debug__:
        raise RuntimeError("the QA probe requires Python assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(required=True, dest="command")
    run = tasks.add_parser("run")
    run.add_argument("case", choices=list(CASES))
    for task in (run, tasks.add_parser("compare")):
        task.add_argument("--out", type=Path, required=True)
        task.add_argument("--device", choices=("cpu", "cuda"), required=True)
    args = parser.parse_args()
    if args.command == "compare":
        return compare_cases(args.device, args.out)
    return _run(args.case, args.device, args.out)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    raise SystemExit(main())
