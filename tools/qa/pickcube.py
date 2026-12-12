"""Replay the same PickCube actions in isolated core, asset, vision and joint exports."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Literal, TypedDict

import numpy as np
from numpy.typing import NDArray

ROOT = Path(__file__).resolve().parents[2]
# One cube starts within 6 mm of its goal, the other over 20 cm away.
SEEDS = [2800, 45]
CASES = "ABCD"
CHANNELS = {
    "rgb": (3, np.uint8),
    "depth": (1, np.float32),
    "segmentation": (1, np.int32),
    "pointcloud": (3, np.float32),
}
PHYSICS = ("body_q", "body_qd", "joint_q", "joint_qd")
CONTINUOUS = ("state", *PHYSICS, "reward")
MODES = {
    "cpu": ["original", "restored", "rebuilt"],
    "cuda": ["original", "reset", "restored", "rebuilt"],
}

Arrays = dict[str, NDArray[Any]]
Verdict = Literal["pass", "fail", "review"]


class CameraError(TypedDict):
    """Retain each rejected public camera transform at its observation boundary."""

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


def _digest(path: Path) -> str:
    """Bind a file to its producing run."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evidence_files(case: str, out: Path) -> dict[str, str]:
    """Require the complete evidence set for the requested combination."""
    paths = ["actions.npy", "trajectory.npz"]
    if case in "CD":
        paths.extend(["frames.npz", "camera-errors.json"])
    if case in "BD":
        paths.append("assets.json")
    return {name: _digest(out / name) for name in paths}


def _physics(raw: Any) -> Arrays:
    """Copy all live rigid and joint poses and velocities before the next mutation."""
    state = raw.scene.physics_sim.state
    return {name: getattr(state, name).numpy().copy() for name in PHYSICS}


def _images(env: Any, obs: Any, errors: list[CameraError]) -> Arrays:
    """Check both views against live timing, label and calibrated world XYZ contracts."""
    data = obs["sensor_data"]
    assert data.keys() == {"front", "wrist"}
    frames = env.capture()
    result: Arrays = {}
    for name, images in data.items():
        frame = frames[name]
        assert frame.time == env.env.scene.physics_sim.sim_time
        assert images.keys() == CHANNELS.keys()
        for channel, (width, dtype) in CHANNELS.items():
            array = images[channel]
            assert array.shape == (2, 60, 80, width) and array.dtype == dtype
            assert np.isfinite(array).all()
            result[f"{name}_{channel}"] = array
        z = images["depth"][..., 0]
        labels: NDArray[np.int32] = images["segmentation"][..., 0]
        assert set(np.unique(labels)) <= {0, *env.labels.values()}
        np.testing.assert_array_equal(z > 0, labels > 0)
        intr = frame.camera.intrinsics
        for value in images.values():
            assert not np.any(value[z == 0])
        for world, pose in enumerate(frame.camera_to_world.numpy()):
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
                errors.append(
                    CameraError(
                        camera=name,
                        world=world,
                        time=frame.time,
                        elapsed=env.env.elapsed_steps.tolist(),
                        error=str(exc),
                        camera_to_world=pose.tolist(),
                        dtype=str(pose.dtype),
                        determinant=float(np.linalg.det(rotation)),
                        orthogonality_error=float(
                            np.abs(rotation.T @ rotation - np.eye(3)).max()
                        ),
                    )
                )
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
        images = _images(env, obs, errors)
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
        state=state, **physical, clock=np.array(relative), elapsed=raw.elapsed_steps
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
    initial, images = _sample(env, raw, obs, 0, [0, 0], origin_ticks, errors)
    samples = [initial]
    events: list[Arrays] = []
    for step, action in enumerate(actions, 1):
        obs, reward, done, timeout, info = env.step(action.copy())
        elapsed = [1 if step == 1 else step - 1, step]
        sample, views = _sample(env, raw, obs, step, elapsed, origin_ticks, errors)
        samples.append(sample)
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
    return trace, images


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
        actions = (
            np.random.default_rng(36).uniform(-0.4, 0.4, (3, 2, 8)).astype(np.float32)
        )
        actions[0, 0] = [0] * 7 + [1]  # Hold still in the initially successful world.
        np.save(out / "actions.npy", actions)
        results: list[Arrays] = []
        initial_images: Arrays = {}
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
                    np.testing.assert_array_equal(images[key], initial_images[key])
            else:
                initial_images = images
                if images:
                    np.savez_compressed(
                        out / "frames.npz", allow_pickle=False, **images
                    )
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
    evidence["sha256"] = evidence_files(case, out)
    count = sum(map(len, errors.values()))
    evidence.update(camera_errors=count, status="fail" if count else "pass")
    _save(out / "runtime.json", evidence)
    if count:
        print(f"{count} unprojection errors recorded in {out / 'camera-errors.json'}")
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


def _compare(device: str, out: Path) -> int:
    """Fail on changed CPU outputs or events. Flag disjoint CUDA ranges for review."""
    # A failed second comparison must never leave a stale success at this path.
    _save(out / "comparison.json", dict(device=device, status="incomplete"))
    runs: dict[str, Arrays] = {}
    configs: dict[str, dict[str, Any]] = {}
    camera_errors: dict[str, int] = {}
    for case in CASES:
        directory = out / case
        meta = json.loads((directory / "runtime.json").read_text(encoding="utf-8"))
        assert (meta["case"], meta["device"], meta["seeds"]) == (case, device, SEEDS)
        if device == "cuda":
            assert meta["modes"] == MODES["cuda"]
            assert meta["clock_origin_ticks"] == [0, 12, 0, 0]
        files = evidence_files(case, directory)
        assert meta["sha256"].keys() == files.keys(), case
        for name, digest in files.items():
            assert meta["sha256"][name] == digest, (case, name)
        if case in "CD":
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
            runs[case] = dict(saved)
        np.testing.assert_array_equal(
            np.load(directory / "actions.npy"), np.load(out / "A/actions.npy")
        )
    for case in "BCD":
        assert {k: v for k, v in configs[case].items() if k != "vision"} == configs["A"]
    assert configs["C"]["vision"] == configs["D"]["vision"]
    for filename, cases in [("assets.json", "BD"), ("frames.npz", "CD")]:
        assert _digest(out / cases[0] / filename) == _digest(out / cases[1] / filename)
    comparisons: dict[str, dict[str, ReplayMetric]] = {}
    statuses: set[Verdict] = set()
    for left, right in ("AB", "AC", "AD", "BD", "CD"):
        metrics: dict[str, ReplayMetric] = {}
        for key in (
            *CONTINUOUS,
            "clock",
            "elapsed",
            "success",
            "terminated",
            "truncated",
        ):
            a, b = runs[left][key], runs[right][key]
            assert len(a) == len(MODES[device]), key
            if key in ("state", *PHYSICS):
                np.testing.assert_array_equal(a[:, 0], b[:, 0], err_msg=key)
            item = _measure(a, b, device == "cpu" or key not in CONTINUOUS)
            metrics[key] = item
            statuses.add(item["status"])
        comparisons[left + right] = metrics
    trajectory_status = (
        "fail" if "fail" in statuses else "review" if "review" in statuses else "pass"
    )
    status = "fail" if any(camera_errors.values()) else trajectory_status
    _save(
        out / "comparison.json",
        dict(
            device=device,
            status=status,
            pairs=comparisons,
            trajectory_status=trajectory_status,
            camera_errors=camera_errors,
        ),
    )
    print(f"{device}: {status} ({out / 'comparison.json'})")
    return {"pass": 0, "fail": 1, "review": 2}[status]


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
        return _compare(args.device, args.out)
    return _run(args.case, args.device, args.out)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    raise SystemExit(main())
