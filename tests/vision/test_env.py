"""Verify optional visual observations and Gymnasium spaces against actual PickCube steps."""

import importlib
import json
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest

from mani_skill.vision.env import channels_for, make_vision
from mani_skill.vision.pick_cube import pick_cube_cameras


def test_native_observation_and_recording() -> None:
    """Keep recording and policy captures independent through reset and restore."""
    policy = pick_cube_cameras(88, 62)
    recording = pick_cube_cameras(121, 91)[0]
    with make_vision(
        cameras=policy,
        record_camera=recording,
        num_envs=3,
        render_mode="rgb_array",
        obs_mode="rgb+depth+segmentation+pointcloud",
    ) as env:
        obs, info = env.reset(seed=19)
        assert list(obs) == ["sensor_data"]
        assert set(obs["sensor_data"]) == {"front", "wrist"}
        assert set(obs["sensor_data"]["front"]) == {
            "rgb",
            "depth",
            "segmentation",
            "pointcloud",
        }
        assert info["elapsed_steps"].tolist() == [0, 0, 0]
        before = obs["sensor_data"]["wrist"]["rgb"].copy()
        snapshot = env.capture_episode()
        video = env.render()
        assert (
            video is not None
            and video.shape == (3, 91, 121, 3)
            and video.dtype == np.uint8
        )
        assert env.env.scene.physics_sim.sim_time == 0.0
        observation, reward, terminated, truncated, _ = env.step(None)
        assert reward.shape == terminated.shape == truncated.shape == (3,)
        assert observation["sensor_data"]["wrist"]["rgb"].shape == (3, 62, 88, 3)
        later, _ = env.reset(
            seed=48, options={"reset_mask": np.array([True, False, False])}
        )
        assert not np.array_equal(later["sensor_data"]["wrist"]["rgb"][0], before[0])
        np.testing.assert_array_equal(obs["sensor_data"]["wrist"]["rgb"], before)
        env.restore_episode(snapshot)
        np.testing.assert_array_equal(
            env.get_obs()["sensor_data"]["wrist"]["rgb"], before
        )
        np.testing.assert_array_equal(env.render(), video)
        rebuilt, _ = env.reset(seed=19, reconfigure=True)
        np.testing.assert_array_equal(rebuilt["sensor_data"]["wrist"]["rgb"], before)
        np.testing.assert_array_equal(env.render(), video)
        config = env.get_runtime_config()
        json.dumps(config, allow_nan=False)
        assert config["vision"]["render_device"] == "cpu"
        assert config["simulation"]["compiled"]["viewer_active"] is False
        assert config["vision"]["labels"]["cube"] == env.labels["cube"]
    env.close()
    with pytest.raises(RuntimeError, match="closed"):
        env.get_obs()
    try:
        reopened, _ = env.reset(seed=19)
        np.testing.assert_array_equal(reopened["sensor_data"]["wrist"]["rgb"], before)
    finally:
        env.close()


def test_warp_observations_and_modes() -> None:
    """Keep device outputs owned and pure RGB observations free of unused channels."""
    assert channels_for("rgbd") == channels_for("rgb+depth")
    for invalid in ("state", "", "rgb+rgb", "rgbd+depth", "image", "rgb+"):
        with pytest.raises(ValueError, match="unsupported"):
            channels_for(invalid)
    with make_vision(
        cameras=pick_cube_cameras(56, 44)[:1], obs_mode="rgb", output="warp"
    ) as env:
        sample = env.reset(seed=45)[0]["sensor_data"]["front"]
        assert list(sample) == ["rgb"]
        first = sample["rgb"].numpy().copy()
        assert first.shape == (1, 44, 56, 3)
        assert env.render() is None
        later = env.reset(seed=49)[0]["sensor_data"]["front"]["rgb"]
        assert later.ptr != sample["rgb"].ptr
        np.testing.assert_array_equal(first, sample["rgb"].numpy())
        assert not np.array_equal(first, later.numpy())


def test_native_spaces() -> None:
    """The Gymnasium extra can describe a host batch without stepping the environment."""
    pytest.importorskip("gymnasium")
    with make_vision(
        cameras=pick_cube_cameras(72, 55),
        obs_mode="rgb+depth+segmentation+pointcloud",
        num_envs=2,
    ) as native:
        space = native.observation_space
        obs, _ = native.reset(seed=12)
        assert space.contains(obs)
        assert space.contains(native.step(None)[0])
        assert not native.single_observation_space.contains(obs)
        partial, _ = native.reset(env_idx=[0])
        assert space.contains(partial)


@pytest.mark.parametrize("mode", ["rgb", "rgbd"])
def test_gymnasium(mode: str) -> None:
    """Exercise the official checker plus bounds, single-world shapes and terminal flags."""
    gym: Any = pytest.importorskip("gymnasium")
    checker = importlib.import_module("gymnasium.utils.env_checker")
    from mani_skill.vision.gymnasium import VisionGymnasiumEnv

    native = make_vision(
        cameras=pick_cube_cameras(64, 48),
        obs_mode=mode,
        render_mode="rgb_array",
        max_episode_steps=3,
    )
    env = VisionGymnasiumEnv(native)
    with env:
        checker.check_env(env)
        obs, _ = env.reset(seed=29)
        assert env.observation_space.contains(obs)
        assert obs["sensor_data"]["wrist"]["rgb"].shape == (48, 64, 3)
        video = env.render()
        assert video is not None and video.shape == (48, 64, 3)
        if mode == "rgbd":
            assert obs["sensor_data"]["front"]["depth"].shape == (48, 64, 1)
        with pytest.raises(ValueError, match="indexed"):
            env.reset(options={"env_idx": [0]})
        with pytest.raises(ValueError, match="action"):
            env.step(np.zeros((1, 8), np.float32))
        # Zero is outside several default absolute Panda joint intervals.
        action = ((env.action_space.low + env.action_space.high) / 2).astype(np.float32)
        for i in range(3):
            obs, reward, done, truncated, info = env.step(action)
            assert env.observation_space.contains(obs)
            assert type(reward) is float and type(done) is bool
            assert truncated is (i == 2)
            assert info["elapsed_steps"] == i + 1
        with pytest.raises(gym.error.ResetNeeded):
            env.step(action)


def test_opt_in_borrowed_policy_memory() -> None:
    """Only the explicit Warp borrowing path aliases successive observations."""
    with pytest.raises(ValueError, match="borrow_observations"):
        make_vision(output="numpy", borrow_observations=True)
    with make_vision(
        cameras=pick_cube_cameras(64, 48)[:1],
        obs_mode="rgbd",
        render_mode="rgb_array",
        output="warp",
        borrow_observations=True,
    ) as view:
        first = view.reset(seed=42)[0]["sensor_data"]["front"]
        original = first["depth"].numpy().copy()
        owned = view.capture()["front"]
        assert owned.data["depth"].ptr != first["depth"].ptr
        view.render()
        later = view.reset(seed=41)[0]["sensor_data"]["front"]
        assert first["depth"].ptr == later["depth"].ptr
        assert not np.array_equal(original, later["depth"].numpy())
        np.testing.assert_array_equal(owned.data["depth"].numpy(), original)
        assert view.get_runtime_config()["vision"]["borrow_observations"] is True


def test_gymnasium_action_rejection_precedes_control() -> None:
    """R2-08: keep float32 bounds strict, with no implicit narrowing or clipping."""
    pytest.importorskip("gymnasium")
    from mani_skill.vision.gymnasium import VisionGymnasiumEnv

    native = make_vision(
        cameras=pick_cube_cameras(32, 24)[:1],
        control_mode="pd_joint_delta_pos",
        max_episode_steps=3,
    )
    env = VisionGymnasiumEnv(native)
    with env:
        env.reset(seed=29)
        clock = native.get_observation_clock()
        action = np.zeros(env.action_space.shape, np.float32)
        assert env.action_space.contains(action)
        too_high = np.nextafter(env.action_space.high, np.float32(np.inf))
        for invalid in (
            action.astype(np.float64),
            too_high,
            action + np.float32(np.nan),
        ):
            with pytest.raises(ValueError, match="action_space.*shape.*float32"):
                env.step(invalid)
            assert native.get_observation_clock() == clock
        for i, bound in enumerate((env.action_space.low, env.action_space.high), 1):
            obs, _, _, _, info = env.step(bound.copy())
            assert env.observation_space.contains(obs)
            assert info["elapsed_steps"] == i


@pytest.mark.parametrize("mode", ["rgb", "rgb+depth+segmentation+pointcloud"])
@pytest.mark.parametrize("fault", ["nan", "zero_rotation"])
def test_gymnasium_invalid_pose_cannot_replay_action(
    mode: str, fault: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Corrupt only private optical inputs. Raw captures still expose diagnostic values."""
    gym: Any = pytest.importorskip("gymnasium")
    import warp as wp

    from mani_skill.vision.gymnasium import VisionGymnasiumEnv

    cameras = pick_cube_cameras(40, 30)
    native = make_vision(
        cameras=cameras,
        record_camera=cameras[1],
        render_mode="rgb_array",
        obs_mode=mode,
        control_mode="pd_joint_delta_pos",
        max_episode_steps=6,
    )
    env = VisionGymnasiumEnv(native)
    with env:
        first, _ = env.reset(seed=29)
        assert env.observation_space.contains(first)
        action = np.zeros(env.action_space.shape, np.float32)
        assert env.render() is not None
        bad = (
            wp.transform(wp.vec3(float("nan"), 0.0, 0.0), wp.quat_identity())
            if fault == "nan"
            else wp.transform(wp.vec3(0.0), wp.quat(0.0, 0.0, 0.0, 0.0))
        )
        policy: Any = native._policy
        recording: Any = native._recording
        with monkeypatch.context() as patch:
            patch.setattr(policy._views["wrist"], "local", bad)
            frame = native.capture()["wrist"]
            assert np.isnan(frame.camera_to_world.numpy()).all()
            raw = native.get_obs()["sensor_data"]["wrist"]
            assert not raw["rgb"].any()
            if mode != "rgb":
                assert np.isnan(raw["depth"]).all()
                assert np.isnan(raw["pointcloud"]).all()
                assert (raw["segmentation"] == -1).all()
            draw = Mock(wraps=policy.capture)
            patch.setattr(policy, "capture", draw)
            with pytest.raises(ValueError, match="optical pose.*wrist"):
                env.step(action)
            draw.assert_called_once()
            after = native.get_observation_clock()
            assert after["elapsed_steps"] == [1]
            assert after["physics_steps"] == 4
            with pytest.raises(gym.error.ResetNeeded):
                env.step(action)
            assert native.get_observation_clock() == after
            draw.assert_called_once()
            with pytest.raises(ValueError, match="optical pose.*wrist"):
                env.reset(seed=29)
            with pytest.raises(gym.error.ResetNeeded):
                env.step(action)
            assert native.get_observation_clock()["elapsed_steps"] == [0]
        restored, _ = env.reset(seed=29)
        assert env.observation_space.contains(restored)
        assert env.step(action)[4]["elapsed_steps"] == 1
        with monkeypatch.context() as patch:
            patch.setattr(recording._views["wrist"], "local", bad)
            clock = native.get_observation_clock()
            with pytest.raises(ValueError, match="optical pose.*wrist"):
                env.render()
            assert native.get_observation_clock() == clock
        assert env.render() is not None


def test_gymnasium_failed_capture_requires_reset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed post-control draw must never invite a second copy of that action."""
    gym: Any = pytest.importorskip("gymnasium")
    from mani_skill.vision.gymnasium import VisionGymnasiumEnv

    native = make_vision(
        cameras=pick_cube_cameras(40, 30)[:1],
        control_mode="pd_joint_delta_pos",
        max_episode_steps=4,
    )
    env = VisionGymnasiumEnv(native)
    with env:
        env.reset(seed=29)
        action = np.zeros(env.action_space.shape, np.float32)
        with monkeypatch.context() as patch:

            def fail(**kwargs: Any) -> None:
                raise RuntimeError("draw failed")

            patch.setattr(native, "capture", fail)
            with pytest.raises(RuntimeError, match="draw failed"):
                env.step(action)
        after = native.get_observation_clock()
        assert after["elapsed_steps"] == [1]
        with pytest.raises(gym.error.ResetNeeded):
            env.step(action)
        assert native.get_observation_clock() == after
        assert env.observation_space.contains(env.reset(seed=29)[0])


def test_native_warp_pose_readback_is_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep host validation out of native Warp policy reads, even for RGB alone."""
    with make_vision(
        cameras=pick_cube_cameras(32, 24), obs_mode="rgb", output="warp"
    ) as native:
        with monkeypatch.context() as patch:
            download = Mock(side_effect=AssertionError("unexpected frame readback"))
            patch.setattr("mani_skill.vision.output._host", download)
            native.reset(seed=29)
            native.step(None)
            native.get_obs()
            download.assert_not_called()
            with pytest.raises(AssertionError, match="unexpected frame readback"):
                native.get_obs(validate_poses=True)
            download.assert_called_once()
        frames = native.capture()
        for frame in frames.values():
            assert frame.checked_pose_numpy().shape == (1, 4, 4)
