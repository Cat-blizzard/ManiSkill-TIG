"""Stress visual ownership, retry boundaries and edits at unchanged simulation time."""

from __future__ import annotations

import os
from contextlib import closing
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest

from mani_skill.envs import make
from mani_skill.sim.core import Pose
from mani_skill.vision.env import VisionEnv, make_vision
from mani_skill.vision.newton_renderer import NewtonRenderer
from mani_skill.vision.newton_source import NewtonSource
from mani_skill.vision.pick_cube import pick_cube_cameras
from mani_skill.vision.rendering import Backend

CAMERAS = pick_cube_cameras(80, 60)
CHANNELS = "rgb+depth+segmentation+pointcloud"


def _check_clock(solver: str, renderer: Backend, device: str) -> None:
    """Every read sees committed poses, including a pose write between two reads at t=0."""
    with make_vision(
        num_envs=3,
        cameras=CAMERAS,
        obs_mode=CHANNELS,
        render_mode="rgb_array",
        physics_backend=f"newton.{solver}:{device}",
        renderer=renderer,
        use_cuda_graph=device.startswith("cuda"),
        control_mode="pd_joint_delta_pos",
    ) as view:
        raw: Any = view.env
        initial = view.get_runtime_config()["vision"]
        assert initial["obs_mode"] == CHANNELS
        assert initial["visual_cuda_graph_requested"] is device.startswith("cuda")
        assert initial["visual_cuda_graph_captured"] is False
        clock = getattr(raw, "get_observation_clock", None)
        if clock is None:
            with pytest.raises(NotImplementedError, match="observation clock"):
                view.get_observation_clock()
        else:
            assert view.get_observation_clock() == clock()
        first = view.capture()
        assert view.get_runtime_config()["vision"][
            "visual_cuda_graph_captured"
        ] is device.startswith("cuda")
        assert first["front"].time == 0
        assert view.binding_generation == 1
        source = NewtonSource(view.env)
        original = view.visual_scene
        reset = view.reset(seed=2026)[0]["sensor_data"]
        for name, camera in first.items():
            for key, value in camera.numpy().items():
                np.testing.assert_array_equal(reset[name][key], value)
        saved = view.capture_episode()
        recording = view.render()
        raw.cube.set_pose(Pose((0.12, 0.08, 0.065), device=device), [2])
        edited = view.capture()
        if clock is not None:
            assert view.get_observation_clock() == clock()
            assert clock()["physics_steps"] == 0
        assert edited["front"].time == first["front"].time == 0
        for name, camera in first.items():
            values = edited[name].numpy()
            for key, value in camera.numpy().items():
                np.testing.assert_array_equal(values[key][:2], value[:2])
        assert not np.array_equal(
            reset["front"]["segmentation"][2],
            edited["front"].numpy()["segmentation"][2],
        )
        view.restore_episode(saved)
        restored = view.get_obs()["sensor_data"]
        np.testing.assert_array_equal(view.render(), recording)
        for name, camera in first.items():
            for key, value in camera.numpy().items():
                np.testing.assert_array_equal(restored[name][key], value)
        step = view.step(np.full((3, 8), 0.4, np.float32))[0]["sensor_data"]
        tick = view.capture()
        for name, sample in tick.items():
            assert sample.time == pytest.approx(1 / raw.sim_config.control_freq)
            for key, value in sample.numpy().items():
                np.testing.assert_array_equal(step[name][key], value)
        partial = view.reset(seed=[11, 37], env_idx=[2, 0])[0]["sensor_data"]
        np.testing.assert_array_equal(raw.elapsed_steps, [0, 1, 0])
        assert view.binding_generation == 1 and view.visual_scene is original
        for name, sample in tick.items():
            for key, value in sample.numpy().items():
                np.testing.assert_array_equal(partial[name][key][1], value[1])
            for i in (0, 2):
                assert not np.array_equal(
                    partial[name]["depth"][i], step[name]["depth"][i]
                )
        assert view.capture()["front"].time == tick["front"].time
        raw.scene.physics_sim.physics_step()
        manual = view.capture()["wrist"]
        assert manual.time == pytest.approx(
            tick["front"].time + 1 / raw.sim_config.sim_freq
        )
        np.testing.assert_array_equal(raw.elapsed_steps, [0, 1, 0])
        view.restore_episode(saved)
        raw.reset(reconfigure=True, seed=2026)
        assert not source.is_current(view.env)
        with pytest.raises(RuntimeError, match="reconfigured"):
            source.read()
        assert view.visual_scene is not original and view.binding_generation == 2
        assert (
            view.get_runtime_config()["vision"]["visual_cuda_graph_captured"] is False
        )
        if clock is not None:
            assert view.get_observation_clock() == clock()
            assert clock()["scene_generation"] == 2
        np.testing.assert_array_equal(view.render(), recording)
        assert view.labels == original.labels
        view.close()
        view.close()
        with pytest.raises(RuntimeError, match="closed"):
            view.capture()
        reopened = view.reset(seed=2026)[0]["sensor_data"]
        assert view.binding_generation == 3
        for name in reopened:
            for key, value in reset[name].items():
                np.testing.assert_array_equal(reopened[name][key], value)


@pytest.mark.parametrize("solver", ["mj_warp", "steel"])
@pytest.mark.parametrize("renderer", ["newton", "osmesa"])
def test_committed_observations(solver: str, renderer: Backend) -> None:
    """Exercise both CPU solvers and each supported image generator."""
    if renderer == "osmesa":
        if os.environ.get("PYOPENGL_PLATFORM") != "osmesa":
            pytest.skip("select PYOPENGL_PLATFORM=osmesa")
        pytest.importorskip("OpenGL.osmesa")
    _check_clock(solver, renderer, "cpu")


@pytest.mark.gpu_sim
@pytest.mark.parametrize("solver", ["mj_warp", "steel"])
def test_committed_cuda(solver: str) -> None:
    """Keep graphs live across writes and discard them on rebuild for each solver."""
    import warp as wp

    if not wp.get_cuda_device_count():
        pytest.skip("CUDA device required")
    _check_clock(solver, "newton", "cuda:0")


def _fail(*args: Any, **kwargs: Any) -> None:
    """Fail in a backend method after the native scene exists."""
    raise RuntimeError("injected failure")


def test_construction_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """Accept ownership even if camera validation or native sensor creation fails."""
    for valid in (False, True):
        raw = make("PickCube-v1", physics_backend="newton.mj_warp:cpu")
        close = Mock(wraps=raw.close)
        monkeypatch.setattr(raw, "close", close)
        with monkeypatch.context() as patch:
            patch.setattr(
                "mani_skill.vision.newton_renderer.SensorCamera.__init__", _fail
            )
            with pytest.raises(RuntimeError if valid else ValueError):
                VisionEnv(raw, CAMERAS if valid else ())
        close.assert_called_once_with()
        with pytest.raises(RuntimeError, match="closed"):
            raw.step(None)


def test_clean_render_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed policy draw must be retried without replaying the action."""
    with make_vision(cameras=CAMERAS, render_mode="rgb_array") as env:
        baseline = env.render()
        assert baseline is not None
        original = env.visual_scene
        with monkeypatch.context() as patch:
            patch.setattr(NewtonRenderer, "capture", _fail)
            with pytest.raises(RuntimeError, match="injected"):
                env.render()
        assert env.visual_scene is original
        np.testing.assert_array_equal(env.render(), baseline)
        with monkeypatch.context() as patch:
            patch.setattr(NewtonRenderer, "capture", _fail)
            with pytest.raises(RuntimeError, match="injected"):
                env.step(None)
        sample = env.capture()["front"]
        np.testing.assert_array_equal(env.env.elapsed_steps, [1])
        assert sample.time == pytest.approx(1 / env.env.sim_config.control_freq)
        assert env.binding_generation == 2
        np.testing.assert_array_equal(sample.numpy()["rgb"], env.render())


def test_rebuild_and_reset_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    """Distinguish rejected arguments from torn-down scenes and failed camera binding."""
    with make_vision(cameras=CAMERAS, num_envs=2) as env:
        starting = env.visual_scene
        with pytest.raises(ValueError):
            env.reset(env_idx=[1], reconfigure=True)
        assert env.visual_scene is starting
        with monkeypatch.context() as patch:
            patch.setattr(env.env, "_load_scene", _fail)
            with pytest.raises(RuntimeError, match="injected"):
                env.reset(reconfigure=True)
        with pytest.raises(ValueError, match="open"):
            env.capture()
        with monkeypatch.context() as patch:
            patch.setattr("mani_skill.vision.env.make_renderer", _fail)
            with pytest.raises(RuntimeError, match="injected"):
                env.reset(seed=51)
        assert env.binding_generation == 2
        assert env.visual_scene is not starting
        assert env.capture()["front"].time == 0


@pytest.mark.parametrize("rebuild", [True, False])
@pytest.mark.parametrize("renderer", ["newton", "osmesa"])
def test_failed_viewer_shutdown_retires_both_cameras(
    rebuild: bool,
    renderer: Backend,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed native cleanup must invalidate the source, both rigs and old reads."""
    if renderer == "osmesa":
        if os.environ.get("PYOPENGL_PLATFORM") != "osmesa":
            pytest.skip("select PYOPENGL_PLATFORM=osmesa")
        pytest.importorskip("OpenGL.osmesa")
    with make_vision(
        cameras=CAMERAS,
        renderer=renderer,
        obs_mode=CHANNELS,
        render_mode="rgb_array",
        record_camera=CAMERAS[1],
    ) as env:
        initial = env.reset(seed=29)[0]["sensor_data"]
        movie = env.render()
        source, policy, recording = env._source, env._policy, env._recording
        assert source is not None and policy is not None and recording is not None
        retained_frame = source.read()
        raw: Any = env.env
        sim = raw.scene.physics_sim
        retained_model = sim.model
        viewer = Mock()
        viewer.close.side_effect = RuntimeError("viewer cleanup")
        monkeypatch.setattr(sim, "_viewer", viewer)
        with pytest.raises(RuntimeError, match="viewer cleanup"):
            if rebuild:
                env.reset(reconfigure=True)
            else:
                env.close()
        assert env._source is env._policy is env._recording is None
        assert not source.is_current(env.env)
        with pytest.raises(RuntimeError, match="closed"):
            source.read()
        for rig in (policy, recording):
            with pytest.raises(RuntimeError, match="closed"):
                rig.capture(retained_frame)
        for read in (env.capture, env.get_obs, env.render):
            if rebuild:
                with pytest.raises(ValueError, match="open"):
                    read()
            else:
                with pytest.raises(RuntimeError, match="closed"):
                    read()
        env.close()
        env.close()
        reopened = env.reset(seed=29)[0]["sensor_data"]
        assert env.binding_generation == 2
        assert env.get_observation_clock()["scene_generation"] == 2
        assert env._source is not source and not source.is_current(env.env)
        assert raw.scene.physics_sim is not sim
        assert raw.scene.physics_sim.model is not retained_model
        np.testing.assert_array_equal(env.render(), movie)
        for name, images in initial.items():
            for key, image in images.items():
                np.testing.assert_array_equal(reopened[name][key], image)
        viewer.close.assert_called_once_with()


def test_attempt_all_closes(monkeypatch: pytest.MonkeyPatch) -> None:
    """One cleanup error must not strand the policy or the native task."""
    env = make_vision(cameras=CAMERAS, render_mode="rgb_array")
    env.render()
    native_close = Mock(wraps=env.env.close)
    monkeypatch.setattr(env.env, "close", native_close)
    closed: list[NewtonRenderer] = []
    release = NewtonRenderer.close

    def release_then_fail_once(rig: NewtonRenderer) -> None:
        release(rig)
        closed.append(rig)
        if len(closed) == 1:
            _fail()

    monkeypatch.setattr(NewtonRenderer, "close", release_then_fail_once)
    with pytest.raises(RuntimeError, match="injected"):
        env.close()
    env.close()
    assert len(set(closed)) == 2
    native_close.assert_called_once_with()
    with pytest.raises(RuntimeError, match="closed"):
        env.env.step(None)


def test_prevent_mid_step_observations(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use actual CPU control substeps to verify the boundary guard."""
    with make_vision(cameras=CAMERAS) as env:
        sim = env.env.scene.physics_sim
        tick = sim.physics_step
        seen = 0

        def checked_tick() -> None:
            nonlocal seen
            tick()
            with pytest.raises(RuntimeError, match="committed"):
                env.capture()
            seen += 1

        monkeypatch.setattr(sim, "physics_step", checked_tick)
        env.step(None)
        assert seen == env.env.sim_config.sim_freq // env.env.sim_config.control_freq
        assert env.binding_generation == 1


def test_failed_osmesa_setup(monkeypatch: pytest.MonkeyPatch) -> None:
    """The GL context is destroyed even when attachment allocation fails."""
    if os.environ.get("PYOPENGL_PLATFORM") != "osmesa":
        pytest.skip("select PYOPENGL_PLATFORM=osmesa")
    mesa = pytest.importorskip("OpenGL.osmesa")
    raw = make("PickCube-v1", physics_backend="newton.steel:cpu")
    destroy = Mock(wraps=mesa.OSMesaDestroyContext)
    monkeypatch.setattr(mesa, "OSMesaDestroyContext", destroy)
    monkeypatch.setattr(
        "mani_skill.vision.osmesa_renderer.OSMesaRenderer._prepare", _fail
    )
    with pytest.raises(RuntimeError, match="injected"):
        VisionEnv(raw, CAMERAS, renderer="osmesa")
    destroy.assert_called_once()
    with pytest.raises(RuntimeError, match="closed"):
        raw.step(None)


def test_persistent_label_history() -> None:
    """Adding an alphabetically earlier name or removing an instance cannot recycle its ID."""
    from mani_skill.envs import BaseEnv

    class Markers(BaseEnv):
        objects: tuple[str, ...] = ("middle", "right")

        def _load_scene(self) -> None:
            for i, key in enumerate(self.objects):
                actor = self.scene.create_actor_builder()
                actor.add_box_visual(half_size=(0.05, 0.05, 0.05))
                actor.set_initial_pose(Pose((i * 0.18, 0, 0.1)))
                actor.build_static(key)

    from mani_skill.vision import Camera, Intrinsics, look_at

    raw = Markers(num_envs=2, physics_backend="newton.mj_warp:cpu")
    top = Camera(
        "front",
        Intrinsics.from_fov(80, 64, 1.0),
        look_at((0.18, 0, 1), (0.18, 0, 0), (0, 1, 0)),
    )
    with VisionEnv(raw, [top], obs_mode="segmentation") as view:
        baseline = view.labels
        assert baseline == {"middle": 1, "right": 2}
        raw.objects = ("alpha", "middle")
        view.reset(reconfigure=True)
        assert view.labels == {"alpha": 3, "middle": 1}
        raw.objects = ("right", "alpha", "middle")
        obs = view.reset(reconfigure=True)[0]
        assert view.labels == {"alpha": 3, "middle": 1, "right": 2}
        ids = obs["sensor_data"]["front"]["segmentation"]
        assert set(np.unique(ids[0]).tolist()) == {0, 1, 2, 3}
        np.testing.assert_array_equal(ids[0], ids[1])


def test_required_newton_read_interfaces(monkeypatch: pytest.MonkeyPatch) -> None:
    """Bind once through the compiled public descriptors and guard each live read."""
    raw: Any = make(
        "PickCube-v1", physics_backend="newton.mj_warp:cpu", obs_mode="none"
    )
    with closing(raw):
        sim = raw.scene.physics_sim
        static = next(a for a in sim.actors.values() if a.is_static)
        accessor = Mock(wraps=static.static_shape_indices)
        geometry = Mock(wraps=sim.get_geometry_sources)
        monkeypatch.setattr(static, "static_shape_indices", accessor)
        monkeypatch.setattr(sim, "get_geometry_sources", geometry)
        source = NewtonSource(raw)
        source.read()
        source.read()
        accessor.assert_called_once_with()
        geometry.assert_called_once_with()
        boundary = Mock(side_effect=RuntimeError("rejected by native boundary"))
        monkeypatch.setattr(sim, "check_observation_boundary", boundary)
        with pytest.raises(RuntimeError, match="native boundary"):
            source.read()
        boundary.assert_called_once()
