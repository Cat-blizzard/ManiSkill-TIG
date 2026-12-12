"""Cross-check the optional software OpenGL path against rays and live Newton poses."""

import importlib
import os
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
import warp as wp

from mani_skill.vision import (
    Appearance,
    BrownConrady,
    Camera,
    Intrinsics,
    Scene,
    SceneFrame,
    look_at,
    make_renderer,
)
from mani_skill.vision.env import make_vision
from mani_skill.vision.newton_source import NewtonSource
from mani_skill.vision.pick_cube import pick_cube_cameras
from mani_skill.vision.reference import ReferenceRenderer
from mani_skill.vision.scene import Mesh, Visual

requires_gl = pytest.mark.skipif(
    os.environ.get("PYOPENGL_PLATFORM") != "osmesa",
    reason="set PYOPENGL_PLATFORM=osmesa to test the optional software backend",
)


def _frame(*items: Visual) -> SceneFrame:
    """Give the first local shape a pose in front of the shared plane."""
    scene = Scene(2, (), tuple(items), 2)
    runtime: Any = wp
    return SceneFrame(
        scene,
        runtime.empty(0, dtype=wp.transformf, device="cpu"),
        runtime.array(
            [[0, 0, 0, 0, 0, 0, 1], [-0.09, 0.11, 0.38, 0, 0, 0, 1]],
            dtype=wp.transformf,
            device="cpu",
        ),
        time=0.0,
    )


def _camera() -> Camera:
    """Use an off-axis principal point and a width not aligned to four pixels."""
    return Camera(
        "eye",
        Intrinsics(107, 73, 94.5, 102.2, 57.4, 38.2, near=0.05, far=1.4),
        look_at((0, 0, 1), (0, 0, 0), (0, 1, 0)),
    )


def test_software_request_validation() -> None:
    """Refuse incompatible placements, geometry and nonlinear lenses even without GL."""
    frame = _frame(Visual(-1, "floor", "plane", (0, 0, 0), (1, 1, 1), 0))
    cam = _camera()
    with pytest.raises(ValueError, match="eager"):
        make_renderer(frame.scene, [cam], renderer="osmesa", use_cuda_graph=True)
    with pytest.raises(ValueError, match="cpu"):
        make_renderer(frame.scene, [cam], renderer="osmesa", device="cuda:0")
    lens = replace(cam.intrinsics, lens=BrownConrady(k1=0.02))
    with pytest.raises(NotImplementedError, match="pinhole"):
        make_renderer(frame.scene, [replace(cam, intrinsics=lens)], renderer="osmesa")
    with pytest.raises(NotImplementedError, match="shadows"):
        make_renderer(
            frame.scene, [cam], renderer="osmesa", appearance=Appearance(shadows=True)
        )
    sphere = _frame(Visual(0, "ball", "sphere", (0.05, 0, 0), (1, 1, 1), 1))
    with pytest.raises(NotImplementedError, match="sphere"):
        make_renderer(sphere.scene, [cam], renderer="osmesa")


@requires_gl
def test_plane_clipping_and_unequal_worlds() -> None:
    """Verify exact pixel centres, occlusion before the near bound and world isolation."""
    frame = _frame(
        Visual(-1, "floor", "plane", (0, 0, 0), (0.6, 0.6, 0.6), 0),
        Visual(0, "item", "box", (0.08, 0.11, 0.055), (1, 0, 0), 1),
    )
    camera = _camera()
    tight = replace(
        camera, name="tight", intrinsics=replace(camera.intrinsics, near=0.8)
    )
    views = [camera, tight]
    reference = ReferenceRenderer(frame.scene, views)
    truth = reference.capture(frame)
    reference.close()
    with make_renderer(frame.scene, views, renderer="osmesa") as rig:
        samples = rig.capture(frame)
        assert set(rig.capture(frame, names=["eye"])) == {"eye"}
    rig.close()
    with pytest.raises(RuntimeError, match="closed"):
        rig.capture(frame)
    for cam in views:
        a, b = samples[cam.name].numpy(), truth[cam.name].numpy()
        np.testing.assert_array_equal(a["segmentation"], b["segmentation"])
        np.testing.assert_allclose(a["depth"], b["depth"], atol=2e-6, rtol=0)
        np.testing.assert_allclose(a["pointcloud"], b["pointcloud"], atol=3e-6, rtol=0)
    near = samples["tight"].numpy()
    blocked = near["depth"][0, ..., 0] == 0
    assert blocked.sum() > 200
    assert not near["rgb"][0][blocked].any()
    assert near["depth"][1].min() > 0.9


@requires_gl
def test_textured_mesh_axes() -> None:
    """Ensure top/bottom, texture coordinates and RGB order agree at the four centres."""
    image = np.zeros((16, 16, 4), np.uint8)
    image[..., 3] = 255
    image[:8, :8, 0] = 255
    image[:8, 8:, 1] = 255
    image[8:, :8, 2] = 255
    image[8:, 8:, :3] = 255
    mesh = Mesh(
        np.array(
            [[-0.5, -0.5, 0], [0.5, -0.5, 0], [0.5, 0.5, 0], [-0.5, 0.5, 0]], np.float32
        ),
        np.array([0, 1, 2, 0, 2, 3], np.int32),
        uvs=np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32),
        texture=image,
    )
    frame = _frame(Visual(-1, "card", "mesh", (1, 1, 1), (1, 1, 1), 0, mesh=mesh))
    cam = _camera()
    app = Appearance(light_direction=(0, 0, -3))
    assert app.light_direction == (0.0, 0.0, -1.0)
    for backend in ("osmesa", "newton"):
        with make_renderer(frame.scene, [cam], renderer=backend, appearance=app) as rig:
            rgb = rig.capture(frame)["eye"].numpy()["rgb"][0]
            swatches = rgb[[13, 13, 64, 64], [34, 81, 34, 81]]
            np.testing.assert_array_equal(
                swatches > 60, np.vstack([np.eye(3), np.ones(3)]).astype(bool)
            )


@requires_gl
def test_software_pickcube_timeline() -> None:
    """Compare two camera rigs reading the same state and alternate the GL recording context."""
    cameras = pick_cube_cameras(117, 85)
    with make_vision(
        cameras=cameras,
        record_camera=pick_cube_cameras(122, 94)[0],
        obs_mode="rgb+depth+segmentation+pointcloud",
        renderer="osmesa",
        render_mode="rgb_array",
        num_envs=2,
    ) as env:
        obs, _ = env.reset(seed=42)
        config = env.get_runtime_config()["vision"]
        assert config["render_device"] == "cpu" and config["driver"]
        snapshot = env.capture_episode()
        video = env.render()
        assert video is not None and video.shape == (2, 94, 122, 3)
        source = NewtonSource(env.env)
        with make_renderer(source.scene, cameras) as other:
            for action in (False, True):
                if action:
                    env.step(None)
                current = env.capture(copy=False)
                for name, sample in other.capture(source.read()).items():
                    a, b = sample.numpy(), current[name].numpy()
                    same = a["segmentation"] == b["segmentation"]
                    assert same.mean() > 0.997
                    dz = np.abs(a["depth"][same] - b["depth"][same])
                    assert np.percentile(dz, 99) < 1e-4
                    np.testing.assert_allclose(
                        sample.camera_to_world.numpy(),
                        current[name].camera_to_world,
                        atol=2e-6,
                    )
        original = obs["sensor_data"]["wrist"]["rgb"]
        env.restore_episode(snapshot)
        np.testing.assert_array_equal(video, env.render())
        np.testing.assert_array_equal(
            original, env.get_obs()["sensor_data"]["wrist"]["rgb"]
        )
        after = env.reset(seed=17, env_idx=[0])[0]["sensor_data"]["wrist"]["rgb"]
        np.testing.assert_array_equal(original[1], after[1])
        assert not np.array_equal(original[0], after[0])
        reloaded, _ = env.reset(seed=42, reconfigure=True)
        np.testing.assert_array_equal(original, reloaded["sensor_data"]["wrist"]["rgb"])
        np.testing.assert_array_equal(video, env.render())


@requires_gl
def test_rebinding_releases_client_pointer_references() -> None:
    """A vertex buffer offset must never be retained as a client-memory pointer."""
    context = importlib.import_module("OpenGL.contextdata")
    frame = _frame(Visual(0, "item", "box", (0.08, 0.11, 0.055), (1, 0, 0), 1))
    start = len(context.storedPointers)
    for _ in range(4):
        with make_renderer(frame.scene, [_camera()], renderer="osmesa") as renderer:
            sample = renderer.capture(frame)["eye"]
        assert len(context.storedPointers) == start
        assert sample.numpy()["depth"].max() > 0.0
