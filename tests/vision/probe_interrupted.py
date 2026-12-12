"""Opt-in visual recovery tests for a core with interrupted-solve protection.

Run pytest with this file explicitly in the matching integration archive.
The frozen core predates that contract. Faults are raised only after a real
Newton tick or launch. No model or state array is patched.
"""

from __future__ import annotations

import os
from typing import Any, cast

import numpy as np
import pytest
import warp as wp

from mani_skill.vision.env import make_vision
from mani_skill.vision.pick_cube import pick_cube_cameras
from mani_skill.vision.rendering import Backend


@pytest.mark.parametrize("solver", ["mj_warp", "steel"])
@pytest.mark.parametrize(
    ("renderer", "device"),
    [
        ("newton", "cpu"),
        ("osmesa", "cpu"),
        pytest.param("newton", "cuda:0", marks=pytest.mark.gpu_sim),
    ],
)
def test_interrupted_visual_readers(
    solver: str, renderer: Backend, device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check policy, detached capture, movie and clock through both recoveries."""
    gpu = device != "cpu"
    if gpu and not wp.get_cuda_device_count():
        pytest.skip("CUDA device required")
    if renderer == "osmesa":
        if os.environ.get("PYOPENGL_PLATFORM") != "osmesa":
            pytest.skip("select PYOPENGL_PLATFORM=osmesa")
        pytest.importorskip("OpenGL.osmesa")

    with make_vision(
        num_envs=2,
        physics_backend=f"newton.{solver}:{device}",
        obs_mode="rgb+depth+segmentation+pointcloud",
        renderer=renderer,
        cameras=pick_cube_cameras(80, 60),
        render_mode="rgb_array",
        use_cuda_graph=gpu,
    ) as view:
        reference = view.reset(seed=22)[0]["sensor_data"]
        movie = view.render()
        assert movie is not None
        snapshot = view.capture_episode()
        clock = view.get_observation_clock()
        sim: Any = view.env.scene.physics_sim
        target: Any = cast(Any, wp) if gpu else sim
        method = "capture_launch" if gpu else "_integrate_tick"
        advance = getattr(target, method)
        attempts = 0

        def interrupt(*args: Any, **kwargs: Any) -> None:
            nonlocal attempts
            advance(*args, **kwargs)
            attempts += 1
            raise RuntimeError("injected after native solve")

        for generation in (1, 2):
            # Call the native interval only, so a graph fault cannot originate
            # from a policy draw. Patch lifetime ends before testing any read.
            with monkeypatch.context() as patch:
                patch.setattr(target, method, interrupt)
                with pytest.raises(RuntimeError, match="injected after native solve"):
                    view.env.step_action()

            assert attempts == generation
            for read in (
                view.get_obs,
                view.capture,
                view.render,
                view.get_observation_clock,
            ):
                with pytest.raises(RuntimeError, match="interrupted"):
                    read()
            assert view.binding_generation == 1

            if generation == 1:
                view.restore_episode(snapshot)
                assert view.get_observation_clock() == clock
            else:
                view.reset(seed=22, reconfigure=True)
                assert view.get_observation_clock()["scene_generation"] == generation

            actual = view.get_obs()["sensor_data"]
            assert view.binding_generation == generation
            for camera, images in reference.items():
                for channel, expected in images.items():
                    np.testing.assert_array_equal(actual[camera][channel], expected)
            np.testing.assert_array_equal(view.render(), movie)
