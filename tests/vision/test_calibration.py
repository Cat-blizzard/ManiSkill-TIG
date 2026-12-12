"""Check analytical first hits, world offsets, clip planes and coordinate frames."""

import os
from typing import Any

import numpy as np
import pytest
import warp as wp

from benchmarks.vision.calibration import panel_errors
from mani_skill.vision import Camera, Intrinsics, Scene, SceneFrame
from mani_skill.vision.rendering import Backend, make_renderer
from mani_skill.vision.scene import Mesh, Visual


def _check(renderer: Backend, device: str) -> None:
    """Run full pixel coverage tests and direct centre-ray checks exactly at limits."""
    metrics = panel_errors(renderer, device)
    assert metrics["max_offset_depth_delta_m"] < 1e-4
    assert metrics["valid_range_beyond_far_per_world"] > 500
    assert metrics["background_per_world"] > 0
    assert metrics["beyond_far_per_world"] > 0
    assert metrics["near_blocked_per_world"] > 0
    cal = Intrinsics(33, 27, 32.0, 32.0, 16, 13, 0.25, 2.0)
    camera = Camera("probe", cal, np.eye(4))
    mesh = Mesh(
        np.array([[-1, -1, 0], [-1, 1, 0], [1, 1, 0], [1, -1, 0]], np.float32),
        np.array([0, 1, 2, 0, 2, 3], np.int32),
    )
    scene = Scene(
        1, (), (Visual(0, "plane", "mesh", (1, 1, 1), (1, 1, 1), 0, mesh=mesh),), 1
    )
    warp: Any = wp
    empty = warp.empty(0, dtype=wp.transformf, device=device)
    with make_renderer(scene, [camera], renderer=renderer, device=device) as rig:
        for z in (0.249, 0.25, 0.251, 1.999, 2.0, 2.001):
            poses = warp.array(
                np.array([[0, 0, z, 0, 0, 0, 1]], np.float32),
                dtype=wp.transformf,
                device=device,
            )
            frame = rig.capture(SceneFrame(scene, empty, poses, 0.0))["probe"]
            data = frame.numpy()
            valid = cal.near <= z <= cal.far
            assert data["segmentation"][0, 13, 16, 0] == int(valid)
            assert data["depth"][0, 13, 16, 0] == pytest.approx(
                z if valid else 0, abs=1e-6
            )


@pytest.mark.parametrize("renderer", ["newton", "osmesa"])
def test_cpu_calibration(renderer: Backend) -> None:
    if renderer == "osmesa":
        if os.environ.get("PYOPENGL_PLATFORM") != "osmesa":
            pytest.skip("select PYOPENGL_PLATFORM=osmesa")
        pytest.importorskip("OpenGL.osmesa")
    _check(renderer, "cpu")


@pytest.mark.gpu_sim
def test_cuda_calibration() -> None:
    if not wp.get_cuda_device_count():
        pytest.skip("CUDA device required")
    _check("newton", "cuda:0")
