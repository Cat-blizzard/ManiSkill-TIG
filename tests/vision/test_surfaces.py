"""Verify packed display vertices independently of any deformable physics solver."""

from dataclasses import replace
from typing import Any

import numpy as np
import pytest
import warp as wp

from mani_skill.vision import Camera, Intrinsics, Scene, SceneFrame, Surface, look_at
from mani_skill.vision.newton_renderer import NewtonRenderer
from mani_skill.vision.scene import Visual

_warp: Any = wp


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu_sim)]
)
@pytest.mark.parametrize("with_floor", [True, False])
def test_moving_surface_and_unequal_topology(with_floor: bool, device: str) -> None:
    """Move a vertex through a ray at fixed time while the adjacent world is unchanged."""
    if device.startswith("cuda") and not wp.get_cuda_device_count():
        pytest.skip("CUDA device required")
    points = np.array(
        [[-0.25, -0.25, 0], [0.25, -0.25, 0], [0.25, 0.25, 0], [-0.25, 0.25, 0]],
        np.float32,
    )
    faces = np.array([[0, 1, 2], [0, 2, 3]], np.int32)
    patch = Surface(0, "patch", points, faces, (0.9, 0.25, 0.05))
    triangle = Surface(1, "triangle", points[:3], faces[:1], (0.1, 0.1, 0.8))
    floor = Visual(-1, "floor", "plane", (0, 0, 0), (0.2, 0.2, 0.2), 0)
    scene = Scene(
        2,
        (),
        (floor,) if with_floor else (),
        int(with_floor),
        surfaces=(patch, triangle),
    )
    top = Camera(
        "top",
        Intrinsics.from_fov(81, 61, 0.95),
        look_at((0, 0, 1), (0, 0, 0), (0, 1, 0)),
    )
    packed = np.concatenate([points, points[:3]])
    packed[4:, 2] = 0.1
    bodies = _warp.empty(0, dtype=wp.transformf, device=device)
    shapes = _warp.array([[0, 0, -0.5, 0, 0, 0, 1]], dtype=wp.transformf, device=device)
    if not with_floor:
        shapes = _warp.empty(0, dtype=wp.transformf, device=device)
    frame = SceneFrame(
        scene, bodies, shapes, 0.25, _warp.array(packed, dtype=wp.vec3f, device=device)
    )
    with pytest.raises(ValueError, match="rigid CUDA"):
        NewtonRenderer(scene, [top], device=device, use_cuda_graph=True)
    with NewtonRenderer(scene, [top], device=device) as renderer:
        original = renderer.capture(frame)["top"].numpy()
        np.testing.assert_allclose(
            original["depth"][:, 33, 43, 0], [1.0, 0.9], atol=2e-6
        )
        np.testing.assert_array_equal(
            original["segmentation"][:, 33, 43, 0],
            [scene.labels["patch"], scene.labels["triangle"]],
        )
        displaced = packed.copy()
        displaced[2, 2] = 0.22
        moved = replace(
            frame, vertices=_warp.array(displaced, dtype=wp.vec3f, device=device)
        )
        result = renderer.capture(moved)["top"].numpy()
        assert result["depth"][0, 33, 43, 0] < 0.95
        assert not np.array_equal(original["rgb"][0], result["rgb"][0])
        replay = renderer.capture(frame)["top"].numpy()
        for key in original:
            np.testing.assert_array_equal(original[key][1], result[key][1])
            np.testing.assert_array_equal(original[key], replay[key])
    with pytest.raises(ValueError, match="packed"):
        replace(frame, vertices=None)
    with pytest.raises(ValueError, match="at most one"):
        replace(scene, surfaces=(patch, patch))
    with pytest.raises(ValueError, match="indices"):
        replace(patch, faces=np.array([[1, 2, 10]], np.int32))
