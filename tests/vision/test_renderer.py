"""Measure first-hit geometry, camera parameters and image ownership on CPU."""

from dataclasses import replace

import numpy as np
import pytest
import warp as wp
from scipy.spatial.transform import Rotation  # pyright: ignore[reportMissingTypeStubs]

from mani_skill.vision import (
    BrownConrady,
    Camera,
    Intrinsics,
    Scene,
    SceneFrame,
    look_at,
    rgb_array,
)
from mani_skill.vision.newton_renderer import NewtonRenderer
from mani_skill.vision.output import Channel
from mani_skill.vision.reference import ReferenceRenderer
from mani_skill.vision.scene import Body, Visual


def solid_frame(device: str = "cpu") -> SceneFrame:
    """Make two unequal worlds at the same origin with a common floor and occlusion."""
    scene = Scene(
        worlds=2,
        bodies=(Body(0, "block"),),
        visuals=(
            Visual(-1, "floor", "plane", (0, 0, 0), (0.7, 0.7, 0.7), 0),
            Visual(1, "ball", "sphere", (0.115, 0, 0), (0, 1, 0), 3),
            Visual(0, "block", "box", (0.18, 0.105, 0.125), (1, 0, 0), 1, parent=0),
            Visual(1, "behind", "box", (0.15, 0.19, 0.04), (0, 0, 1), 2),
        ),
        pose_count=4,
    )
    rotation = Rotation.from_euler("xyz", (0.11, 0.15, -0.48)).as_quat()
    poses = np.array(
        [
            [0, 0, -0.15, 0, 0, 0, 1],
            [0.04, -0.01, 0.02, 0, 0, 0, 1],
            [0.01, 0.02, 0, 0, 0, 0, 1],
            [0, 0.01, 0.22, 0, 0, 0, 1],
        ],
        np.float32,
    )
    return SceneFrame(
        scene,
        wp.array(
            np.array([[-0.06, 0, 0.15, *rotation]], np.float32),
            dtype=wp.transformf,
            device=device,
        ),
        wp.array(poses, dtype=wp.transformf, device=device),
        time=0.25,
    )


def test_first_intersections() -> None:
    """Measure interior 3D and pixel errors against independent primitive intersections."""
    frame = solid_frame()
    cal = Intrinsics(141, 96, 132.4, 119.2, 65.75, 48.25, far=1.85)
    pose = look_at((0.39, -0.32, 0.86), (0, 0, 0.14))
    cameras = (
        Camera("fixed", cal, pose),
        Camera("lens", replace(cal, lens=BrownConrady(k1=-0.06, p2=0.0002)), pose),
    )
    reference = ReferenceRenderer(frame.scene, cameras)
    expected = reference.capture(frame)
    with NewtonRenderer(frame.scene, cameras) as renderer:
        samples = renderer.capture(frame)
    reference.close()
    for camera in cameras:
        sample = samples[camera.name]
        truth = expected[camera.name].numpy()
        got = sample.numpy()
        assert sample.time == 0.25
        assert got["rgb"].shape == (2, 96, 141, 3) and got["rgb"].dtype == np.uint8
        assert (
            got["depth"].shape == (2, 96, 141, 1) and got["depth"].dtype == np.float32
        )
        assert got["segmentation"].shape == (2, 96, 141, 1)
        assert got["segmentation"].dtype == np.int32
        assert got["pointcloud"].shape == (2, 96, 141, 3)
        assert got["pointcloud"].dtype == np.float32
        labels = truth["segmentation"][..., 0]
        same = labels == got["segmentation"][..., 0]
        # Reject differences except at actual silhouettes in the analytic image.
        interior = np.ones_like(same)
        for axis in (1, 2):
            for shift in (-1, 1):
                interior &= labels == np.roll(labels, shift, axis)
        assert same[interior].all()
        assert same.mean() > 0.999
        interior &= labels > 0
        for name, instance in frame.scene.labels.items():
            assert (interior & (labels == instance)).sum() > 50, name
        z = got["depth"][interior]
        cloud = got["pointcloud"][interior]
        dz = np.max(np.abs(z - truth["depth"][interior]))
        dx = np.max(np.linalg.norm(cloud - truth["pointcloud"][interior], axis=-1))
        _, v, u = np.nonzero(interior)
        uv, _ = camera.intrinsics.project(cloud, pose)
        duv = np.max(np.abs(uv - np.column_stack((u, v))))
        print(
            camera.name,
            "pixels",
            len(z),
            "max_z_m",
            dz,
            "max_xyz_m",
            dx,
            "max_px",
            duv,
            "mask_match",
            same.mean(),
        )
        assert dz < 1e-4 and dx < 2e-4 and duv < 1e-3
        params = sample.parameters()
        assert params["intrinsic_cv"].shape == (2, 3, 3)
        np.testing.assert_allclose(
            params["extrinsic_cv"][0], np.linalg.inv(pose), atol=2e-6
        )
        red = got["rgb"][labels == frame.scene.labels["block"]]
        assert red[:, 0].mean() > 20 and red[:, 2].mean() < 2


@pytest.mark.parametrize("degrees,k1,k2", [(75, 0.1, 0.05), (70, -0.28, 0.07)])
def test_distorted_floor_corners(degrees: int, k1: float, k2: float) -> None:
    """Verify both renderers and depth lifting against a known plane and lens equation."""
    frame = solid_frame()
    cal = replace(
        Intrinsics.from_fov(160, 120, np.deg2rad(degrees)),
        lens=BrownConrady(k1=k1, k2=k2),
    )
    cam = Camera("top", cal, look_at((0, 0, 0.85), (0, 0, 0), (0, 1, 0)))
    u = np.array([0, 159, 0, 159])
    v = np.array([0, 0, 119, 119])
    for renderer in (ReferenceRenderer, NewtonRenderer):
        rig = renderer(frame.scene, (cam,))
        try:
            sample = rig.capture(frame)["top"]
            xyz = sample.numpy()["pointcloud"][0, v, u]
            local = sample.camera_points_numpy()[0, v, u]
        finally:
            rig.close()

        # The floor is one axial metre from the optical centre. World Y points up.
        np.testing.assert_allclose(xyz[:, 2], -0.15, rtol=0, atol=2e-6)
        expected = np.column_stack((xyz[:, 0], -xyz[:, 1], np.ones(4)))
        np.testing.assert_allclose(local, expected, rtol=0, atol=2e-6)
        radius2 = np.sum(expected[:, :2] ** 2, axis=1)
        gain = 1 + k1 * radius2 + k2 * radius2**2
        pixels = expected[:, :2] * gain[:, None] * (cal.fx, cal.fy) + (cal.cx, cal.cy)
        np.testing.assert_allclose(pixels, np.column_stack((u, v)), rtol=0, atol=1e-3)


def test_range_and_ownership() -> None:
    """A foreground hit outside the calibrated range masks every output, including RGB."""
    frame = solid_frame()
    cal = Intrinsics.from_fov(69, 51, 1.2, near=0.75, far=1.1)
    top = Camera("top", cal, look_at((0, 0, 1), (0, 0, 0), (0, 1, 0)))
    side = Camera(
        "away", replace(cal, width=44), look_at((0, 0, 1), (0, 0, 2), (0, 1, 0))
    )
    with NewtonRenderer(frame.scene, [top, side]) as renderer:
        a = renderer.capture(frame)
        borrowed = renderer.capture(frame, copy=False, names=("top",))["top"]
        assert a["top"].data["depth"].ptr != borrowed.data["depth"].ptr
        assert a["away"].data["rgb"].shape == (2, 51, 44, 3)
        for pixels in a["away"].numpy().values():
            assert not np.any(pixels)
        depth = a["top"].numpy()["depth"][..., 0]
        assert not depth[:, 25, 34].any()
        assert np.any(depth > 0) and np.any(depth == 0)
        for pixels in a["top"].numpy().values():
            assert not np.any(pixels[depth == 0])
        video = rgb_array(renderer, frame, "top")
        assert video.shape == (2, 51, 69, 3)
        np.testing.assert_array_equal(video, a["top"].numpy()["rgb"])
        with pytest.raises(ValueError, match="camera names"):
            renderer.capture(frame, names=("bad",))
        with pytest.raises(ValueError, match="different scene"):
            renderer.capture(solid_frame())
    renderer.close()
    with pytest.raises(RuntimeError, match="closed"):
        renderer.capture(frame)


@pytest.mark.parametrize(
    "channels", [("rgb",), ("depth",), ("segmentation",), ("pointcloud",)]
)
def test_single_channel(channels: tuple[Channel, ...]) -> None:
    """A single channel works without requiring other output buffers."""
    frame = solid_frame()
    camera = Camera(
        "cam", Intrinsics.from_fov(32, 24, 1.1), look_at((0.5, -0.5, 0.6), (0, 0, 0))
    )
    with NewtonRenderer(frame.scene, [camera], channels=channels) as renderer:
        image = renderer.capture(frame)["cam"].numpy()
        assert set(image) == set(channels)
        assert np.isfinite(image[channels[0]]).all() and image[channels[0]].any()


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu_sim)]
)
def test_cylinder_capsule_and_bounded_plane(device: str) -> None:
    """Measure axial, grazing and oblique rays through round solids and a finite floor."""
    if device.startswith("cuda") and not wp.get_cuda_device_count():
        pytest.skip("CUDA device required")
    scene = Scene(
        worlds=3,
        bodies=(),
        pose_count=3,
        visuals=(
            Visual(0, "drum", "cylinder", (0.115, 0.185, 0), (1, 0, 0), 0),
            Visual(1, "pad", "capsule", (0.115, 0.185, 0), (0, 1, 0), 1),
            Visual(2, "sheet", "plane", (0.42, 0.288, 0), (0, 0, 1), 2),
        ),
    )
    poses = np.zeros((3, 7), np.float32)
    poses[:, 6] = 1
    frame = SceneFrame(
        scene,
        wp.array(np.empty((0, 7), np.float32), dtype=wp.transformf, device=device),
        wp.array(poses, dtype=wp.transformf, device=device),
        0.0,
    )
    cal = Intrinsics(119, 101, 121.7, 131.3, 59, 50, far=1.75)
    cameras = (
        Camera("axial", cal, look_at((0, 0, 1), (0, 0, 0), (0, 1, 0))),
        Camera("side", cal, look_at((1, 0, 0), (0, 0, 0))),
        Camera("oblique", cal, look_at((0.53, -0.55, 0.57), (0, 0, 0))),
    )
    oracle = ReferenceRenderer(scene, cameras)
    truth = oracle.capture(frame)
    oracle.close()
    with NewtonRenderer(scene, cameras, device=device) as rig:
        samples = rig.capture(frame)
    np.testing.assert_allclose(
        samples["axial"].numpy()["depth"][:, 50, 59, 0], [0.815, 0.7, 1.0], atol=2e-6
    )
    np.testing.assert_allclose(
        samples["side"].numpy()["depth"][:, 50, 59, 0], [0.885, 0.885, 0.0], atol=2e-6
    )
    for cam in cameras:
        expected = truth[cam.name].numpy()
        actual = samples[cam.name].numpy()
        labels = expected["segmentation"][..., 0]
        interior = labels > 0
        for axis in (1, 2):
            for shift in (-1, 1):
                interior &= labels == np.roll(labels, shift, axis)
        same = labels == actual["segmentation"][..., 0]
        assert same[interior].all() and same.mean() > 0.999
        dz = np.abs(actual["depth"][interior] - expected["depth"][interior])
        dp = np.linalg.norm(
            actual["pointcloud"][interior] - expected["pointcloud"][interior], axis=1
        )
        print(
            "round",
            device,
            cam.name,
            "interior",
            int(interior.sum()),
            "max_z",
            dz.max(),
            "max_xyz",
            dp.max(),
            "label agreement",
            same.mean(),
        )
        assert dz.max() < 1e-4 and dp.max() < 2e-4
