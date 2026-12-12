"""Read exported PickCube images and clouds back and verify the pixel policy learns."""

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from examples.vision.randomization import noisy_rgb, run
from examples.vision.train_pixels import train
from mani_skill.vision import Appearance, ColorOverride, Scene
from mani_skill.vision.rendering import Backend


def test_round_trip(tmp_path: Path) -> None:
    """Compare every coloured PLY vertex and each raw PNG with the calibrated arrays."""
    cv: Any = pytest.importorskip("cv2")
    from examples.vision.export import export

    export(tmp_path, width=96, height=72)
    report = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    config = report["configuration"]
    assert config["appearance"]["shadows"]
    assert config["record_camera"]["name"] == "overview"
    assert [c["name"] for c in report["cameras"]] == ["front", "wrist", "overview"]
    for sample in report["cameras"]:
        path = tmp_path / sample["name"]
        with np.load(path / "sensor.npz") as raw:
            rgb = raw["rgb"]
            ids = raw["segmentation"][..., 0]
            z = raw["depth"][..., 0]
            world = raw["pointcloud"]
            valid = z > 0
            assert valid.sum() == sample["valid_points"]
            assert (ids == sample["instance_ids"]["cube"]).any()
            assert rgb.shape == (72, 96, 3) and world.shape == rgb.shape
            np.testing.assert_array_equal(valid, ids != 0)
            np.testing.assert_array_equal(
                cv.imread(str(path / "rgb.png"))[..., ::-1], rgb
            )
            np.testing.assert_array_equal(
                cv.imread(str(path / "ids.png"), cv.IMREAD_UNCHANGED), ids
            )
            preview = cv.imread(str(path / "segmentation.png"))[..., ::-1]
            np.testing.assert_array_equal(preview, np.asarray(sample["rgb_by_id"])[ids])
            header, content = (
                (path / "world.ply").read_bytes().split(b"end_header\n", 1)
            )
            assert f"element vertex {valid.sum()}\n".encode("ascii") in header
            dtype = np.dtype([("xyz", "<f4", (3,)), ("rgb", "u1", (3,)), ("id", "<i4")])
            points = np.frombuffer(content, dtype=dtype)
            np.testing.assert_array_equal(points["xyz"], world[valid])
            np.testing.assert_array_equal(points["rgb"], rgb[valid])
            np.testing.assert_array_equal(points["id"], ids[valid])
            w2c = raw["extrinsic_cv"]
            cv_z = world[valid] @ w2c[2, :3] + w2c[2, 3]
            np.testing.assert_allclose(cv_z, z[valid], atol=2e-6, rtol=0)


@pytest.mark.parametrize(("mode", "features"), [("rgb", 144), ("rgbd", 192)])
def test_pixel_gradients(tmp_path: Path, mode: str, features: int) -> None:
    """Recompute the held-image policy change from the actual learned weights."""
    report = train(mode, worlds=3, updates=1, horizon=3, out=tmp_path)
    assert report["transitions"] == 9
    assert report["feature_count"] == features
    assert report["updates"][0]["gradient_norm"] > 0
    with np.load(tmp_path / f"{mode}.npz") as saved:
        x = saved["held_features"]
        assert x.shape == (3, features)
        a = np.tanh(x @ saved["initial"])
        b = np.tanh(x @ saved["trained"])
        change = report["max_held_action_change"]
        assert change > 0 and np.max(np.abs(a - b)) == pytest.approx(change)


@pytest.mark.parametrize(
    "backend",
    [
        "newton",
        pytest.param(
            "osmesa",
            marks=pytest.mark.skipif(
                os.environ.get("PYOPENGL_PLATFORM") != "osmesa",
                reason="optional OSMesa process required",
            ),
        ),
    ],
)
def test_instance_colours_leave_geometry_unchanged(backend: Backend) -> None:
    """Change red and blue albedos independently without perturbing geometry or state."""
    report = run(backend)
    assert report["identical_geometry_and_state"]
    assert report["noise_mean_absolute_difference"] > 0
    json.dumps(report, allow_nan=False)


def test_repeatable_noise_and_material_errors() -> None:
    """Caller-controlled per-world noise can be replayed without global random state."""
    rgb = np.full((18, 24, 3), 128, np.uint8)
    first = noisy_rgb(rgb, seed=0, world=1, episode=5, step=3)
    other = noisy_rgb(rgb, seed=0, world=0, episode=6, step=0)
    assert not np.array_equal(first, other)
    np.testing.assert_array_equal(
        first, noisy_rgb(rgb, seed=0, world=1, episode=5, step=3)
    )
    assert (rgb == 128).all()
    tint = ColorOverride(0, "cube", (1, 0, 0))
    with pytest.raises(ValueError, match="duplicate"):
        Appearance(colors=(tint, tint))
    with pytest.raises(ValueError, match="unknown visual"):
        Appearance(colors=(tint,)).apply(Scene(1, (), (), 0))
