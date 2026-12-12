"""Export real PickCube sensor samples and an independent optional RGB recording."""

from __future__ import annotations

import argparse
import importlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import cv2
import numpy as np
from numpy.typing import NDArray

from mani_skill.vision import Appearance, Camera, CameraFrame, Intrinsics, look_at
from mani_skill.vision.env import VisionEnv, make_vision
from mani_skill.vision.pick_cube import pick_cube_cameras
from mani_skill.vision.rendering import Backend

_RGB = (
    "101827",
    "ffb53e",
    "53c5ca",
    "ef718e",
    "4659a5",
    "6c78cc",
    "8f95ee",
    "64b0f2",
    "4589d5",
    "2072a0",
    "388e95",
    "58a999",
    "de6682",
    "29374f",
    "586685",
)


def palette(size: int) -> NDArray[np.uint8]:
    """Assign a reproducible display colour to every label, including background."""
    if size > len(_RGB):
        raise ValueError("this preview palette is sized for PickCube")
    return np.array([tuple(bytes.fromhex(color)) for color in _RGB[:size]], np.uint8)


def _write_cloud(
    path: Path, xyz: NDArray[Any], colors: NDArray[Any], labels: NDArray[Any]
) -> None:
    """Write binary little-endian world points with RGB and the stable instance ID."""
    columns = [
        ("x", "<f4"),
        ("y", "<f4"),
        ("z", "<f4"),
        ("red", "u1"),
        ("green", "u1"),
        ("blue", "u1"),
        ("label", "<i4"),
    ]
    points = np.empty(len(xyz), dtype=columns)
    for i, name in enumerate(("x", "y", "z")):
        points[name] = xyz[:, i]
    for i, name in enumerate(("red", "green", "blue")):
        points[name] = colors[:, i]
    points["label"] = labels
    header = (
        "ply\nformat binary_little_endian 1.0\ncomment World coordinates in metres\n"
        f"element vertex {len(points)}\nproperty float x\nproperty float y\n"
        "property float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\n"
        "property int label\nend_header\n"
    )
    with path.open("wb") as file:
        file.write(header.encode("ascii"))
        points.tofile(file)


def _png(path: Path, data: NDArray[Any]) -> None:
    """Save a single-channel array or RGB image losslessly."""
    image = data if data.ndim == 2 else cv2.cvtColor(data, cv2.COLOR_RGB2BGR)
    if not cv2.imwrite(str(path), image):
        raise OSError(f"could not save {path}")


def export_frame(
    sample: CameraFrame, out: Path, labels: dict[str, int]
) -> dict[str, Any]:
    """Save one world, preserving native values and keeping previews separate."""
    out.mkdir(parents=True, exist_ok=True)
    raw = {key: value[0] for key, value in sample.numpy().items()}
    matrices = {key: value[0] for key, value in sample.parameters().items()}
    np.savez_compressed(out / "sensor.npz", **raw, **matrices)
    rgb, z = raw["rgb"], raw["depth"][..., 0]
    ids = raw["segmentation"][..., 0]
    valid = z > 0
    if not valid.any():
        raise ValueError("camera has no valid depth samples")
    low, high = np.percentile(z[valid], [1, 99])
    normalized = np.clip((high - z) / max(float(high - low), 1e-6), 0, 1)
    depth_colors = cast(
        NDArray[np.uint8],
        cv2.applyColorMap(
            np.rint(normalized * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS
        ),
    )
    depth_colors[~valid] = 0
    colors = palette(max(labels.values()) + 1)
    _png(out / "rgb.png", rgb)
    _png(out / "depth.png", depth_colors[..., ::-1])
    _png(out / "segmentation.png", colors[ids])
    _png(out / "ids.png", ids.astype(np.uint16))
    _write_cloud(out / "world.ply", raw["pointcloud"][valid], rgb[valid], ids[valid])
    return {
        "name": sample.camera.name,
        "mount": sample.camera.mount,
        "simulation_seconds": sample.time,
        "valid_points": int(valid.sum()),
        "depth_preview_m_near_yellow_far_purple": [float(low), float(high)],
        "rgb_by_id": colors.tolist(),
        "instance_ids": labels,
        "matrix_and_image_file": "sensor.npz",
    }


def _record(env: VisionEnv, path: Path, steps: int) -> None:
    """Record the independent render view with a small bounded joint command sequence."""
    imageio: Any = importlib.import_module("imageio.v2")
    with imageio.get_writer(
        path, fps=env.env.sim_config.control_freq, codec="libx264", macro_block_size=1
    ) as writer:
        for i in range(steps):
            action = np.zeros(8, np.float32)
            action[0] = 0.35 * np.cos(2 * np.pi * i / steps)
            action[3] = 0.18 * np.sin(2 * np.pi * i / steps)
            action[7] = 0.8
            _, _, terminated, truncated, _ = env.step(action)
            image = env.render()
            assert image is not None
            writer.append_data(image[0])
            if terminated[0] or truncated[0]:
                break


def export(
    out: Path,
    *,
    renderer: Backend = "newton",
    physics: str = "newton.mj_warp:cpu",
    device: str | None = None,
    width: int = 640,
    height: int = 480,
    video_steps: int = 0,
    seed: int = 42,
) -> None:
    """Capture three cameras at one initialized PickCube state before any video actions."""
    if video_steps < 0 or (video_steps and (width % 2 or height % 2)):
        raise ValueError("use nonnegative video steps and even video dimensions")
    front, wrist = pick_cube_cameras(width, height)
    # Widen only this export's wrist lens to include the full seed-42 cube.
    wrist = replace(
        wrist, intrinsics=Intrinsics.from_fov(width, height, 1.52, near=0.015, far=1.0)
    )
    overview = Camera(
        "overview",
        Intrinsics.from_fov(width, height, 0.92, near=0.025, far=3.0),
        look_at((0.70, -0.95, 0.85), (-0.235, 0.0, 0.28)),
    )
    with make_vision(
        cameras=(front, wrist, overview),
        record_camera=overview,
        obs_mode="rgb+depth+segmentation+pointcloud",
        render_mode="rgb_array",
        physics_backend=physics,
        renderer=renderer,
        render_device=device,
        control_mode="pd_joint_delta_pos",
        appearance=Appearance(shadows=renderer == "newton"),
    ) as env:
        env.reset(seed=seed)
        metadata = {
            "seed": seed,
            "configuration": env.get_runtime_config()["vision"],
            "cameras": [
                export_frame(sample, out / name, env.labels)
                for name, sample in env.capture(copy=False).items()
            ],
        }
        (out / "manifest.json").write_text(
            json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        if video_steps:
            _record(env, out / "recording.mp4", video_steps)


def main() -> None:
    """Use CPU by default and require an explicit output folder."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--renderer", choices=("newton", "osmesa"), default="newton")
    parser.add_argument("--physics", default="newton.mj_warp:cpu")
    parser.add_argument("--device")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--video-steps", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    export(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
