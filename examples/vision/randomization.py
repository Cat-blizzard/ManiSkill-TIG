"""Vary only the rendered cube, light and policy readout on an unchanged PickCube frame."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from typing import Any

import numpy as np
from numpy.typing import NDArray

from mani_skill.envs import make
from mani_skill.vision import Appearance, ColorOverride, make_renderer
from mani_skill.vision.newton_source import NewtonSource
from mani_skill.vision.pick_cube import pick_cube_cameras
from mani_skill.vision.rendering import Backend


def noisy_rgb(
    rgb: NDArray[np.uint8],
    *,
    seed: int,
    world: int,
    episode: int,
    step: int,
    sigma: float = 2.0,
) -> NDArray[np.uint8]:
    """Apply example sensor noise to a detached image with an explicit replay key.

    Keep the rollout's per-world episode counter outside the simulation.
    A repeated read of the same key gives identical noise. A partial reset
    changes only the selected worlds' keys. A real sensor model should also
    include a camera identifier and a calibrated noise distribution.
    """
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError("noise standard deviation must be finite and nonnegative")
    rng = np.random.default_rng([seed, world, episode, step])
    noisy = rgb.astype(np.float32) + rng.normal(0.0, sigma, size=rgb.shape)
    return np.rint(noisy).clip(0, 255).astype(np.uint8)


def run(renderer: Backend = "newton", seed: int = 42) -> dict[str, Any]:
    """Compare two cameras with different materials reading one committed scene."""
    env = make("PickCube-v1", num_envs=2, physics_backend="newton.mj_warp:cpu")
    try:
        env.reset(seed=[42, 42])
        original = env.get_obs()
        assert isinstance(original, np.ndarray)
        before = original.copy()
        source = NewtonSource(env)
        rng = np.random.default_rng(seed)
        appearance = Appearance(
            colors=(
                ColorOverride(0, "cube", (0.95, 0.05, 0.05)),
                ColorOverride(1, "cube", (0.05, 0.05, 0.95)),
            ),
            light_direction=(float(rng.uniform(-1, 0)), 0.5, -1.0),
            light_color=(1.0, float(rng.uniform(0.6, 1.1)), 1.0),
        )
        cameras = pick_cube_cameras(160, 120)[:1]
        frame = source.read()
        with (
            make_renderer(source.scene, cameras, renderer=renderer) as base,
            make_renderer(
                source.scene,
                cameras,
                renderer=renderer,
                appearance=appearance,
            ) as varied,
        ):
            clean = base.capture(frame)["front"].numpy()
            changed = varied.capture(frame)["front"].numpy()
            repeat = base.capture(frame)["front"].numpy()
        for key in ("depth", "segmentation", "pointcloud"):
            np.testing.assert_array_equal(clean[key], changed[key])
        np.testing.assert_array_equal(clean["rgb"], repeat["rgb"])
        np.testing.assert_array_equal(before, env.get_obs())
        assert source.read().time == frame.time
        cubes = changed["segmentation"][..., 0] == source.scene.labels["cube"]
        rgb = np.asarray(changed["rgb"], dtype=np.uint8)
        means = np.stack([rgb[i][cubes[i]].mean(axis=0) for i in range(2)])
        assert means[0, 0] > means[0, 2] and means[1, 2] > means[1, 0]
        noisy = noisy_rgb(rgb[0], seed=seed, world=0, episode=1, step=0)
        assert not np.array_equal(noisy, rgb[0])
        return {
            "renderer": renderer,
            "appearance_seed": seed,
            "appearance": asdict(appearance),
            "mean_cube_rgb": means.tolist(),
            "noise_mean_absolute_difference": float(
                np.mean(np.abs(noisy.astype(np.float32) - rgb[0]), dtype=np.float64)
            ),
            "identical_geometry_and_state": True,
        }
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--renderer", choices=("newton", "osmesa"), default="newton")
    parser.add_argument("--seed", type=int, default=42)
    print(json.dumps(run(**vars(parser.parse_args())), indent=2, allow_nan=False))
