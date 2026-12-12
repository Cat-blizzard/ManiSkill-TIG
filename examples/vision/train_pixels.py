"""Run a small REINFORCE update from real PickCube RGB or RGB-D images using NumPy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from mani_skill.vision.env import Observation, make_vision
from mani_skill.vision.pick_cube import pick_cube_cameras
from mani_skill.vision.rendering import Backend

Array = NDArray[np.float32]


def features(observation: Observation) -> Array:
    """Average 8×8 cells from the front image without using task or robot state."""
    data = observation["sensor_data"]["front"]
    image: Array = data["rgb"].astype(np.float32) / np.float32(255)
    if "depth" in data:
        z: Array = np.clip(data["depth"] / np.float32(3), 0, 1)
        image = np.concatenate((image, z), axis=-1)
    n, h, w, c = image.shape
    pooled = image.reshape(n, h // 8, 8, w // 8, 8, c).mean(axis=(2, 4))
    return (pooled.reshape(n, -1) - np.float32(0.5)).astype(np.float32)


def _norm(values: Array) -> float:
    """Measure small parameter updates using a double-precision accumulator."""
    return float(np.sqrt(np.sum(np.square(values, dtype=np.float64), dtype=np.float64)))


def train(
    mode: str,
    *,
    seed: int = 42,
    updates: int = 3,
    worlds: int = 4,
    horizon: int = 8,
    renderer: Backend = "newton",
    physics: str = "newton.mj_warp:cpu",
    device: str | None = None,
    out: Path | None = None,
) -> dict[str, Any]:
    """Fit a linear tanh-Gaussian policy. This exercises learning, without a success claim.

    Each update starts from a fresh batch. Estimate a truncated discounted
    return, stop at episode boundaries and subtract a leave-one-world-out
    baseline at each time. The score gradient is evaluated at the sampled
    pre-tanh action. No observation other than the image enters the policy.
    """
    if mode not in ("rgb", "rgbd") or worlds < 2 or min(updates, horizon) < 1:
        raise ValueError(
            "use RGB or RGB-D, at least two worlds and positive update lengths"
        )
    rng = np.random.default_rng(seed)
    sigma = np.float32(0.35)
    records: list[dict[str, float]] = []
    with make_vision(
        num_envs=worlds,
        obs_mode=mode,
        cameras=pick_cube_cameras(64, 48)[:1],
        control_mode="pd_joint_delta_pos",
        physics_backend=physics,
        renderer=renderer,
        render_device=device,
    ) as env:
        obs, _ = env.reset(seed=seed)
        first = features(obs)
        weights = rng.normal(0, 0.02, size=(first.shape[1], 8)).astype(np.float32)
        initial = weights.copy()
        std = float(first.std(axis=0).mean())
        if std <= 0:
            raise AssertionError("the sampled worlds have identical image features")
        for update in range(updates):
            if update:
                obs, _ = env.reset()
            inputs: list[Array] = []
            scores: list[Array] = []
            rewards: list[Array] = []
            ends: list[NDArray[np.bool_]] = []
            for _ in range(horizon):
                x = features(obs)
                noise = rng.normal(size=(worlds, 8)).astype(np.float32)
                action = np.tanh(x @ weights + sigma * noise)
                obs, reward, terminated, truncated, _ = env.step(action)
                inputs.append(x)
                scores.append(noise / sigma)
                rewards.append(reward.copy())
                ends.append(terminated | truncated)
                done = np.flatnonzero(ends[-1])
                if done.size:
                    obs, _ = env.reset(env_idx=done.tolist())
            returns = np.stack(rewards)
            for t in reversed(range(horizon - 1)):
                returns[t] += 0.98 * returns[t + 1] * (~ends[t])
            advantage = (returns - returns.mean(axis=1, keepdims=True)) * (
                worlds / (worlds - 1)
            )
            advantage /= max(float(advantage.std()), 1e-6)
            gradient = np.einsum(
                "tnf,tna,tn->fa", np.stack(inputs), np.stack(scores), advantage
            ) / (worlds * horizon)
            norm = _norm(gradient)
            if not np.isfinite(norm) or norm == 0:
                raise AssertionError("expected a finite, nonzero image policy gradient")
            weights += np.float32(0.02 / max(norm, 1.0)) * gradient
            records.append(
                {
                    "mean_reward": float(np.mean(rewards)),
                    "gradient_norm": norm,
                    "parameter_change_l2": _norm(weights - initial),
                }
            )
        changed = float(
            np.max(np.abs(np.tanh(first @ weights) - np.tanh(first @ initial)))
        )
        if not np.isfinite(changed) or changed <= 0:
            raise AssertionError("updates did not change the policy on held images")
        report: dict[str, Any] = {
            "mode": mode,
            "seed": seed,
            "worlds": worlds,
            "horizon": horizon,
            "transitions": updates * worlds * horizon,
            "feature_count": int(first.shape[1]),
            "between_world_feature_std": std,
            "max_held_action_change": changed,
            "physics": physics,
            "renderer": renderer,
            "render": env.get_runtime_config()["vision"]["render_device"],
            "updates": records,
        }
    if out is not None:
        out.mkdir(exist_ok=True, parents=True)
        np.savez(
            out / f"{mode}.npz", initial=initial, trained=weights, held_features=first
        )
        (out / f"{mode}.json").write_text(
            json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8"
        )
    return report


def main() -> None:
    """Write policy weights and a numerical smoke-test report to a private directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("rgb", "rgbd"), default="rgbd")
    parser.add_argument("--updates", type=int, default=3)
    parser.add_argument("--worlds", type=int, default=4)
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--renderer", choices=("newton", "osmesa"), default="newton")
    parser.add_argument("--physics", default="newton.mj_warp:cpu")
    parser.add_argument("--device")
    parser.add_argument("--out", type=Path, required=True)
    print(json.dumps(train(**vars(parser.parse_args())), indent=2))


if __name__ == "__main__":
    main()
