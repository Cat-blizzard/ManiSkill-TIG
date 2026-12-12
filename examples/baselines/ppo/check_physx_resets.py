"""Run inside the MS3 3.0.1 environment on CUDA without installing MS4 there.

Compare the stock and indexed PickCube samplers for the selected worlds.
Repeatedly resetting world zero must not displace an idle sibling.
"""

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any, cast

import gymnasium as gym
import numpy as np
import torch
from numpy.typing import NDArray
from physx import PickCubePhysX
from ppo import Args

import mani_skill


def sibling_drift(env: gym.Env[Any, Any], repeats: int) -> float:
    base: Any = env.unwrapped
    env.reset(seed=7)
    for _ in range(16):
        env.step(np.full((base.num_envs, 8), 0.1, dtype=np.float32))
    position = base.agent.robot.pose.p[1:].clone()
    ids = torch.tensor([0], device=base.device, dtype=torch.long)
    for _ in range(repeats):
        env.reset(options={"env_idx": ids})
    return float((base.agent.robot.pose.p[1:] - position).abs().max().item())


def selected_samples(env: gym.Env[Any, Any]) -> NDArray[np.float32]:
    base: Any = env.unwrapped
    env.reset(seed=789)
    ids = torch.tensor([base.num_envs - 1, 0, base.num_envs // 3], device=base.device)
    env.reset(seed=321, options={"env_idx": ids})
    return np.asarray(
        torch.cat(
            (
                base.agent.robot.get_qpos(),
                base.agent.robot.get_qvel(),
                base.cube.pose.raw_pose,
                base.goal_site.pose.p,
            ),
            dim=1,
        )[ids].cpu(),
        dtype=np.float32,
    )


def check(worlds: int, repeats: int) -> dict[str, float | int | str]:
    if mani_skill.__version__ != "3.0.1" or worlds < 4 or repeats < 1:
        raise ValueError("requires MS3 3.0.1, at least four worlds and one reset")
    ref = cast(
        gym.Env[Any, Any],
        gym.make(  # pyright: ignore[reportUnknownMemberType]
            "PickCube-v1",
            num_envs=worlds,
            control_mode="pd_joint_delta_pos",
            obs_mode="state_dict",
            sim_backend="physx_cuda",
            render_backend="none",
            sim_config={"sim_freq": 100, "control_freq": 20},
        ),
    )
    try:
        original = sibling_drift(ref, repeats)
        expected = selected_samples(ref)
    finally:
        ref.close()
    with tempfile.TemporaryDirectory() as out:
        adapter = PickCubePhysX(
            Args(
                output_dir=Path(out),
                device="cuda",
                control_mode="pd_joint_delta_pos",
                sim_freq=100,
                control_freq=20,
                max_episode_steps=50,
            ),
            worlds,
        )
        try:
            # Probe the MS3 object directly so adapter conversions cannot hide drift.
            raw = cast(gym.Env[Any, Any], adapter._env)  # pyright: ignore[reportPrivateUsage]
            actual = selected_samples(raw)
            np.testing.assert_array_equal(actual, expected)
            drift = sibling_drift(raw, repeats)
            if drift != 0:
                raise AssertionError(
                    f"indexed writes displaced an idle base by {drift} m"
                )
            obs, _ = adapter.reset(seed=99)
            next_obs, *_ = adapter.step(np.zeros((worlds, 8), np.float32))
            changed = [worlds - 1, 0, worlds // 3]
            kept = np.ones(worlds, dtype=bool)
            kept[changed] = False
            new, _ = adapter.reset(options={"env_idx": changed})
            np.testing.assert_array_equal(new[kept], next_obs[kept])
            if np.any((new[changed] == obs[changed]).all(axis=1)):
                raise AssertionError("a selected world retained its initial draw")
            expected_elapsed = kept.astype(np.int64)
            base: Any = raw.unwrapped
            elapsed = base.elapsed_steps.cpu().numpy()
            np.testing.assert_array_equal(elapsed, expected_elapsed)
        finally:
            adapter.close()
    return {
        "ms3": mani_skill.__version__,
        "num_envs": worlds,
        "resets": repeats,
        "stock_max_sibling_displacement_m": original,
        "indexed_max_sibling_displacement_m": drift,
        "selected_samples_max_abs_diff": float(np.max(np.abs(actual - expected))),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-envs", type=int, default=1024)
    parser.add_argument("--resets", type=int, default=200)
    args = parser.parse_args()
    print(json.dumps(check(args.num_envs, args.resets), indent=2))
