"""Diagnose repeated evaluation using a fixed action tape and unchanged native physics.

This deliberately downloads poses and normalized frames. Keep it outside training
and latency measurements. Compare two draws before any action, two policy calls
on identical tensors, and two replays of the saved actions after the same reset.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from examples.vision.learn_pixels import Settings, network, pixels
from mani_skill.vision.env import make_vision
from mani_skill.vision.newton_source import NewtonSource
from mani_skill.vision.pick_cube import pick_cube_cameras
from mani_skill.vision.torch_bridge import on_camera_stream

Record = dict[str, Any]
Array = NDArray[np.float32]


def _error(left: Array, right: Array) -> float:
    if (
        left.shape != right.shape
        or not np.isfinite(left).all()
        or not np.isfinite(right).all()
    ):
        raise ValueError("invalid evidence")
    return float(np.abs(left - right).max())


def check(run: Path) -> Record:
    """Return a per-step diagnostic. Never alter the trained policy or simulator options."""
    torch = importlib.import_module("torch")
    report = json.loads((run / "training.json").read_bytes())
    cfg = Settings(**report["settings"])
    checkpoint = run / "policy.pt"
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != report["policy_sha256"]:
        raise ValueError("policy digest mismatch")
    with np.load(run / "evaluation.npz", allow_pickle=False) as saved:
        actions: Array = saved["actions"]
        repeat: Array = saved["repeat_actions"]
    for name, data in (("evaluation", actions), ("repeat", repeat)):
        if hashlib.sha256(data.tobytes()).hexdigest() != report[name]["action_sha256"]:
            raise ValueError("action digest mismatch")
    if (
        actions.shape != (cfg.evaluation_steps, cfg.worlds, 8)
        or _error(actions, repeat) != report["evaluation"]["max_repeat_action_delta"]
    ):
        raise ValueError("invalid action recording")
    seed = report["evaluation"]["seed"]
    baseline: list[dict[str, Array]] = []
    comparisons: list[Record] = []
    tensor_delta = input_delta = 0.0
    with (
        torch.random.fork_rng(devices=[] if cfg.device == "cpu" else [0]),
        on_camera_stream(cfg.device),
        torch.no_grad(),
        make_vision(
            num_envs=cfg.worlds,
            physics_backend=f"newton.mj_warp:{cfg.device}",
            cameras=pick_cube_cameras(64, 64)[:1],
            control_mode="pd_joint_delta_pos",
            obs_mode=cfg.mode,
            output="warp",
            borrow_observations=True,
            use_cuda_graph=cfg.graph,
        ) as env,
    ):
        model = network(
            4 if cfg.mode == "rgbd" else 3, env.single_action_space.shape[-1]
        )
        model.load_state_dict(
            torch.load(checkpoint, map_location="cpu", weights_only=True)
        )
        model.to(cfg.device).eval()
        source = NewtonSource(env.env)
        for trial in range(2):
            obs, _ = env.reset(seed=seed)
            for t, action in enumerate(actions):
                # Finish with borrowed arrays before the next capture.
                x = pixels(obs)
                answer = model(x)[:, :-1].tanh()
                twin = model(x)[:, :-1].tanh()
                other = pixels(env.get_obs())
                tensor_delta = max(
                    tensor_delta, float((answer - twin).abs().amax().item())
                )
                input_delta = max(input_delta, float((x - other).abs().amax().item()))
                torch.testing.assert_close(answer, twin, rtol=0, atol=0)
                torch.testing.assert_close(x, other, rtol=0, atol=0)
                poses: Any = source.read().body_poses
                sample: dict[str, Array] = {
                    "pose": poses.numpy().copy(),
                    "image": x.cpu().numpy().copy(),
                    "prediction": answer.cpu().numpy().copy(),
                }
                # At reset the checkpoint and logged first action must correspond.
                if t == 0 and _error(sample["prediction"], action) > 1e-5:
                    raise ValueError("checkpoint and initial evaluation input differ")
                obs, reward, terminated, truncated, _ = env.step(action.copy())
                sample["reward"] = reward.copy()
                sample["flags"] = np.stack((terminated, truncated)).astype(np.float32)
                rows = np.flatnonzero(terminated | truncated)
                if len(rows):
                    obs, _ = env.reset(env_idx=rows.tolist())
                if not trial:
                    baseline.append(sample)
                else:
                    errors = {k: _error(v, baseline[t][k]) for k, v in sample.items()}
                    image, reference = sample["image"], baseline[t]["image"]
                    errors["rgb_channels_changed"] = float(
                        np.count_nonzero(image[:, :3] != reference[:, :3])
                    )
                    if cfg.mode == "rgbd":
                        # The actor consumes forward metres normalized by three.
                        errors["input_depth_m"] = 3 * _error(
                            image[:, 3], reference[:, 3]
                        )
                    comparisons.append(
                        {
                            "t": t,
                            **errors,
                            "recorded_action_delta": _error(action, repeat[t]),
                        }
                    )
        runtime = env.get_runtime_config()
    sources = Path(__file__).resolve().parents[2] / "VISION_SOURCES.json"
    return {
        "source_revisions": json.loads(sources.read_bytes())
        if sources.exists()
        else None,
        "recorded_revisions": report["source_revisions"],
        "policy_sha256": report["policy_sha256"],
        "device": cfg.device,
        "mode": cfg.mode,
        "seed": seed,
        "worlds": cfg.worlds,
        "replayed_controls": cfg.evaluation_steps * 2,
        "same_tensor_action_max_error": tensor_delta,
        "same_state_input_max_error": input_delta,
        "deterministic_contacts": runtime["simulation"]["compiled"].get(
            "deterministic_contacts"
        ),
        "open_loop_max_error": {
            k: max(row[k] for row in comparisons)
            for k in comparisons[0]
            if k not in ("t", "recorded_action_delta")
        },
        "per_step": comparisons,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = check(args.run)
    with args.out.open("x", encoding="utf8") as stream:
        json.dump(result, stream, allow_nan=False, indent=2)
        stream.write("\n")
    print(result["open_loop_max_error"])


if __name__ == "__main__":
    main()
