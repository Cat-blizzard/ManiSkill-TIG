"""Run a matched state PPO comparison against the pinned MS3 environment."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
EXAMPLE = Path(__file__).resolve().parent


def run_backend(
    name: str, command: list[str], pair_dir: Path, common: list[str]
) -> tuple[dict[str, Any], dict[str, Any]]:
    run_dir = pair_dir / name
    log_path = pair_dir / f"{name}.log"
    start = time.perf_counter()
    with log_path.open("wb") as log:
        result = subprocess.run(
            [*command, *common, "--output-dir", str(run_dir)],
            cwd=pair_dir if name == "physx" else ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    elapsed = time.perf_counter() - start
    if result.returncode:
        raise RuntimeError(f"{name} exited with {result.returncode}. See {log_path}")

    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    evaluations = [
        json.loads(line)
        for line in (run_dir / "eval_metrics.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    updates = {}
    for line in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        updates[row["update"]] = row
    threshold = config["success_threshold"]
    sustained = next(
        (
            second
            for first, second in zip(evaluations, evaluations[1:])
            if first["success_rate"] >= threshold
            and second["success_rate"] >= threshold
        ),
        None,
    )
    summary = {
        "final_evaluation": evaluations[-1],
        "best_evaluation": max(evaluations, key=lambda row: row["success_rate"]),
        "sustained_threshold": sustained,
        "elapsed_to_sustained_seconds": (
            updates[sustained["update"]]["elapsed_seconds"] if sustained else None
        ),
        "final_update": updates[max(updates)],
        "process_elapsed_seconds": elapsed,
    }
    return config, summary


def verify_match(physx: dict[str, Any], newton: dict[str, Any]) -> None:
    for field in (
        "seed",
        "device",
        "num_envs",
        "rollout_steps",
        "updates",
        "control_mode",
        "sim_freq",
        "control_freq",
        "reward_mode",
        "max_episode_steps",
        "observation_shape",
        "action_shape",
        "eval_every",
        "eval_num_envs",
        "eval_seed",
        "learning_rate",
        "gamma",
        "gae_lambda",
        "update_epochs",
        "num_minibatches",
        "success_threshold",
        "cuda_visible_devices",
        "torch",
        "torch_device",
    ):
        if physx[field] != newton[field]:
            raise ValueError(f"{field} differs between PhysX and Newton")
    for field in ("action_low", "action_high"):
        if not all(
            math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-7)
            for a, b in zip(physx[field], newton[field], strict=True)
        ):
            raise ValueError(f"{field} differs between PhysX and Newton")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ms3-python", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument(
        "--control-mode",
        choices=["pd_joint_pos", "pd_joint_delta_pos"],
        default="pd_joint_delta_pos",
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--updates", type=int, default=64)
    parser.add_argument("--eval-every", type=int, default=8)
    parser.add_argument("--eval-num-envs", type=int)
    args = parser.parse_args()
    gpu = args.device == "cuda"
    num_envs = args.num_envs if args.num_envs is not None else (128 if gpu else 1)
    eval_num_envs = (
        args.eval_num_envs if args.eval_num_envs is not None else (32 if gpu else 1)
    )
    if not gpu and (num_envs != 1 or eval_num_envs != 1):
        parser.error("CPU PhysX supports one training world and one evaluation world")
    pair_dir = args.output_dir.resolve()
    ms3_python = args.ms3_python.absolute()
    if args.device == "cuda" and "," in os.environ.get("CUDA_VISIBLE_DEVICES", "0"):
        parser.error("select a single GPU with CUDA_VISIBLE_DEVICES")
    pair_dir.mkdir(parents=True)
    common = [
        "--device",
        args.device,
        "--num-envs",
        str(num_envs),
        "--rollout-steps",
        "50",
        "--num-minibatches",
        "4" if gpu else "2",
        "--updates",
        str(args.updates),
        "--control-mode",
        args.control_mode,
        "--sim-freq",
        "100",
        "--control-freq",
        "20",
        "--seed",
        str(args.seed),
        "--eval-num-envs",
        str(eval_num_envs),
        "--eval-seed",
        "10000",
        "--eval-every",
        str(args.eval_every),
        "--checkpoint-every",
        str(args.eval_every),
        "--success-threshold",
        "0.8",
    ]
    commands = {
        "physx": [str(ms3_python), str(EXAMPLE / "physx.py")],
        "newton": [sys.executable, "-m", "examples.baselines.ppo.ppo"],
    }
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    order = list(commands) if args.seed % 2 else list(reversed(commands))
    configs, results = {}, {}
    for name in order:
        print(f"Running {name} (seed {args.seed}, {args.control_mode})", flush=True)
        configs[name], results[name] = run_backend(
            name, commands[name], pair_dir, common
        )
    verify_match(configs["physx"], configs["newton"])
    summary = {"git_revision": revision, "order": order, "runs": results}
    (pair_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(pair_dir / "summary.json", flush=True)


if __name__ == "__main__":
    main()
