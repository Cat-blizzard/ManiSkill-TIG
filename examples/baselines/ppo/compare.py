"""Run a matched state PPO comparison against the pinned MS3 environment."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
EXAMPLE = Path(__file__).resolve().parent
DEFAULT_EPISODE_SECONDS = Fraction(5, 2)
NEWTON_INTEGRATORS = ("euler", "rk4", "implicit", "implicitfast", "discrete")


def record_revision(pair_dir: Path) -> dict[str, Any]:
    """Record the MS4 code in use, including staged edits and local Python modules."""

    def git(*args: str) -> bytes:
        return subprocess.check_output(["git", *args], cwd=ROOT)

    paths = ("mani_skill", "examples/baselines/ppo", "pyproject.toml", "uv.lock")
    revision = git("rev-parse", "HEAD").decode().strip()
    patch = git("diff", "--binary", "--no-ext-diff", revision, "--", *paths)
    untracked = git("ls-files", "-oz", "--exclude-standard", "--", *paths)
    hashes = {
        os.fsdecode(name): hashlib.sha256(
            (ROOT / os.fsdecode(name)).read_bytes()
        ).hexdigest()
        for name in untracked.split(b"\0")
        if name.endswith(b".py")
    }
    if patch:
        (pair_dir / "source.patch").write_bytes(patch)
    return {
        "git_revision": revision,
        "git_dirty": bool(patch or hashes),
        "source_patch_sha256": hashlib.sha256(patch).hexdigest() if patch else None,
        "untracked_python_sha256": hashes,
    }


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
    updates: dict[int, dict[str, Any]] = {}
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
        "training_to_sustained_seconds": (
            updates[sustained["update"]]["training_seconds"] if sustained else None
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
        "bootstrap_mode",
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


def verify_clock(
    name: str, config: dict[str, Any], clock: dict[str, int | float]
) -> None:
    expected = {
        **clock,
        "effective_sim_freq": clock["sim_freq"],
        "effective_control_freq": clock["control_freq"],
    }
    for field, value in expected.items():
        actual = config.get(field)
        if actual != value:
            raise ValueError(f"{name} reported {field}={actual!r}, expected {value!r}")


def positive_seconds(value: str) -> Fraction:
    try:
        seconds = Fraction(value)
    except (ValueError, ZeroDivisionError):
        raise argparse.ArgumentTypeError(
            "episode seconds must be a positive number"
        ) from None
    if seconds <= 0:
        raise argparse.ArgumentTypeError("episode seconds must be a positive number")
    return seconds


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
    parser.add_argument("--rollout-steps", type=int, default=50)
    parser.add_argument("--num-minibatches", type=int)
    parser.add_argument("--update-epochs", type=int, default=4)
    parser.add_argument("--gamma", type=float, default=0.8)
    parser.add_argument("--gae-lambda", type=float, default=0.9)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--target-kl", type=float)
    parser.add_argument("--steel-rows", type=int)
    parser.add_argument("--steel-deterministic-solve", action="store_true")
    parser.add_argument(
        "--bootstrap-mode",
        choices=("timeout_only", "ms3_final_value", "absorbing_success"),
        default="timeout_only",
    )
    parser.add_argument("--newton-collide-every-substep", action="store_true")
    parser.add_argument("--eval-every", type=int, default=8)
    parser.add_argument("--eval-num-envs", type=int)
    parser.add_argument(
        "--sim-freq", type=int, default=100, help="Physics frequency in Hz"
    )
    parser.add_argument(
        "--control-freq", type=int, default=20, help="Control frequency in Hz"
    )
    horizon = parser.add_mutually_exclusive_group()
    horizon.add_argument(
        "--episode-seconds",
        type=positive_seconds,
        default=DEFAULT_EPISODE_SECONDS,
        help="Simulated seconds per episode (default 2.5)",
    )
    horizon.add_argument(
        "--max-episode-steps", type=int, help="Set the horizon in control steps"
    )
    parser.add_argument(
        "--newton-solver", choices=("mj_warp", "steel"), default="mj_warp"
    )
    parser.add_argument(
        "--newton-integrator",
        choices=NEWTON_INTEGRATORS,
        help="Override the Newton integrator for this comparison",
    )
    args = parser.parse_args()
    if args.bootstrap_mode == "absorbing_success" and not 0 <= args.gamma < 1:
        parser.error("absorbing_success requires 0 <= gamma < 1")
    if args.target_kl is not None and not 0 < args.target_kl < float("inf"):
        parser.error("--target-kl must be positive and finite")
    if args.newton_solver != "steel" and (
        args.steel_rows is not None or args.steel_deterministic_solve
    ):
        parser.error("Steel options require --newton-solver steel")
    if args.steel_rows is not None and args.steel_rows < 1:
        parser.error("--steel-rows must be positive")
    if args.newton_solver == "steel" and args.newton_integrator is not None:
        parser.error("Steel uses a fixed integration scheme. Omit --newton-integrator.")
    if min(args.sim_freq, args.control_freq) <= 0 or args.sim_freq % args.control_freq:
        parser.error("--sim-freq must be a positive multiple of --control-freq")

    max_episode_steps = args.max_episode_steps
    if max_episode_steps is None:
        steps = args.episode_seconds * args.control_freq
        if steps.denominator != 1:
            parser.error(
                f"{args.episode_seconds} simulated seconds at {args.control_freq} Hz "
                "does not give a whole number of control steps. Choose "
                "--episode-seconds or --max-episode-steps accordingly."
            )
        max_episode_steps = steps.numerator
    if max_episode_steps < 1:
        parser.error("--max-episode-steps must be positive")

    clock = {
        "sim_freq": args.sim_freq,
        "control_freq": args.control_freq,
        "max_episode_steps": max_episode_steps,
        "episode_seconds": max_episode_steps / args.control_freq,
        "physics_steps_per_control": args.sim_freq // args.control_freq,
    }
    gpu = args.device == "cuda"
    num_envs = args.num_envs if args.num_envs is not None else (128 if gpu else 1)
    eval_num_envs = (
        args.eval_num_envs if args.eval_num_envs is not None else (32 if gpu else 1)
    )
    if eval_num_envs < 1:
        parser.error("--eval-num-envs must be positive for a paired comparison")
    batches = (
        args.num_minibatches if args.num_minibatches is not None else (4 if gpu else 2)
    )
    if (
        min(
            num_envs,
            args.rollout_steps,
            args.updates,
            args.update_epochs,
            args.eval_every,
            batches,
        )
        < 1
    ):
        parser.error(
            "environment, rollout, update, epoch, evaluation and minibatch counts must be positive"
        )
    if num_envs * args.rollout_steps % batches:
        parser.error("--num-minibatches must divide --num-envs * --rollout-steps")
    if not (
        0 < args.learning_rate < math.inf
        and 0 <= args.gamma <= 1
        and 0 <= args.gae_lambda <= 1
    ):
        parser.error(
            "expected a positive finite learning rate and gamma/GAE lambda in [0, 1]"
        )
    if args.seed == 10000:
        parser.error("evaluation uses seed 10000, choose a different training seed")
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
        str(args.rollout_steps),
        "--num-minibatches",
        str(batches),
        "--update-epochs",
        str(args.update_epochs),
        "--gamma",
        str(args.gamma),
        "--gae-lambda",
        str(args.gae_lambda),
        "--bootstrap-mode",
        args.bootstrap_mode,
        "--learning-rate",
        str(args.learning_rate),
        "--updates",
        str(args.updates),
        "--control-mode",
        args.control_mode,
        "--sim-freq",
        str(args.sim_freq),
        "--control-freq",
        str(args.control_freq),
        "--max-episode-steps",
        str(max_episode_steps),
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
    if args.target_kl is not None:
        common.extend(["--target-kl", str(args.target_kl)])
    commands["newton"].extend(["--solver", args.newton_solver])
    if args.steel_rows is not None:
        commands["newton"].extend(["--steel-rows", str(args.steel_rows)])
    if args.steel_deterministic_solve:
        commands["newton"].append("--steel-deterministic-solve")
    if args.newton_integrator is not None:
        commands["newton"].extend(["--integrator", args.newton_integrator])
    if args.newton_collide_every_substep:
        commands["newton"].append("--collide-every-substep")
    revision = record_revision(pair_dir)
    order = list(commands) if args.seed % 2 else list(reversed(commands))
    configs: dict[str, dict[str, Any]] = {}
    results: dict[str, dict[str, Any]] = {}
    for name in order:
        print(f"Running {name} (seed {args.seed}, {args.control_mode})", flush=True)
        configs[name], results[name] = run_backend(
            name, commands[name], pair_dir, common
        )
        verify_clock(name, configs[name], clock)
        if (
            name == "newton"
            and configs[name].get("effective_solver") != args.newton_solver
        ):
            raise ValueError("Newton solver readback did not match --newton-solver")
        if name == "newton" and args.newton_integrator is not None:
            effective = configs[name].get("effective_integrator")
            if effective != args.newton_integrator:
                raise ValueError(
                    f"Newton reported integrator {effective!r}, "
                    f"expected {args.newton_integrator!r}"
                )
    verify_match(configs["physx"], configs["newton"])
    summary = {
        **revision,
        "order": order,
        "clock": clock,
        "newton_solver": configs["newton"]["effective_solver"],
        "newton_integrator": configs["newton"]["effective_integrator"],
        "newton_runtime": configs["newton"]["runtime"],
        "newton_eval_runtime": configs["newton"]["eval_runtime"],
        "runs": results,
    }
    (pair_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(pair_dir / "summary.json", flush=True)


if __name__ == "__main__":
    main()
