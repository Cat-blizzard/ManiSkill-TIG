"""Sample Linux PickCube resource retention across independent environment lifetimes."""

import argparse
import gc
import hashlib
import json
import math
import os
import platform
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks.common.run_info import gpu_info, nvidia_smi


def resources(uuid: str | None) -> dict[str, int | float]:
    """Read current process usage and distinguish it from device-wide load."""
    lines = Path("/proc/self/status").read_text().splitlines()
    rss = next(line for line in lines if line.startswith("VmRSS:"))
    # Materialize first so /proc/self/fd itself is closed before counting.
    descriptors = list(Path("/proc/self/fd").iterdir())
    result: dict[str, int | float] = {
        "rss_mib": int(rss.split()[1]) / 1024,
        "fds": sum(path.is_symlink() for path in descriptors),
    }
    if uuid is not None:
        result.update(gpu_resources(uuid))
    return result


def gpu_resources(uuid: str) -> dict[str, int]:
    """Integrate only this PID's memory on the selected physical device."""
    loads = nvidia_smi("uuid,utilization.gpu")
    processes = nvidia_smi("gpu_uuid,pid,used_memory", target="--query-compute-apps")
    on_device = [(int(pid), int(mib)) for gpu, pid, mib in processes if gpu == uuid]
    own = [mib for pid, mib in on_device if pid == os.getpid()]
    utilization = [int(load) for gpu, load in loads if gpu == uuid]
    if len(own) != 1 or len(utilization) != 1:
        raise RuntimeError(f"missing or ambiguous GPU telemetry for {uuid}")
    return dict(
        vram_mib=own[0],
        gpu_util_pct=utilization[0],
        other_compute_processes=len(on_device) - 1,
    )


def metrics(samples: list[dict[str, Any]], cuda: bool) -> dict[str, float]:
    """Compute observed maxima and signed post-close drift, without leak verdicts."""
    rates = [s["env_steps_per_s"] for s in samples]
    if len(rates) < 2 or not all(math.isfinite(v) and v > 0 for v in rates):
        raise ValueError("require at least two valid timing samples")
    result = {"median_env_steps_per_s": statistics.median(rates)}
    fields = ["rss_mib", "fds"] + (["vram_mib"] if cuda else [])
    for key in fields:
        live = [s["live"][key] for s in samples]
        closed = [s["closed"][key] for s in samples]
        if not all(math.isfinite(v) and v >= 0 for v in live + closed):
            raise ValueError(f"invalid {key} telemetry")
        result[f"max_sampled_{key}"] = max(live + closed)
        result[f"closed_delta_{key}"] = closed[-1] - closed[0]
    return result


def measure(device: str, cycles: int, report: dict[str, Any]) -> None:
    """Warm up once and measure synchronous public steps in fresh two-world tasks."""
    if cycles < 2:
        raise ValueError("need at least two measured cycles")
    gpu: dict[str, Any] = {}
    if device == "cuda":
        visible = os.getenv("CUDA_VISIBLE_DEVICES", "")
        if not visible.isdigit() or not (gpu := gpu_info(int(visible))):
            raise ValueError("expose exactly one reserved GPU by physical index")
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    import warp as wp

    from mani_skill.envs import make

    target = "cuda:0" if gpu else "cpu"
    actions = np.random.default_rng(41).uniform(-0.4, 0.4, (8, 2, 8)).astype(np.float32)
    workload: dict[str, Any] = {
        "host": platform.node(),
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "gpu": gpu,
        "cycles": cycles,
        "reset_seed": 55,
        "actions_sha256": hashlib.sha256(actions.tobytes()).hexdigest(),
    }
    samples: list[dict[str, Any]] = []
    report.update(workload=workload, samples=samples)
    for index in range(cycles + 1):
        env = make(
            "PickCube-v1",
            num_envs=2,
            physics_backend=f"newton.mj_warp:{target}",
            max_episode_steps=len(actions),
            control_mode="pd_joint_delta_pos",
        )
        try:
            initial, _ = env.reset(seed=55)
            fingerprint = hashlib.sha256(initial.tobytes()).hexdigest()
            if fingerprint != workload.setdefault("initial_sha256", fingerprint):
                raise ValueError("different initial states across repeated lifetimes")
            runtime = env.get_runtime_config()
            report["source"] = runtime.pop("source")
            compiled = runtime["simulation"]["compiled"]
            if (
                compiled["model_device"] != target
                or compiled["solver_implementation"] != "SolverMuJoCo"
                or runtime != workload.setdefault("runtime", runtime)
            ):
                raise ValueError("unexpected or inconsistent execution configuration")
            wp.synchronize()
            start = time.perf_counter()
            results = [env.step(action) for action in actions]
            wp.synchronize()
            elapsed = time.perf_counter() - start
            for step, (obs, reward, done, timeout, info) in enumerate(results, 1):
                if not np.isfinite(obs).all() or not np.all(
                    (0 <= reward) & (reward <= 1)
                ):
                    raise ValueError("invalid PickCube observation or reward")
                np.testing.assert_array_equal(done, info["success"])
                np.testing.assert_array_equal(timeout, [step == len(actions)] * 2)
                np.testing.assert_array_equal(info["elapsed_steps"], [step] * 2)
            np.testing.assert_array_equal(env.reset(seed=55)[0], initial)
            wp.synchronize()
            if (
                hashlib.sha256(actions.tobytes()).hexdigest()
                != workload["actions_sha256"]
            ):
                raise ValueError("actions mutated by the task")
            live = resources(gpu.get("uuid"))
        finally:
            env.close()
        del env, results
        gc.collect()
        wp.synchronize()
        row = {
            "env_steps_per_s": len(actions) * 2 / elapsed,
            "live": live,
            "closed": resources(gpu.get("uuid")),
        }
        if index:
            samples.append(row)
        else:
            report["warmup"] = row
    workload["shared_gpu"] = any(
        s[k].get("other_compute_processes") for s in samples for k in ("live", "closed")
    )
    report["metrics"] = metrics(samples, bool(gpu))
    report["status"] = "sampled"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True, choices=("cpu", "cuda"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--cycles", type=int, default=4)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"status": "incomplete"}
    with args.out.open("x") as stream:
        try:
            measure(args.device, args.cycles, summary)
        except Exception as error:
            summary["error"] = repr(error)
            raise
        finally:
            json.dump(summary, stream, indent=2, allow_nan=False)
