"""Measure Newton capacity-check overhead with normal budgets on one idle GPU.

Run with ``python -m benchmarks.capacity_overhead --gpu 3 --out capacity.json``.
"""

from __future__ import annotations

import argparse
import json
import os
from contextlib import nullcontext
from pathlib import Path
from typing import Any, cast


def main() -> None:
    """Replay the same throughput scene in paired measurement orders."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True, help="physical GPU index")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    import warp as wp

    from benchmarks.common.run_info import git_info, gpu_info, package_versions
    from benchmarks.layers.throughput import (
        GROUP_STEPS,
        GROUPS,
        WARMUP,
        gpu_processes,
        summary,
        timed_groups,
    )
    from benchmarks.scenes.env import ParityEnv
    from benchmarks.scenes.throughput import PERIOD, scenes
    from mani_skill.sim.newton.sim import NewtonSim, NewtonSimConfig

    scene = next(scene for scene in scenes() if scene.name == "T2")
    actions = cast(
        Any, wp.array(scene.actions(args.num_envs), dtype=wp.float32, device="cuda:0")
    )
    records: list[dict[str, Any]] = []
    data = {
        "git": git_info(),
        "gpu": gpu_info(args.gpu),
        "versions": package_versions(),
        "other_gpu_processes": gpu_processes(args.gpu),
        "scene": scene.name,
        "num_envs": args.num_envs,
        "seed": args.seed,
        "sim_freq": 240,
        "control_freq": 60,
        "warmup": WARMUP,
        "groups": GROUPS,
        "group_steps": GROUP_STEPS,
        "records": records,
    }
    # Reverse the order for the second pair to reduce warm-up and drift effects.
    modes = ("off", "group", "control", "control", "group", "off")
    for trial, mode in enumerate(modes):
        for graph in (True, False) if trial % 2 == 0 else (False, True):
            env = ParityEnv(
                scene.spec,
                num_envs=args.num_envs,
                device="cuda",
                sim_config=NewtonSimConfig(
                    sim_freq=240,
                    control_freq=60,
                    use_cuda_graph=graph,
                    check_capacity=mode != "off",
                ),
                control_mode="pd_joint_pos",
            )
            try:
                env.reset(seed=args.seed)
                sim = cast(NewtonSim, env.scene.physics_sim)

                def step(t: int, environment: ParityEnv = env) -> None:
                    environment.step(actions[t % PERIOD])

                with sim.defer_capacity_checks() if mode == "group" else nullcontext():
                    timing = timed_groups(
                        step, wp.synchronize, args.gpu, sim.check_capacity
                    )
                result = summary(timing, args.num_envs)
                solver = sim._solver  # pyright: ignore[reportPrivateUsage]
                records.append(
                    {
                        "trial": trial,
                        "mode": mode,
                        "graph": graph,
                        "rigid_contact_max": sim.model.rigid_contact_max,
                        "naconmax": solver.mjw_data.naconmax,
                        "njmax": solver.mjw_data.njmax,
                        **result,
                    }
                )
                ms = result["ms_per_step"]
                print(f"{mode}, graph={graph}: {ms:.4f} ms/control step", flush=True)
            finally:
                env.close()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
