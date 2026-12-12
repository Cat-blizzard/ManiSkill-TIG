"""Measure one frozen Panda workload in a fresh process on one CUDA device.

Use one invocation per configuration so memory and startup time have an
unambiguous owner. The clocks and motion are shared with the throughput suite.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, cast

import numpy as np
import warp as wp

from benchmarks.common.run_info import gpu_info
from benchmarks.layers import throughput as timing
from benchmarks.scenes import throughput
from benchmarks.scenes.env import ParityEnv
from mani_skill.sim.newton.sim import NewtonSim, NewtonSimConfig
from mani_skill.sim.newton.steel import SteelSimConfig


def measure(
    index: int,
    scene_name: str,
    count: int,
    cfg: NewtonSimConfig | SteelSimConfig,
) -> dict[str, Any]:
    """Run fixed commands with checks at group boundaries and synchronized timing."""
    if count < 1:
        raise ValueError("positive world count required")
    if (cfg.sim_freq, cfg.control_freq) != (240, 60) or not cfg.check_capacity:
        raise ValueError("expected 240/60 Hz and active capacity checking")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(index):
        raise ValueError("select exactly the measured GPU with CUDA_VISIBLE_DEVICES")
    case = next(s for s in throughput.scenes() if s.name == scene_name)
    commands = np.ascontiguousarray(case.actions(count), dtype=np.float32)
    result: dict[str, Any] = {
        "scene": case.name,
        "worlds": count,
        "gpu": gpu_info(index),
        "commands_sha256": hashlib.sha256(commands.tobytes()).hexdigest(),
        "others_before": timing.gpu_processes(index),
        "warmup": timing.WARMUP,
        "group_steps": timing.GROUP_STEPS,
    }
    warp: Any = wp
    actions = warp.array(commands, dtype=wp.float32, device="cuda:0")
    start = time.perf_counter()
    env = ParityEnv(
        case.spec,
        num_envs=count,
        device="cuda:0",
        sim_config=cfg,
        control_mode="pd_joint_pos",
    )
    try:
        env.reset()
        wp.synchronize()
        result["init_seconds"] = time.perf_counter() - start
        sim = cast(NewtonSim, env.scene.physics_sim)
        model: Any = sim
        memory: list[int] = []
        contacts: list[int] = []

        def step(t: int) -> None:
            env.step(actions[t % throughput.PERIOD])

        def sample() -> None:
            sim.check_capacity()
            contacts.append(int(model._contacts.rigid_contact_count.numpy()[0]))
            used = timing.own_memory_mib()
            if used is not None:
                memory.append(used)

        with sim.defer_capacity_checks():
            groups = timing.timed_groups(step, wp.synchronize, index, sample)
        result.update(timing.summary(groups, count))
        result.update(
            contacts_total_at_boundaries=contacts,
            memory_mib_at_boundaries=memory,
            group_seconds=groups["group_seconds"],
            simulated_seconds_per_s=result["env_steps_per_s"] / cfg.control_freq,
            others_after=timing.gpu_processes(index),
            runtime=env.get_runtime_config(),
        )
        compiled = result["runtime"]["simulation"]["compiled"]
        expected = "SolverSteel" if isinstance(cfg, SteelSimConfig) else "SolverMuJoCo"
        if (
            compiled["solver_implementation"] != expected
            or not compiled["capacity_check"]
            or compiled["cuda_graph"] != cfg.use_cuda_graph
        ):
            raise RuntimeError("unexpected execution path")
        return result
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--scene", choices=("T1", "T2", "T3"), default="T2")
    parser.add_argument("--num-envs", type=int, default=1024)
    parser.add_argument("--solver", choices=("mj_warp", "steel"), required=True)
    parser.add_argument("--integrator", choices=("implicitfast", "discrete"))
    parser.add_argument("--iteration-warnings", choices=("backend", "summary"))
    parser.add_argument("--steel-rows", type=int)
    parser.add_argument("--deterministic-solve", action="store_true")
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--collide-every-substep", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("use a fresh output path")
    cfg: SteelSimConfig | NewtonSimConfig
    if args.solver == "steel":
        if args.iteration_warnings is not None:
            parser.error("--iteration-warnings is specific to MuJoCo Warp")
        if args.integrator is not None:
            parser.error("Steel has a fixed integration scheme")
        cfg = SteelSimConfig(
            articulation_constraint_max=SteelSimConfig.articulation_constraint_max
            if args.steel_rows is None
            else args.steel_rows,
            collide_every_substep=args.collide_every_substep,
            use_cuda_graph=not args.eager,
            deterministic_solve=args.deterministic_solve,
        )
    else:
        if args.steel_rows is not None or args.deterministic_solve:
            parser.error("--steel-rows and --deterministic-solve require Steel")
        cfg = NewtonSimConfig(
            integrator=args.integrator or "implicitfast",
            iteration_warnings=args.iteration_warnings or "backend",
            collide_every_substep=args.collide_every_substep,
            use_cuda_graph=not args.eager,
            check_capacity=True,
        )
    report = measure(args.gpu, args.scene, args.num_envs, cfg)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    if args.iteration_warnings == "summary":
        flags = report["runtime"]["simulation"]["iteration_flags_since_compile"]
        print("MJWarp iteration limits", json.dumps(flags))
    print(
        f"{report['env_steps_per_s']:.1f} env steps/s, "
        f"{report['simulated_seconds_per_s']:.1f} simulated seconds/s"
    )


if __name__ == "__main__":
    main()
