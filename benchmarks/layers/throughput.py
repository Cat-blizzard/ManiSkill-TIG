"""Speed: MS4 Newton (MuJoCo Warp) against ManiSkill 3 PhysX GPU on the same GPU
(design 5). Scenes T1-T3 (``benchmarks/scenes/throughput.py``) with 1 to 4096 worlds,
both at 240 Hz physics and 60 Hz control, timing ``env.step`` with actions already on
the GPU and neither observations nor rewards. Each measurement runs in its own process:
50 warm-up control steps, then 5 groups of 200 control steps, the GPU synchronized
before and after each group; the median group gives milliseconds per control step and
environment steps per second. Before each group the GPU's utilization is sampled with
the process idle; a group that finds another program computing waits 5 s and is
measured again (at most 15 times a measurement), and the waits are counted.
When overflow checking is enabled, the GPU tracks each physical step and the host
checks after each timing group, outside the measured interval.

MS4 runs with its CUDA graph (the default) and, in the full suite, once more without
it, where collision detection and the solver's physics steps are timed apart with a
synchronization around each. Without the graph that time is mostly Python launching
kernels one by one, so the GPU's time of what the graph replays is split as well,
inside ``env.step`` with the motion going on: over four periods of the motion (480
control steps) the simulation step runs as a graph of its own between CUDA events on
even steps, collision detection and the physics steps as two graphs with an event
after each on odd steps, and a kernel spinning on the GPU before the first event keeps
the CPU's launching out of the events. The ratio is MS4's environment steps per second
over PhysX's; the project's target G5 is 70 %.
"""

from __future__ import annotations

import json
import os
import statistics
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import warp as wp

from benchmarks.common.run_info import REPO, gpu_info
from benchmarks.scenes import throughput as scenes

if TYPE_CHECKING:
    from benchmarks.report import Context, Section

WARMUP = 50
GROUPS = 5
GROUP_STEPS = 200
SPIN_ITERATIONS = 100_000  # about 0.3 ms on one GPU thread
BUSY_UTILIZATION = 10
"""Percent: an idle GPU (between groups) above this is being used by someone else."""
TARGET = 0.7
"""G5: MS4 at least 70 % of PhysX's environment steps per second."""
REFERENCE = "throughput.json"


# ---------------------------------------------------------------------------------- #
# Measuring (benchmarks/ms3/run.py has the same loop for ManiSkill 3)
# ---------------------------------------------------------------------------------- #
def nvidia_smi(args: list[str]) -> list[list[str]]:
    result = subprocess.run(
        ["nvidia-smi", *args, "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=False,
    )
    return [
        [cell.strip() for cell in line.split(",")]
        for line in result.stdout.strip().splitlines()
        if line.strip()
    ]


def gpu_busy(index: int) -> bool:
    """Whether another program computes on the GPU while this process is idle."""
    time.sleep(1.0)  # let this process's last kernels leave the utilization sample
    samples: list[int] = []
    for _ in range(3):
        rows = nvidia_smi(["--query-gpu=utilization.gpu", f"--id={index}"])
        samples.append(int(rows[0][0]) if rows and rows[0][0].isdigit() else 0)
        time.sleep(0.1)
    return max(samples) > BUSY_UTILIZATION


def gpu_processes(index: int) -> list[dict[str, Any]]:
    """Compute processes on the GPU other than this one."""
    uuid = nvidia_smi(["--query-gpu=uuid", f"--id={index}"])
    if not uuid:
        return []
    rows = nvidia_smi(["--query-compute-apps=gpu_uuid,pid,used_memory"])
    return [
        {"pid": int(r[1]), "memory_mib": int(r[2])}
        for r in rows
        if r[0] == uuid[0][0] and r[1].isdigit() and int(r[1]) != os.getpid()
    ]


def own_memory_mib() -> int | None:
    rows = nvidia_smi(["--query-compute-apps=pid,used_memory"])
    for r in rows:
        if r[0].isdigit() and int(r[0]) == os.getpid():
            return int(r[1])
    return None


@wp.kernel  # pyright: ignore[reportUnknownMemberType, reportUntypedFunctionDecorator]
def _spin(iterations: int, out: wp.array[wp.float32]):
    """Keep one GPU thread busy for a while."""
    x = float(0.0)
    for _i in range(iterations):
        x = x * 0.999 + 1.0
    out[0] = x  # pyright: ignore[reportIndexIssue]


def timed_groups(
    step: Callable[[int], None],
    synchronize: Callable[[], None],
    index: int | None,
    check: Callable[[], None],
) -> dict[str, Any]:
    """Warm up, then time GROUPS groups of GROUP_STEPS steps; ``step(t)`` runs control
    step t. Returns the group times and how many groups were measured again."""
    t = 0
    for _ in range(WARMUP):
        step(t)
        t += 1
    synchronize()
    check()
    seconds: list[float] = []
    retries = 0
    while len(seconds) < GROUPS:
        if index is not None and gpu_busy(index) and retries < 3 * GROUPS:
            retries += 1
            time.sleep(5.0)
            continue
        synchronize()
        began = time.perf_counter()
        for _ in range(GROUP_STEPS):
            step(t)
            t += 1
        synchronize()
        seconds.append(time.perf_counter() - began)
        check()
    return {"group_seconds": seconds, "busy_retries": retries}


def summary(groups: dict[str, Any], num_envs: int) -> dict[str, Any]:
    median = statistics.median(groups["group_seconds"])
    ms = 1000 * median / GROUP_STEPS
    return {
        "ms_per_step": ms,
        "env_steps_per_s": num_envs * 1000 / ms,
        "group_ms_per_step": [1000 * s / GROUP_STEPS for s in groups["group_seconds"]],
        "busy_retries": groups["busy_retries"],
    }


def measure_ms4(
    scene_name: str,
    num_envs: int,
    index: int | None,
    breakdown: bool = True,
    collide_every_substep: bool = False,
) -> dict[str, Any]:
    """MS4's numbers for one scene and number of worlds (run in its own process);
    without ``breakdown`` only with the graph. ``collide_every_substep`` detects
    contacts before every physics step (layer ``contact_frequency``)."""
    from benchmarks.scenes.env import ParityEnv
    from mani_skill.sim.newton.sim import NewtonSim, NewtonSimConfig

    scene = next(s for s in scenes.scenes() if s.name == scene_name)
    result: dict[str, Any] = {
        "others_on_gpu": [] if index is None else gpu_processes(index)
    }

    def build(cuda_graph: bool) -> tuple[ParityEnv, float]:
        began = time.perf_counter()
        env = ParityEnv(
            scene.spec,
            num_envs=num_envs,
            device="cuda",
            sim_config=NewtonSimConfig(
                sim_freq=240,
                control_freq=60,
                use_cuda_graph=cuda_graph,
                collide_every_substep=collide_every_substep,
            ),
            control_mode="pd_joint_pos",
        )
        env.reset()
        wp.synchronize()
        return env, time.perf_counter() - began

    actions = cast(
        Any, wp.array(scene.actions(num_envs), dtype=wp.float32, device="cuda")
    )

    def stepper(env: ParityEnv) -> Callable[[int], None]:
        def step(t: int) -> None:
            env.step(actions[t % scenes.PERIOD])

        return step

    def timed_env(env: ParityEnv) -> dict[str, Any]:
        sim = cast(NewtonSim, env.scene.physics_sim)
        with sim.defer_capacity_checks():
            return timed_groups(stepper(env), wp.synchronize, index, sim.check_capacity)

    env, init = build(True)
    groups = timed_env(env)
    sim: Any = env.scene.physics_sim
    contacts = int(sim._contacts.rigid_contact_count.numpy()[0])  # pyright: ignore[reportPrivateUsage]
    result.update(
        graph=summary(groups, num_envs),
        init_s=init,
        memory_mib=own_memory_mib(),
        contacts_per_world=contacts / num_envs,
        runtime=env.get_runtime_config(),
    )
    env.close()
    if not breakdown:
        return result

    env, _ = build(False)
    result["no_graph"] = summary(timed_env(env), num_envs)
    newton_sim: NewtonSim = env.scene.physics_sim  # pyright: ignore[reportAssignmentType]
    parts = {"collide": 0.0, "physics": 0.0}
    collide = newton_sim._collision_pipeline.collide  # pyright: ignore[reportPrivateUsage]
    physics_step = newton_sim.physics_step

    def timed(part: str, call: Callable[..., None]) -> Callable[..., None]:
        def wrapper(*args: Any, **kwargs: Any) -> None:
            wp.synchronize()
            began = time.perf_counter()
            call(*args, **kwargs)
            wp.synchronize()
            parts[part] += time.perf_counter() - began

        return wrapper

    newton_sim._collision_pipeline.collide = timed("collide", collide)  # pyright: ignore[reportPrivateUsage,reportAttributeAccessIssue]
    newton_sim.physics_step = timed("physics", physics_step)  # pyright: ignore[reportAttributeAccessIssue]
    step = stepper(env)
    with newton_sim.defer_capacity_checks():
        wp.synchronize()
        began = time.perf_counter()
        for k in range(GROUP_STEPS):
            step(k)
        wp.synchronize()
        total = time.perf_counter() - began
    result["breakdown_ms_per_step"] = {
        "collide": 1000 * parts["collide"] / GROUP_STEPS,
        "physics_steps": 1000 * parts["physics"] / GROUP_STEPS,
        "other": 1000 * (total - parts["collide"] - parts["physics"]) / GROUP_STEPS,
        "total_synchronized": 1000 * total / GROUP_STEPS,
    }

    # Without the graph most of the synchronized time is Python launching kernels one
    # by one. What the graph replays is split inside env.step, the motion going on
    # (held targets change the solver's work: T3 at 4096 worlds takes 40 ms a step
    # moving and 25 ms held). Collision detection, the physics steps of a control step
    # and the whole simulation step are captured in graphs of their own. Over four
    # periods of the motion, env.step runs the whole graph on even steps and the other
    # two on odd ones, with CUDA events between. A kernel spinning about 0.3 ms runs
    # before the first event so that the graphs are queued before the GPU reaches it:
    # the events then time the GPU's work and not the CPU launching it.
    newton_sim._collision_pipeline.collide = collide  # pyright: ignore[reportPrivateUsage,reportAttributeAccessIssue]
    newton_sim.physics_step = physics_step  # pyright: ignore[reportAttributeAccessIssue]

    def collide_once() -> None:
        collide(newton_sim.state, newton_sim._contacts)  # pyright: ignore[reportPrivateUsage]

    def captured(call: Callable[[], None]) -> Any:
        with wp.ScopedCapture() as capture:
            call()
        return capture.graph

    # Standalone physics_step() also collides, advances host time and may
    # read capacity counters. Split the actual control path at the first
    # collision. Any later substep collisions stay inside the second graph.
    start_time = newton_sim.sim_time
    plans = [
        [captured(newton_sim._control_step)],  # pyright: ignore[reportPrivateUsage]
        [captured(collide_once), captured(newton_sim._advance_from_contacts)],  # pyright: ignore[reportPrivateUsage]
    ]
    marks: list[list[list[Any]]] = [[], []]
    spun = wp.zeros(1, dtype=wp.float32, device="cuda")  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
    turn = [0]

    def launch_graphs() -> None:
        plan = turn[0] % 2
        turn[0] += 1
        wp.launch(_spin, dim=1, inputs=[SPIN_ITERATIONS, spun], device="cuda")  # pyright: ignore[reportUnknownMemberType]
        events = [wp.Event(enable_timing=True)]
        wp.record_event(events[0])
        for graph in plans[plan]:
            wp.capture_launch(graph)
            events.append(wp.Event(enable_timing=True))
            wp.record_event(events[-1])
        marks[plan].append(events)

    # Keep control_step's clock and check the device at each group boundary.
    newton_sim._control_step = launch_graphs  # pyright: ignore[reportPrivateUsage,reportAttributeAccessIssue]
    with newton_sim.defer_capacity_checks():
        for t in range(GROUP_STEPS, GROUP_STEPS + 10):
            step(t)
    marks[0].clear()
    marks[1].clear()
    if index is not None:
        for _ in range(3):
            if not gpu_busy(index):
                break
            time.sleep(5.0)
    with newton_sim.defer_capacity_checks():
        for t in range(GROUP_STEPS + 10, GROUP_STEPS + 10 + 4 * scenes.PERIOD):
            step(t)
        wp.synchronize()
    result["replay_simulated_seconds"] = newton_sim.sim_time - start_time

    def mean_ms(plan: int, g: int) -> float:
        times = [wp.get_event_elapsed_time(m[g], m[g + 1]) for m in marks[plan]]
        return sum(times) / len(times)

    began_spin, ended_spin = wp.Event(enable_timing=True), wp.Event(enable_timing=True)
    wp.record_event(began_spin)
    wp.launch(_spin, dim=1, inputs=[SPIN_ITERATIONS, spun], device="cuda")  # pyright: ignore[reportUnknownMemberType]
    wp.record_event(ended_spin)
    result["replayed_ms_per_step"] = {
        "spin": wp.get_event_elapsed_time(began_spin, ended_spin),
        "simulation_step": mean_ms(0, 0),
        "collide": mean_ms(1, 0),
        "physics_steps": mean_ms(1, 1),
    }
    env.close()
    return result


def worker(config_path: str) -> None:
    config = json.loads(Path(config_path).read_text())
    result = measure_ms4(
        config["scene"],
        config["num_envs"],
        config["gpu_index"],
        config["breakdown"],
        config.get("collide_every_substep", False),
    )
    Path(config["out"]).write_text(json.dumps(result))


# ---------------------------------------------------------------------------------- #
# Running the processes
# ---------------------------------------------------------------------------------- #
def run_ms4(
    context: Context,
    scene: str,
    num_envs: int,
    breakdown: bool | None = None,
    collide_every_substep: bool = False,
) -> dict[str, Any]:
    """Measure MS4 in a process of its own; ``breakdown`` defaults to the full suite."""
    every = "_every_substep" if collide_every_substep else ""
    name = f"speed_ms4_{scene}_{num_envs}{every}"
    out = context.work_dir / f"{name}.json"
    config = context.work_dir / f"{name}.config.json"
    config.write_text(
        json.dumps(
            {
                "scene": scene,
                "num_envs": num_envs,
                "gpu_index": context.gpu,
                "breakdown": context.suite == "full"
                if breakdown is None
                else breakdown,
                "collide_every_substep": collide_every_substep,
                "out": str(out),
            }
        )
    )
    result = subprocess.run(
        [sys.executable, "-m", "benchmarks.layers.throughput", "worker", str(config)],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=3600,
        check=False,
    )
    if result.returncode != 0:
        tail = (result.stdout + result.stderr)[-3000:]
        raise RuntimeError(f"MS4 speed worker {name} failed:\n{tail}")
    return json.loads(out.read_text())


def ms3_spec(
    scene: scenes.ThroughputScene,
    num_envs: int,
    backend: str,
    freq: tuple[int, int],
    gpu_index: int | None,
    actions_path: Path,
) -> dict[str, Any]:
    spec = scene.spec.to_json()
    spec["sim"] = {"sim_freq": freq[0], "control_freq": freq[1]}
    sim_config: dict[str, Any] = {}
    if backend == "physx_cuda" and num_envs >= 256:
        # As ManiSkill 3's own tasks do for many worlds.
        sim_config["gpu_memory_config"] = {
            "found_lost_pairs_capacity": 2**26,
            "max_rigid_patch_count": 2**20,
            "max_rigid_contact_count": 2**22,
        }
    spec["run"] = {
        "backend": backend,
        "num_envs": num_envs,
        "control_mode": "pd_joint_pos",
        "sim_config": sim_config,
    }
    np.save(actions_path, scene.actions(num_envs))
    spec["task"] = {
        "actions": str(actions_path),
        "warmup": WARMUP,
        "groups": GROUPS,
        "group_steps": GROUP_STEPS,
        "busy_utilization": BUSY_UTILIZATION,
        "gpu_index": gpu_index,
    }
    return spec


def run_ms3(
    context: Context,
    scene: scenes.ThroughputScene,
    num_envs: int,
    backend: str = "physx_cuda",
    freq: tuple[int, int] = (240, 60),
) -> dict[str, Any]:
    from benchmarks.common.ms3 import run_task

    name = f"speed_ms3_{scene.name}_{num_envs}_{backend}_{freq[0]}"
    gpu_index = context.gpu if backend == "physx_cuda" else None
    actions_path = context.work_dir / f"{name}.actions.npy"
    spec = ms3_spec(scene, num_envs, backend, freq, gpu_index, actions_path)
    out = run_task(context, "throughput", spec, f"{name}.json")
    return json.loads(out.read_text())


def key(scene: str, num_envs: int, backend: str = "physx_cuda", freq: int = 240) -> str:
    return f"{scene} N={num_envs} {backend} {freq} Hz"


# ---------------------------------------------------------------------------------- #
# The section
# ---------------------------------------------------------------------------------- #
def _f(x: float | None, digits: int = 2) -> str:
    return "" if x is None else f"{x:.{digits}f}"


def run(context: Context) -> Section:
    from benchmarks.common.ms3 import store_reference
    from benchmarks.report import Check, Section

    full = context.suite == "full"
    plan = [
        (s, n)
        for s in scenes.scenes()
        if full or s.name == "T2"
        for n in (scenes.NUM_ENVS if full else scenes.QUICK_NUM_ENVS)
    ]
    ms4: dict[str, dict[str, Any]] = {}
    ms3: dict[str, dict[str, Any]] = {}
    for scene, n in plan:
        ms4[key(scene.name, n)] = run_ms4(context, scene.name, n)
        if context.live_ms3:
            ms3[key(scene.name, n)] = run_ms3(context, scene, n)
    if context.live_ms3 and full:
        t2 = next(s for s in scenes.scenes() if s.name == "T2")
        for n in scenes.NUM_ENVS:
            ms3[key("T2", n, freq=100)] = run_ms3(context, t2, n, freq=(100, 20))
        for scene in scenes.scenes():
            ms3[key(scene.name, 1, "physx_cpu")] = run_ms3(
                context, scene, 1, "physx_cpu"
            )
    gpu = gpu_info(context.gpu).get("name", "")
    source = "live"
    if context.live_ms3 and context.record_ms3 and full:
        produced = context.work_dir / REFERENCE
        produced.write_text(json.dumps({"gpu": gpu, "results": ms3}, indent=1))
        store_reference(
            context, REFERENCE, produced, "ManiSkill 3 PhysX speed (design 5)"
        )
    if not context.live_ms3:
        path = context.reference_dir / REFERENCE
        stored: dict[str, Any] = json.loads(path.read_text()) if path.exists() else {}
        if stored.get("gpu") == gpu:
            ms3 = stored.get("results", {})
            source = f"stored, same GPU model ({gpu})"
        else:
            source = "not shown: no stored data for this GPU model"

    lines = [
        __doc__.strip() if __doc__ else "",
        "",
        f"GPU: {gpu}. ManiSkill 3 column: {source}.",
        "",
        "| Scene | N | MS4 ms/step | MS4 env steps/s | PhysX ms/step | PhysX env steps/s "
        "| MS4/PhysX | >= 70 % | MS4 no graph ms/step | collide / physics steps / other "
        "(ms, synchronized) | GPU time as graphs: collide / physics steps / whole "
        "simulation step (ms) | MS4 init s / PhysX init s | MS4 / PhysX MiB | MS4 "
        "contacts per world | busy retries |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    below: list[str] = []
    for scene, n in plan:
        k = key(scene.name, n)
        a = ms4[k]
        b = ms3.get(k)
        ratio = a["graph"]["env_steps_per_s"] / b["env_steps_per_s"] if b else None
        if ratio is not None and ratio < TARGET:
            below.append(f"{scene.name} N={n}")
        no_graph = a.get("no_graph", {}).get("ms_per_step")
        parts = a.get("breakdown_ms_per_step", {})
        replayed = a.get("replayed_ms_per_step", {})
        lines.append(
            f"| {scene.name} | {n} | {_f(a['graph']['ms_per_step'], 3)} | "
            f"{a['graph']['env_steps_per_s']:.0f} | {_f(b['ms_per_step'] if b else None, 3)} | "
            f"{'' if not b else format(b['env_steps_per_s'], '.0f')} | {_f(ratio)} | "
            f"{'' if ratio is None else ('yes' if ratio >= TARGET else 'no')} | "
            f"{_f(no_graph, 3)} | {_f(parts.get('collide'), 3)} / "
            f"{_f(parts.get('physics_steps'), 3)} / {_f(parts.get('other'), 3)} | "
            f"{_f(replayed.get('collide'), 3)} / {_f(replayed.get('physics_steps'), 3)} / "
            f"{_f(replayed.get('simulation_step'), 3)} | "
            f"{_f(a['init_s'], 1)} / {_f(b.get('init_s') if b else None, 1)} | "
            f"{a['memory_mib']} / {'' if not b else b.get('memory_mib')} | "
            f"{_f(a['contacts_per_world'], 1)} | "
            f"{a['graph']['busy_retries'] + (b['busy_retries'] if b else 0)} |"
        )
    extra = [k for k in ms3 if " 100 Hz" in k or "physx_cpu" in k]
    if extra:
        lines += [
            "",
            "ManiSkill 3 alone: PhysX GPU at its default 100 Hz physics / 20 Hz control "
            "(a control step covers 50 ms instead of 16.7 ms), and PhysX CPU with 1 world:",
            "",
            "| Run | ms/step | env steps/s | init s | MiB | contacts per world |",
            "|---|---|---|---|---|---|",
            *(
                f"| {k} | {_f(ms3[k]['ms_per_step'], 3)} | {ms3[k]['env_steps_per_s']:.0f} | "
                f"{_f(ms3[k].get('init_s'), 1)} | {ms3[k].get('memory_mib')} | "
                f"{_f(ms3[k].get('contacts_per_world'), 1)} |"
                for k in extra
            ),
        ]
    others = {k: v["others_on_gpu"] for k, v in ms4.items() if v["others_on_gpu"]}
    if others:
        lines += [
            "",
            "Other programs holding memory on the GPU when MS4 started (idle unless "
            f"counted in busy retries): {json.dumps(others)}",
        ]
    check = Check(
        name="MS4 / PhysX GPU speed",
        status="recorded",
        detail=(
            "no PhysX data"
            if not ms3
            else (
                "all at or above 70 %"
                if not below
                else f"below 70 %: {', '.join(below)}"
            )
        ),
    )
    return Section(title="Speed", checks=[check], markdown="\n".join(lines))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "worker":
        worker(sys.argv[2])
    else:
        raise SystemExit("usage: python -m benchmarks.layers.throughput worker CONFIG")
