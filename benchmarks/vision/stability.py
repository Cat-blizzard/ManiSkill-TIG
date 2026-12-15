"""Track live and cached memory during observation, reconfiguration and shutdown."""

from __future__ import annotations

import argparse
import gc
import json
import time
import weakref
from pathlib import Path
from typing import Any

import numpy as np
import warp as wp

from benchmarks.vision.references import ResourceRefs, live_counts, watch_resources
from benchmarks.vision.throughput import memory_sample, occupancy
from mani_skill.vision.env import VisionEnv, make_vision
from mani_skill.vision.pick_cube import pick_cube_cameras
from mani_skill.vision.rendering import Backend


def exercise(
    *,
    device: str,
    renderer: Backend,
    worlds: int,
    steps: int,
    cycles: int,
    graph: bool,
) -> dict[str, Any]:
    """Run a long observation phase, then alternate reuse and fresh construction."""
    if min(worlds, steps, cycles) <= 0:
        raise ValueError("worlds, steps and cycles must be positive")
    gpu = wp.get_device(device)
    if renderer == "osmesa" and gpu.is_cuda:
        raise ValueError("choose CPU for software stability checks")
    records: list[dict[str, Any]] = []
    start = occupancy()
    retired: list[ResourceRefs] = []

    def sample(stage: str, n: int) -> None:
        if gpu.is_cuda:
            wp.synchronize_device(gpu)
        alive = live_counts(retired)
        if any(
            n_live and not key.startswith("native_") for key, n_live in alive.items()
        ):
            raise AssertionError(
                f"retired visual resources still reachable at {stage} {n}: {alive}"
            )
        records.append(
            {
                "stage": stage,
                "index": n,
                **memory_sample([gpu]),
                "fd_count": sum(
                    fd.is_symlink() for fd in Path("/proc/self/fd").iterdir()
                ),
                "retired_bindings": len(retired),
                "alive": alive,
            }
        )

    def open_view() -> VisionEnv:
        return make_vision(
            num_envs=worlds,
            physics_backend=f"newton.mj_warp:{device}",
            renderer=renderer,
            use_cuda_graph=graph,
            cameras=pick_cube_cameras(64, 64),
            obs_mode="rgbd",
            output="numpy" if renderer == "osmesa" else "warp",
            render_mode="rgb_array",
        )

    def pointers(env: VisionEnv) -> tuple[int, ...]:
        if renderer == "osmesa":
            return ()
        return tuple(
            buf.ptr
            for frame in env.capture(copy=False).values()
            for buf in frame.data.values()
        )

    sample("initial", 0)
    started = time.perf_counter()
    resets = 0
    with open_view() as view:
        view.reset(seed=42)
        runtime = view.get_runtime_config()
        reference = view.render()
        storage = pointers(view)
        for _ in range(10):
            view.step(None)
        view.reset(seed=42)
        sample("steady", 0)
        for t in range(1, steps + 1):
            # Owned outputs are discarded after each read, as in an online consumer.
            _, _, terminated, truncated, _ = view.step(None)
            done = np.flatnonzero(terminated | truncated)
            if len(done):
                view.reset(env_idx=done.tolist())
                resets += len(done)
            if t % max(1, steps // 10) == 0 or t == steps:
                if storage != pointers(view) or view.binding_generation != 1:
                    raise AssertionError(
                        "a stable observation overwrote the resource binding"
                    )
                view.render()
                sample("steady", t)
        gc.collect()
        sample("steady_collected", steps)
        for i in range(1, cycles + 1):
            retired.append(watch_resources(view, view.env))
            view.reset(reconfigure=True, seed=42)
            np.testing.assert_array_equal(view.render(), reference)
            if view.binding_generation != i + 1:
                raise AssertionError("missed a model replacement")
            sample("rebound", i)
        retired.append(watch_resources(view, view.env))
        view.close()
        view.close()
        sample("closed", 0)
        view.reset(seed=42)
        np.testing.assert_array_equal(view.render(), reference)
        if view.binding_generation != cycles + 2:
            raise AssertionError("reopen did not create a new camera binding")
        sample("reopened", 0)
        retired.append(watch_resources(view, view.env))
    refs = [weakref.ref(view)]
    del view
    gc.collect()
    sample("released", 0)
    for i in range(1, cycles + 1):
        with open_view() as fresh:
            fresh.reset(seed=42)
            np.testing.assert_array_equal(fresh.render(), reference)
            fresh.step(None)
            sample("fresh", i)
            retired.append(watch_resources(fresh, fresh.env))
        fresh.close()
        sample("fresh_closed", i)
        refs.append(weakref.ref(fresh))
        del fresh
        gc.collect()
        sample("released", i)
        if any(ref() is not None for ref in refs):
            raise AssertionError("wrapper still reachable after close and collection")
    return {
        "runtime": runtime,
        "steps": steps,
        "cycles": cycles,
        "elapsed_s": time.perf_counter() - started,
        "reset_worlds": resets,
        "stable_buffers_checked": len(storage),
        "collected_wrappers": len(refs),
        "retired_bindings": len(retired),
        "samples": records,
        "occupation_start": start,
        "occupation_end": occupancy(),
    }


def main() -> None:
    """Use one small bounded run per device and renderer."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--renderer", choices=("newton", "osmesa"), default="newton")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--worlds", type=int, default=1)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--cycles", type=int, default=5)
    parser.add_argument("--graph", action="store_true")
    args = parser.parse_args()
    output: Path = args.out
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf8") as stream:
        result = exercise(**{k: v for k, v in vars(args).items() if k != "out"})
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Recorded {len(result['samples'])} lifecycle samples in {output}")


if __name__ == "__main__":
    main()
