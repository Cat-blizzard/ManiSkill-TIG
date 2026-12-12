"""Measure PickCube rendering and end-to-end control latency with synchronized devices."""

from __future__ import annotations

import argparse
import gc
import importlib.metadata
import json
import os
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import numpy as np
import warp as wp

from mani_skill.envs import make
from mani_skill.vision import Appearance, Camera, look_at, make_renderer
from mani_skill.vision.newton_source import NewtonSource
from mani_skill.vision.output import CHANNELS, Channel
from mani_skill.vision.pick_cube import pick_cube_cameras


def memory_sample(devices: list[wp.Device]) -> dict[str, int | None]:
    """Sample Linux RSS, this process's NVIDIA allocation and Warp pool counters."""
    status = Path("/proc/self/status").read_text(encoding="utf-8").splitlines()
    result: dict[str, int | None] = {
        "rss_bytes": next(
            int(row.split()[1]) * 1024 for row in status if row.startswith("VmRSS:")
        )
    }
    gpu = [device for device in devices if device.is_cuda]
    if gpu:
        for device in gpu:
            if wp.is_mempool_enabled(device):
                result[f"{device}_pool_bytes"] = int(
                    wp.get_mempool_used_mem_current(device)
                )
                result[f"{device}_pool_peak_bytes"] = int(
                    wp.get_mempool_used_mem_high(device)
                )
        try:
            rows = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-compute-apps=pid,used_gpu_memory",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=8,
            )
            samples = [
                int(row.split(",")[1])
                for row in rows.splitlines()
                if row.split(",")[0].strip() == str(os.getpid())
            ]
            result["nvidia_process_mib"] = sum(samples) if samples else None
        except (ValueError, OSError, subprocess.SubprocessError):
            result["nvidia_process_mib"] = None
    return result


def occupancy() -> dict[str, Any]:
    """Sample load on the selected physical device outside the timed region."""
    uuid = os.environ.get("MS4_VISION_GPU_UUID")
    if not uuid:
        return {"visibility": os.environ.get("CUDA_VISIBLE_DEVICES")}

    def query(key: str, fields: str) -> list[str]:
        return (
            subprocess.check_output(
                [
                    "nvidia-smi",
                    "-i",
                    uuid,
                    f"--query-{key}={fields}",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=8,
            )
            .strip()
            .splitlines()
        )

    fields = (
        "index,name,uuid,driver_version,memory.total,memory.used,utilization.gpu,pstate"
    )
    apps = query("compute-apps", "pid,used_gpu_memory")
    return {
        "physical_gpu": dict(
            zip(fields.split(","), query("gpu", fields)[0].split(", "), strict=True)
        ),
        "process_mib": [line.split(", ")[-1] for line in apps],
        "unix_s": time.time(),
    }


def _activities(operation: Callable[[], Any]) -> dict[str, Any]:
    """Count Warp-visible copies and graph launches in a separate diagnostic call."""
    wp.timing_begin(cuda_filter=wp.TIMING_MEMCPY | wp.TIMING_GRAPH)
    try:
        operation()
    finally:
        records: list[Any] = wp.timing_end()
    events: dict[str, Any] = {}
    for item in records:
        event = events.setdefault(item.name, {"count": 0, "elapsed_ms": 0.0})
        event["count"] += 1
        event["elapsed_ms"] += item.elapsed
    return events


def _measure(
    operation: Callable[[], Any], wait: Callable[[], None], repeats: int, worlds: int
) -> dict[str, Any]:
    """Synchronize every sample and keep the distribution for later inspection."""
    samples: list[float] = []
    submitted: list[float] = []
    wait()
    for _ in range(repeats):
        start = time.perf_counter_ns()
        operation()
        host_end = time.perf_counter_ns()
        wait()
        samples.append((time.perf_counter_ns() - start) * 1e-6)
        submitted.append((host_end - start) * 1e-6)
    return {
        "mean_ms": float(np.mean(samples)),
        "median_ms": float(np.median(samples)),
        "p95_ms": float(np.percentile(samples, 95)),
        "worlds_per_s": worlds * 1000 / float(np.mean(samples)),
        "samples_ms": samples,
        "host_return_ms": submitted,
    }


def benchmark(args: argparse.Namespace) -> dict[str, Any]:
    """Run one placement and batch size in a fresh process to isolate memory readings."""
    selected: tuple[Channel, ...] = cast(tuple[Channel, ...], tuple(args.channels))
    cameras = list(pick_cube_cameras(args.width, args.height)[: args.views])
    if args.views == 3:
        cameras.append(
            Camera(
                "top",
                cameras[0].intrinsics,
                look_at((0, 0, 0.85), (0, 0, 0), (0, 1, 0)),
            )
        )
    config = None
    if getattr(args, "eager_physics", False):
        if not args.physics.startswith("newton.mj_warp:"):
            raise ValueError("physics graph comparison uses PickCube MuJoCo Warp")
        from mani_skill.sim.newton.sim import NewtonSimConfig

        config = NewtonSimConfig(viewer_backend="viser", use_cuda_graph=False)
    occupancy_before = occupancy()
    started = time.perf_counter()
    env = make(
        "PickCube-v1",
        num_envs=args.worlds,
        physics_backend=args.physics,
        sim_config=config,
    )
    try:
        env.reset(seed=42)
        physics = wp.get_device(env.backend.physics_device_id)
        render = wp.get_device(args.device)
        devices = [physics] if render == physics else [physics, render]

        def sync() -> None:
            """Include all work on the participating devices in the measured interval."""
            for device in devices:
                if device.is_cuda:
                    wp.synchronize_device(device)

        def step() -> None:
            """Advance one full native state step with the original reward and flags."""
            env.step(None)

        sync()
        startup = time.perf_counter() - started
        for _ in range(args.warmup):
            step()
        sync()
        env.reset(seed=42)
        pure = _measure(env.step_action, sync, args.repeats, args.worlds)
        env.reset(seed=42)
        state_only = _measure(step, sync, args.repeats, args.worlds)
        env.reset(seed=42)
        runtime = env.get_runtime_config()
        before = memory_sample(devices)
        started = time.perf_counter()
        source = NewtonSource(env)
        options = Appearance(textures=not args.no_textures, shadows=args.shadows)
        with make_renderer(
            source.scene,
            cameras,
            renderer=args.renderer,
            device=str(render),
            channels=selected,
            appearance=options,
            use_cuda_graph=args.render_graph,
        ) as renderer:
            sync()
            bind_seconds = time.perf_counter() - started

            def capture() -> None:
                """Request device outputs only. Optionally keep private image copies."""
                renderer.capture(source.read(), copy=args.copy)

            def pipeline() -> None:
                """Measure native state step, visual synchronization and all camera outputs."""
                step()
                capture()

            def download() -> None:
                """Measure capture and explicit transfer to detached NumPy arrays."""
                for image in renderer.capture(source.read(), copy=False).values():
                    image.numpy()

            started = time.perf_counter()
            capture()
            sync()
            first_seconds = time.perf_counter() - started
            first_memory = memory_sample(devices)
            for _ in range(args.warmup):
                pipeline()
            sync()
            ready = memory_sample(devices)
            images = _measure(capture, sync, args.repeats, args.worlds)
            images["camera_images_per_s"] = images["worlds_per_s"] * len(cameras)
            started = time.perf_counter_ns()
            for _ in range(args.repeats):
                capture()
            sync()
            duration = (time.perf_counter_ns() - started) * 1e-9
            images["queued_images_per_s"] = (
                args.repeats * args.worlds * len(cameras) / duration
            )
            env.reset(seed=42)
            end_to_end = _measure(pipeline, sync, args.repeats, args.worlds)
            end_to_end["camera_images_per_s"] = end_to_end["worlds_per_s"] * len(
                cameras
            )
            host = _measure(download, sync, args.repeats, args.worlds)
            after = memory_sample(devices)
            borrowed = renderer.capture(source.read(), copy=False)

            def transfer() -> None:
                for frame in borrowed.values():
                    frame.numpy()

            payload_bytes = sum(
                int(buf.size) * (1 if key == "rgb" else 4)
                for sample in borrowed.values()
                for key, buf in sample.data.items()
            )
            host_only = _measure(transfer, sync, args.repeats, args.worlds)
            borrowed.clear()
            activity: dict[str, Any] = {}
            if render.is_cuda:
                activity = {
                    "render": _activities(capture),
                    "capture_to_numpy": _activities(download),
                    "native_step": _activities(step),
                }
        gc.collect()
        sync()
        closed = memory_sample(devices)
        env.close()
        gc.collect()
        sync()
        return {
            "seed": 42,
            "worlds": args.worlds,
            "cameras": [c.name for c in cameras],
            "width": args.width,
            "height": args.height,
            "channels": selected,
            "textures": options.textures,
            "shadows": options.shadows,
            "copy": args.copy or args.renderer == "osmesa",
            "physics": args.physics,
            "renderer": args.renderer,
            "driver": getattr(renderer, "driver", None),
            "render": str(render),
            "device_names": [str(getattr(d, "name", d)) for d in devices],
            "physics_graph": runtime["simulation"]["compiled"]["cuda_graph"],
            "render_graph": args.render_graph,
            "warmup": args.warmup,
            "repeats": args.repeats,
            "versions": {
                name: importlib.metadata.version(name)
                for name in ("newton", "warp-lang", "mujoco-warp", "numpy")
            },
            "env_seconds": startup,
            "bind_seconds": bind_seconds,
            "first_frame_seconds": first_seconds,
            "control_only": pure,
            "state_only": state_only,
            "channel_payload_bytes": payload_bytes,
            "transfer_only": host_only,
            "warp_activities": activity,
            "occupation_start": occupancy_before,
            "occupation_end": occupancy(),
            "render_only": images,
            "step_and_render": end_to_end,
            "capture_to_numpy": host,
            "before_bind": before,
            "after_first": first_memory,
            "after_renderer_close": closed,
            "after_task_close": memory_sample(devices),
            "after_warmup": ready,
            "after_measurement": after,
        }
    finally:
        env.close()


def main() -> None:
    """Persist a single benchmark as JSON, including warm-up and sample counts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--renderer", choices=("newton", "osmesa"), default="newton")
    parser.add_argument("--physics", default="newton.mj_warp:cpu")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--worlds", type=int, default=1)
    parser.add_argument("--views", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--eager-physics", action="store_true")
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--height", type=int, default=96)
    parser.add_argument(
        "--channels", nargs="+", choices=CHANNELS, default=["rgb", "depth"]
    )
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--no-textures", action="store_true")
    parser.add_argument("--render-graph", action="store_true")
    parser.add_argument("--shadows", action="store_true")
    parser.add_argument(
        "--copy", action="store_true", help="Include a device-local copy"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.repeats <= 50 or not 1 <= args.warmup <= 50:
        parser.error("use 1 to 50 steps per PickCube episode")
    result = benchmark(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    print(
        f"{result['worlds']} worlds, {len(result['cameras'])} views, "
        f"{result['render_only']['camera_images_per_s']:.1f} images/s, "
        f"{result['step_and_render']['median_ms']:.3f} ms median step and render"
    )


if __name__ == "__main__":
    main()
