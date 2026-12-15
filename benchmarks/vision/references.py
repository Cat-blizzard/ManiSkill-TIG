"""Look for stale scene lifetimes, separately from CPU allocator retention.

Run each mode in its own process. The optional glibc trim is a diagnostic in
this benchmark process only. No production camera or environment calls it.
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import weakref
from pathlib import Path
from typing import Any, Literal

import numpy as np
import warp as wp

from mani_skill.envs import make
from mani_skill.vision.env import make_vision
from mani_skill.vision.pick_cube import pick_cube_cameras
from mani_skill.vision.rendering import Backend
from mani_skill.vision.scene import Scene

ResourceRefs = dict[str, weakref.ReferenceType[Any]]


def watch_resources(owner: Any, raw: Any) -> ResourceRefs:
    """Inspect the tested implementation only here. Store no strong references."""
    sim = raw.scene.physics_sim
    watched = {"native_scene": raw.scene, "native_sim": sim, "native_model": sim.model}
    if owner is not raw:
        scene: Scene = owner.visual_scene
        watched.update(
            camera=owner._policy,
            recording=owner._recording,
            source=owner._source,
            display_model=getattr(owner._policy, "_model", None),
            sensor=getattr(owner._policy, "_sensor", None),
            recording_model=getattr(owner._recording, "_model", None),
            recording_sensor=getattr(owner._recording, "_sensor", None),
            texture=next(
                (
                    v.mesh.texture
                    for v in scene.visuals
                    if v.mesh is not None and isinstance(v.mesh.texture, np.ndarray)
                ),
                None,
            ),
        )
    return {
        name: weakref.ref(item) for name, item in watched.items() if item is not None
    }


def live_counts(refs: list[ResourceRefs]) -> dict[str, int]:
    """Count only retired generations, including resources initialized lazily."""
    alive: dict[str, int] = {}
    for generation in refs:
        for name, ref in generation.items():
            alive[name] = alive.get(name, 0) + int(ref() is not None)
    return alive


def probe(
    mode: Backend | Literal["raw"],
    cycles: int,
    trim: bool,
    device: str = "cpu",
    worlds: int = 1,
) -> list[dict[str, Any]]:
    """Compare equal native rebuilds and camera rebuilds with explicit collection checkpoints."""
    if not 1 <= cycles <= 24:
        raise ValueError("use 1 to 24 rebuilds per collection interval")
    if not 1 <= worlds <= 64 or device not in ("cpu", "cuda:0"):
        raise ValueError("use 1–64 worlds on CPU or one visible GPU")
    if mode == "osmesa" and device != "cpu":
        raise ValueError("the OSMesa control uses CPU physics")
    target = wp.get_device(device)
    physics = f"newton.mj_warp:{device}"
    samples: list[dict[str, Any]] = []
    refs: list[ResourceRefs] = []
    libc = ctypes.CDLL(None) if trim else None

    def sample(stage: str) -> None:
        if target.is_cuda:
            wp.synchronize_device(target)
        status = Path("/proc/self/status").read_text("utf8").splitlines()
        rss = next(int(s.split()[1]) * 1024 for s in status if s.startswith("VmRSS:"))
        alive = live_counts(refs)
        samples.append(
            {
                "stage": stage,
                "rss_bytes": rss,
                "device": device,
                "worlds": worlds,
                "mode": mode,
                "warp_pool_bytes": int(wp.get_mempool_used_mem_current(target))
                if target.is_cuda and wp.is_mempool_enabled(target)
                else None,
                "alive": alive,
                "gc_count": list(gc.get_count()),
            }
        )
        if any(n and not k.startswith("native_") for k, n in alive.items()):
            raise AssertionError(f"visual resources survived replacement: {alive}")

    if mode == "raw":
        owner: Any = make(
            "PickCube-v1", num_envs=worlds, physics_backend=physics, obs_mode="none"
        )
    else:
        owner = make_vision(
            num_envs=worlds,
            physics_backend=physics,
            use_cuda_graph=target.is_cuda,
            cameras=pick_cube_cameras(64, 64),
            render_mode="rgb_array",
            output="numpy" if mode == "osmesa" else "warp",
            renderer=mode,
        )
    raw: Any = getattr(owner, "env", owner)
    try:
        gc.collect()
        for group in (1, 2):
            for i in range(cycles):
                if owner is not raw:
                    owner.render()
                refs.append(watch_resources(owner, raw))
                owner.reset(reconfigure=True, seed=42)
                sample(f"rebuild-{group}-{i + 1}")
            if group == 2:
                # Also watch the final live generation, including the lazy recorder.
                if owner is not raw:
                    owner.render()
                refs.append(watch_resources(owner, raw))
                owner.close()
                sample("closed")
            gc.collect()
            sample(f"collected-{group}")
            if libc is not None:
                libc.malloc_trim(0)
                sample(f"trimmed-{group}")
    finally:
        owner.close()
    return samples


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("raw", "newton", "osmesa"), required=True)
    parser.add_argument("--cycles", type=int, default=5)
    parser.add_argument("--trim", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    parser.add_argument("--worlds", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    data = probe(args.mode, args.cycles, args.trim, args.device, args.worlds)
    with args.out.open("x", encoding="utf8") as stream:
        json.dump(data, stream, indent=2)
        stream.write("\n")
    print(args.mode, data[-1])


if __name__ == "__main__":
    main()
