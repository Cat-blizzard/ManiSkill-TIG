"""Representative PickCube performance matrix. Run under the shared GPU gate on CUDA."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Case:
    """A complete camera workload. Each case runs in a fresh interpreter."""

    name: str
    worlds: int
    width: int = 128
    height: int = 128
    views: int = 1
    mode: str = "rgb+depth"
    graph: bool = True
    copy: bool = False
    eager_physics: bool = False
    solver: str = "mj_warp"


def cases(suite: str) -> tuple[Case, ...]:
    """Keep the size sweep comparable and change one variable in selected controls."""
    if suite == "cpu":
        return (
            Case("one", 1, graph=False),
            Case("batch", 16, 64, 64, mode="depth", graph=False),
            Case("dual", 1, 160, 120, 2, graph=False),
            Case("triple", 1, 64, 64, 3, "rgb", graph=False, solver="steel"),
        )
    if suite == "osmesa":
        return (Case("one", 1, graph=False), Case("dual", 1, 160, 120, 2, graph=False))
    return (
        *(Case(f"rgbd-{n}", n) for n in (1, 16, 64, 128, 256)),
        *(Case(k, 64, mode=k) for k in ("rgb", "depth", "segmentation", "pointcloud")),
        Case("owned", 64, copy=True),
        Case("eager-display", 64, graph=False),
        Case("eager-both", 64, graph=False, eager_physics=True),
        Case("low", 64, 64, 64),
        Case("dual", 64, 160, 120, 2),
        Case("triple", 16, 320, 240, 3),
        Case("steel", 64, solver="steel"),
    )


def _check_device() -> None:
    """Decline a subsequent subprocess if another job appeared between cases."""
    uuid = os.environ.get("MS4_VISION_GPU_UUID")
    if not uuid or os.environ.get("CUDA_VISIBLE_DEVICES") != uuid:
        raise RuntimeError("use benchmarks/vision/idle_gpu.sh for the CUDA matrix")
    for _ in range(10):
        values = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                uuid,
                "--query-gpu=utilization.gpu,memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
        util, mib = map(int, values.strip().split(","))
        active = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                uuid,
                "--query-compute-apps=pid",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip()
        if active and active != os.environ.get("MS4_VISION_RESIDENT_PID"):
            raise RuntimeError("unexpected compute process between cases")
        if mib < 900 and util <= (0 if active else 2):
            return
        time.sleep(0.5)
    raise RuntimeError("GPU did not return to idle")


def run(
    out: Path,
    suite: str,
    workloads: tuple[Case, ...],
    repeats: int,
    warmup: int,
    cold: bool,
) -> None:
    """Retain command lines, cache conditions, raw samples and logs beside the index."""
    device = "cuda:0" if suite == "cuda" else "cpu"
    renderer = "osmesa" if suite == "osmesa" else "newton"
    out.mkdir(exist_ok=False, parents=True)
    rows: list[dict[str, Any]] = []
    for case in workloads:
        options = [
            sys.executable,
            "-m",
            "benchmarks.vision.throughput",
            "--physics",
            f"newton.{case.solver}:{device}",
            "--renderer",
            renderer,
            "--device",
            device,
            "--worlds",
            str(case.worlds),
            "--views",
            str(case.views),
            "--width",
            str(case.width),
            "--height",
            str(case.height),
            "--warmup",
            str(warmup),
            "--repeats",
            str(repeats),
            "--channels",
            *case.mode.split("+"),
        ]
        if case.graph:
            options.append("--render-graph")
        if case.copy:
            options.append("--copy")
        if case.eager_physics:
            options.append("--eager-physics")
        path = out / f"{case.name}.json"
        env = os.environ.copy()
        if cold:
            for cache in ("WARP_CACHE_PATH", "CUDA_CACHE_PATH"):
                env[cache] = str((out / "fresh-cache" / cache).resolve())
        if device == "cpu":
            env["CUDA_VISIBLE_DEVICES"] = ""
        else:
            _check_device()
        started = time.perf_counter()
        log = out / f"{case.name}.log"
        with log.open("w", encoding="utf8") as stream:
            subprocess.run(
                [*options, "--out", str(path)],
                stdout=stream,
                stderr=subprocess.STDOUT,
                env=env,
                check=True,
            )
        wall = time.perf_counter() - started
        report = json.loads(path.read_text("utf8"))
        modules = [
            line
            for line in log.read_text("utf8").splitlines()
            if line.startswith("Module ") and "(compiled)" in line
        ]
        rows.append(
            {
                **asdict(case),
                "command": options[1:],
                "result": path.name,
                "process_seconds": wall,
                "empty_cache": cold,
                "compiled_modules": len(modules),
                "compiled_ms": sum(
                    float(line.split(" took ")[-1].split()[0])
                    for line in modules
                    if " took " in line
                ),
            }
        )
        (out / "index.json").write_text(
            json.dumps({"suite": suite, "cases": rows}, indent=2, allow_nan=False)
            + "\n",
            "utf8",
        )
        print(
            case.name,
            round(report["render_only"]["camera_images_per_s"], 1),
            "images/s",
            round(report["step_and_render"]["median_ms"], 3),
            "ms",
            flush=True,
        )


def main() -> None:
    """Select a whole suite or a bounded subset by case name."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--suite", choices=("cpu", "osmesa", "cuda"), default="cpu")
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--cold", action="store_true")
    args = parser.parse_args()
    available = {c.name: c for c in cases(args.suite)}
    names = list(available) if args.cases is None else args.cases
    if len(names) != len(set(names)) or set(names) - set(available):
        parser.error(f"choose distinct names from {list(available)}")
    if args.cold and len(names) != 1:
        parser.error("use one case per empty cache")
    if not 1 <= args.repeats <= 48 or not 1 <= args.warmup <= 48:
        parser.error("use 1–48 iterations within the native horizon")
    run(
        args.out,
        args.suite,
        tuple(available[n] for n in names),
        args.repeats,
        args.warmup,
        args.cold,
    )


if __name__ == "__main__":
    main()
