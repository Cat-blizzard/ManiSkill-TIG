"""Reproducible CPU cost probes. Run in an isolated checkout, without strace."""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import resource
import statistics
import tempfile
import time
from collections.abc import Callable, Mapping
from contextlib import closing
from pathlib import Path
from typing import Any

from mani_skill.asset_manager import (
    AssetCache,
    AssetManager,
    AssetRecorder,
    AssetRegistry,
    AssetSpec,
)
from mani_skill.asset_manager._io import canonical
from mani_skill.asset_manager._snapshot import write_atomic

Record = dict[str, Any]


def _rss() -> int:
    pages = int(Path("/proc/self/statm").read_text().split()[1])
    return pages * os.sysconf("SC_PAGE_SIZE") // 1024


def _measure(call: Callable[[], object]) -> Record:
    gc.collect()
    before = _rss()
    start = time.perf_counter_ns()
    cpu = time.process_time_ns()
    call()
    cpu_elapsed = time.process_time_ns() - cpu
    elapsed = time.perf_counter_ns() - start
    gc.collect()
    return {
        "wall_ms": elapsed / 1e6,
        "cpu_ms": cpu_elapsed / 1e6,
        "rss_before_kib": before,
        "rss_after_kib": _rss(),
        "process_high_water_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }


def _compare(cases: Mapping[str, Callable[[], object]], repeats: int) -> Record:
    rows: dict[str, list[Record]] = {k: [] for k in cases}
    order = list(cases)
    for key in order:
        cases[key]()
    for attempt in range(repeats):
        # Rotate the first arm instead of giving one arm a permanent warm-cache bias.
        i = attempt % len(order)
        for key in order[i:] + order[:i]:
            rows[key].append(_measure(cases[key]))
    return {
        key: {
            "median_wall_ms": statistics.median(r["wall_ms"] for r in samples),
            "median_cpu_ms": statistics.median(r["cpu_ms"] for r in samples),
            "samples": samples,
        }
        for key, samples in rows.items()
    }


def files(root: Path, count: int, repeats: int) -> Record:
    """Pinned glTF reference graph with small files and one larger buffer."""
    entries: list[Record] = []
    for i in range(count):
        name = f"set{i % 16:02d}/chunk{i:06d}.bin"
        path = root / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(i.to_bytes(8, "little") * 8)
        entries.append({"uri": name, "byteLength": 64})
    size = 8 << 20
    (root / "payload.bin").write_bytes(bytes(range(256)) * (size // 256))
    entries.append({"uri": "payload.bin", "byteLength": size})
    source = root / "assembly.gltf"
    source.write_text(json.dumps({"asset": {"version": "2.0"}, "buffers": entries}))
    spec = AssetSpec("assembly", "fixture", "Synthetic buffers", "data", source.name)
    local = AssetManager(AssetRegistry([spec], local_root=root))
    pinned = local.pin_local("assembly")
    manager = AssetManager(AssetRegistry([pinned], local_root=root))
    recorder = AssetRecorder(manager, history=True)

    def record():
        recorder.load("assembly", lambda asset: asset.path.stat().st_size)

    runs = _compare(
        {
            "resolve": lambda: manager.resolve("assembly"),
            "inspect": lambda: manager.inspect("assembly"),
            "record": record,
        },
        repeats,
    )
    graph = manager.inspect("assembly")[0]
    if graph.tree_sha256 != pinned.tree_sha256 or len(graph.files) != count + 2:
        raise RuntimeError("resource graph benchmark did not verify the full tree")
    report = recorder.run_record()
    if any(row["read"] != "unknown" for row in report["resources"]):
        raise RuntimeError("metadata-only callback contaminated read evidence")
    return {
        "files": len(graph.files),
        "edges": len(graph.references),
        "payload_bytes": sum(f.size for f in graph.files),
        "events": len(report["events"]),
        "history_bytes": len(canonical(report)),
        "tree_sha256": graph.tree_sha256,
        "timings": runs,
    }


def environments(backend: str, repeats: int, arm: str | None = None) -> Record:
    """Paired create/reset/close, no sensor or trajectory export in the timed region."""
    from mani_skill.envs import make

    manager = AssetManager(cache=AssetCache(offline=True))
    recorder = AssetRecorder(manager, history=True)

    def create():
        return make(
            "PickCube-v1",
            num_envs=2,
            physics_backend=backend + ":cpu",
            control_mode="pd_joint_delta_pos",
        )

    def plain():
        with closing(create()) as env:
            env.reset(seed=137)

    def v1():
        single = AssetRecorder(manager)
        with closing(single.build_environment(create, "panda", "table")) as env:
            env.reset(seed=137)

    def tracked():
        with recorder.environment(create, "panda", "table") as session:
            session.reset(seed=137)

    cases = {"native": plain, "manifest": v1, "history": tracked}
    runs = _compare({arm: cases[arm]} if arm else cases, repeats)
    if "history" not in runs:
        return {"backend": backend, "worlds": 2, "timings": runs}
    record = recorder.run_record()
    return {
        "backend": backend,
        "worlds": 2,
        "events": len(record["events"]),
        "unique_topologies": len(record["topologies"]),
        "unique_runtime_configs": len(record["runtime_configs"]),
        "history_bytes": len(canonical(record)),
        "timings": runs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--files", type=int, default=1000)
    parser.add_argument("--backend", choices=("newton.mj_warp", "newton.steel"))
    parser.add_argument(
        "--arm",
        choices=("native", "manifest", "history"),
        help="only one arm per process for isolated high-water measurements",
    )
    args = parser.parse_args()
    if args.arm and not args.backend:
        parser.error("--arm requires a backend")
    if args.out.exists() or args.repeats < 1 or args.files < 1:
        parser.error("use a new output path and positive repeats and file count")
    result: Record = {
        "python": platform.python_version(),
        "repeats": args.repeats,
        "warmups_per_case": 1,
        "omp_num_threads": os.getenv("OMP_NUM_THREADS"),
    }
    if args.backend:
        result.update(environments(args.backend, args.repeats, args.arm))
    else:
        with tempfile.TemporaryDirectory(prefix="ms4-file-graph-") as folder:
            result.update(files(Path(folder), args.files, args.repeats))
    write_atomic(args.out, result)
    print(
        json.dumps(
            {
                k: [v["median_wall_ms"], v["median_cpu_ms"]]
                for k, v in result["timings"].items()
            }
        )
    )


if __name__ == "__main__":
    main()
