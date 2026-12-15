"""One private CPU capture used by examples.assets.reproduce_pickcube."""

from __future__ import annotations

import argparse
import importlib
import inspect
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from examples.assets.linux_reads import LinuxReads
from examples.assets.qa_snapshot import INDEX, source_context
from mani_skill import PACKAGE_DIR
from mani_skill.asset_manager import (
    AssetCache,
    AssetManager,
    AssetReader,
    AssetRecorder,
    EnvironmentSession,
    GltfMaterialCache,
    VisualExporter,
    sha256_file,
    verify_manifest,
    verify_run,
)
from mani_skill.asset_manager._snapshot import atomic_output
from mani_skill.envs import make

Record = dict[str, Any]
ASSETS = ("panda", "table")


def _preflight(manager: AssetManager, out: Path) -> Record:
    # Keep deliberate source inspection completely outside the task timeline.
    graphs = manager.inspect(*ASSETS)
    trees = {str(g.asset): g.tree_sha256 for g in graphs}
    r = AssetRecorder(manager, history=True)
    cache = GltfMaterialCache()

    def sources(reader: AssetReader) -> list[Record]:
        return [
            cache.load(reader, f.path).describe()
            for f in reader.graph.files
            if f.path.endswith((".glb", ".gltf"))
        ]

    materials = [info for name in ASSETS for info in r.read(name, sources)]
    metadata = {"purpose": "source_inspection", "authored": materials, "trees": trees}
    r.save_run(out / "preflight.json", metadata=metadata)
    verify_run(out / "preflight.json", manager).require_match()
    return {
        "preflight_run_sha256": r.run_record(metadata=metadata)["run_sha256"],
        "trees": trees,
    }


def _bind(session: EnvironmentSession[Any]) -> VisualExporter | None:
    """Use public interfaces present in this checkout, with no private renderer access."""
    cls = importlib.import_module("mani_skill.vision.env").VisionEnv
    cameras = importlib.import_module("mani_skill.vision.pick_cube").pick_cube_cameras(
        40, 30
    )
    appearance = importlib.import_module("mani_skill.vision.scene").Appearance()
    options: Record = {}
    if "close_on_init_error" in inspect.signature(cls).parameters:
        options["close_on_init_error"] = False
    view = session.bind(
        lambda raw: cls(
            raw,
            cameras[:1],
            appearance=appearance,
            obs_mode="rgb+depth+segmentation+pointcloud",
            **options,
        )
    )
    if not hasattr(view, "visual_scene"):
        return None
    from mani_skill.vision.provenance import visual_manifest

    def export(manifest: Record, roots: Mapping[str, Path]) -> Record:
        return visual_manifest(
            view.visual_scene,
            appearance,
            assets=manifest,
            roots=roots,
            classes={
                "cube": "manipulated_object",
                "plane": "floor",
                "table-workspace": "table",
            },
        )

    return export


def capture(
    out: Path,
    backend: str,
    seed: int,
    vision: bool,
    traced: bool,
    reference: Path | None,
    mesh_reads: bool = False,
) -> None:
    manager = AssetManager(cache=AssetCache(offline=True))
    if reference is not None:
        verify_run(reference, manager).require_match()
    index = Path(__file__).resolve().parents[2] / INDEX
    source = source_context(PACKAGE_DIR, index)
    metadata = _preflight(manager, out)
    metadata.update(
        {
            "seed": seed,
            "source_context": source,
            "requested_backend": backend,
            "vision": vision,
            "io_observer": "strace" if traced else None,
            "verified_original_before_build": reference is not None,
        }
    )
    if mesh_reads:
        from examples.assets.trimesh_reads import TrimeshReads

        metadata["io_observer"] = "trimesh.read"
        metadata["trimesh_version"] = importlib.import_module("trimesh").__version__
        observer = TrimeshReads()
    else:
        observer = LinuxReads() if traced else None
    recorder = AssetRecorder(manager, history=True, read_observer=observer)
    samples: list[Record] = []
    arrays: dict[str, NDArray[Any]] = {}

    def create():
        return make(
            "PickCube-v1",
            num_envs=2,
            control_mode="pd_joint_delta_pos",
            obs_mode="state",
            physics_backend=backend + ":cpu",
        )

    with recorder.environment(create, *ASSETS) as session:
        raw = session.native
        export = _bind(session) if vision else None
        metadata["visual_parts"] = "ms4.vision.parts/v1" if export is not None else None

        def sample(name: str, obs: Any, step: tuple[Any, ...] | None = None) -> None:
            data: Record = {"state": raw.get_obs(), "elapsed": raw.elapsed_steps}
            if vision:
                channels = obs["sensor_data"]["front"]
                if set(channels) != {"rgb", "depth", "segmentation", "pointcloud"}:
                    raise RuntimeError("incomplete camera frame")
                data.update(channels)
            if step is not None:
                data.update(
                    reward=step[1],
                    terminated=step[2],
                    truncated=step[3],
                    success=step[4]["success"],
                )
            for k, value in data.items():
                arr = np.asarray(value)
                if arr.dtype.kind not in "iufb" or len(arr) != 2:
                    raise RuntimeError(f"invalid sample {name}/{k}")
                arrays[f"{name}_{k}"] = arr.copy()
            samples.append(
                {
                    "name": name,
                    "event": len(recorder.run_record()["events"]) - 1,
                    "generation": session.generation,
                    "channels": sorted(data),
                }
            )

        initial, _ = session.reset(seed=seed)
        session.checkpoint(visual=export)
        sample("initial", initial)
        action = np.full(raw.action_space.shape, 0.025, dtype=np.float32)
        arrays["action"] = action.copy()
        first = session.owner.step(action)
        session.checkpoint()
        sample("stepped", first[0], first)
        partial, _ = session.reset(seed=seed + 1, env_idx=[1])
        sample("partial", partial)
        full, _ = session.reset(seed=seed)
        sample("full", full)
        rebuilt, _ = session.reset(seed=seed, reconfigure=True)
        if session.generation != 1:
            raise RuntimeError("expected one scene replacement")
        session.checkpoint(visual=export)
        sample("rebuilt", rebuilt)
        replay = session.owner.step(action)
        session.checkpoint()
        sample("replayed", replay[0], replay)
        runtime = session.owner.get_runtime_config()
        if runtime["backend"]["physics_backend"] != backend:
            raise RuntimeError("unexpected physics backend")
    try:
        raw.get_runtime_config()
    except RuntimeError as exc:
        if "closed" not in str(exc):
            raise
    else:
        raise RuntimeError("environment remained open after session exit")
    if source_context(PACKAGE_DIR, index) != source:
        raise RuntimeError("package Python files changed during capture")
    with (
        atomic_output(out / "samples.npz") as fd,
        open(fd, "wb", closefd=False) as stream,
    ):
        np.savez_compressed(stream, allow_pickle=False, **arrays)
    metadata.update(
        {
            "samples": samples,
            "samples_sha256": sha256_file(out / "samples.npz"),
            "closed": True,
        }
    )
    recorder.save(out / "assets.json")
    verify_manifest(out / "assets.json", manager).require_match()
    recorder.save_run(out / "run.json", metadata=metadata)
    verify_run(out / "run.json", manager, runtime_config=runtime).require_match()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument(
        "--backend", choices=("newton.mj_warp", "newton.steel"), required=True
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--vision", action="store_true")
    trace = parser.add_mutually_exclusive_group()
    trace.add_argument("--traced", action="store_true")
    trace.add_argument("--trace-mesh-reads", action="store_true")
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    if PACKAGE_DIR != args.package.resolve():
        raise RuntimeError(f"package shadowing detected at {PACKAGE_DIR}")
    capture(
        Path.cwd(),
        args.backend,
        args.seed,
        args.vision,
        args.traced,
        args.reference,
        args.trace_mesh_reads,
    )


if __name__ == "__main__":
    main()
