"""Generate and score frozen replacement actions against the original MS3 scene."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, cast

import mujoco  # pyright: ignore[reportMissingTypeStubs]
import numpy as np

from benchmarks.common.ms3 import load_manifest, sha256
from benchmarks.ms3.replay_input import read_recording
from benchmarks.scenes import tasks
from mani_skill.sim.newton.sim import MUJOCO_INTEGRATORS, NewtonSimConfig
from mani_skill.sim.newton.steel import SteelSimConfig

Array = np.ndarray[Any, Any]
REFERENCE = Path(__file__).resolve().parents[1] / "reference/ms3-3.0.1/tasks"
TASKS = ("StackCube-v1", "PushCube-v1")
_mj: Any = mujoco
INTEGRATORS: dict[str, int] = {
    "implicitfast": int(_mj.mjtIntegrator.mjINT_IMPLICITFAST),
    "discrete": int(_mj.mjtIntegrator.mjINT_DISCRETE),
}


def _verify_recording(
    recording: tasks.Recording, path: Path, digest: str, seeds: Array
) -> None:
    """Bind the exact bytes to a known task and clock, including derived layouts."""
    files: dict[str, Any] = load_manifest(REFERENCE.parent)["files"]
    reference = files[f"tasks/{recording.slug}.npz"]["sha256"]
    if digest == reference:
        return
    # A renamed archive for another task or frequency cannot become a new layout.
    if path.resolve().is_relative_to(REFERENCE.resolve()) or any(
        entry["sha256"] == digest for entry in files.values()
    ):
        raise ValueError(f"Recording does not match {recording.task} at 240/60 Hz")

    # The holdout generator stores the template and fixture hashes per task.
    # Its template hash identifies both the task and the control clock.
    manifest = path.with_name("manifest.json")
    if not manifest.is_file():
        raise ValueError(f"Unknown fixture {path}: missing {manifest}")
    layouts: dict[str, Any] = json.loads(manifest.read_text(encoding="utf-8"))
    task = recording.task.partition("-")[0].lower()
    layout: dict[str, Any] = layouts.get(task, {})
    if (
        layout.get("template_sha256") != reference
        or layout.get("fixture_sha256") != digest
        or layout.get("seeds") != seeds.tolist()
    ):
        raise ValueError(
            f"Fixture does not match {recording.task} at 240/60 Hz or its seed order"
        )


def recording_inputs(
    task_id: str,
    source: Path | None = None,
    seeds: Sequence[int] | None = None,
) -> tuple[tasks.Recording, tasks.Solutions, str]:
    """Load the archived scene, initial state, targets and input fingerprint."""
    if task_id not in TASKS:
        raise ValueError(f"Unsupported task {task_id}")
    recording = tasks.Recording(task_id, 240, 60)
    path = source if source is not None else REFERENCE / f"{recording.slug}.npz"
    archive, digest = read_recording(path)
    _verify_recording(recording, path, digest, archive["seeds"])
    ids = archive["seeds"]
    if (
        ids.ndim != 1
        or ids.dtype.kind not in "iu"
        or len(ids) == 0
        or len(np.unique(ids)) != len(ids)
    ):
        raise ValueError("Expected unique integer seeds in the recording")
    data = tasks.Solutions.from_npz(archive)
    if data.objects0.shape != (len(data.seeds), len(tasks.OBJECTS[task_id]), 7):
        raise ValueError(f"Unexpected number of initial object poses for {task_id}")
    if seeds is None:
        return recording, data, digest
    seed_to_index = {int(seed): j for j, seed in enumerate(data.seeds)}
    if (
        len(seeds) == 0
        or len(set(seeds)) != len(seeds)
        or any(seed not in seed_to_index for seed in seeds)
    ):
        raise ValueError("Select unique seeds present in the reference archive")
    rows = [seed_to_index[seed] for seed in seeds]
    selected = replace(
        data,
        seeds=data.seeds[rows],
        steps=data.steps[rows],
        planned=data.planned[rows],
        final_success=data.final_success[rows],
        qpos0=data.qpos0[rows],
        objects0=data.objects0[rows],
        goal=data.goal[rows],
        actions=[data.actions[i] for i in rows],
        success=[data.success[i] for i in rows],
        poses=[data.poses[i] for i in rows],
        pose_steps=[data.pose_steps[i] for i in rows],
    )
    return recording, selected, digest


def replay_config(
    recording: tasks.Recording,
    *,
    graph: bool = True,
    integrator: str = "implicitfast",
    refresh: bool = False,
) -> NewtonSimConfig:
    if integrator not in INTEGRATORS:
        raise ValueError(f"Unsupported replay integrator {integrator}")
    return NewtonSimConfig(
        integrator=cast(MUJOCO_INTEGRATORS, integrator),
        viewer_backend="viser",
        sim_freq=recording.sim_freq,
        control_freq=recording.control_freq,
        use_cuda_graph=graph,
        collide_every_substep=refresh,
        check_capacity=True,
        line_search_iterations=10,
    )


def write_commands(
    path: Path,
    recording: tasks.Recording,
    source_sha256: str,
    seeds: Sequence[int] | Array,
    actions: Sequence[Array],
) -> None:
    """Store ordered absolute Panda commands, bound to the original input archive."""
    seed_ids = np.asarray(seeds)
    if (
        seed_ids.ndim != 1
        or seed_ids.dtype.kind not in "iu"
        or len(seed_ids) == 0
        or len(seed_ids) != len(actions)
        or len(np.unique(seed_ids)) != len(seed_ids)
    ):
        raise ValueError("Expected a unique integer seed for each command sequence")
    commands = [np.asarray(action, dtype=np.float32) for action in actions]
    if any(
        action.ndim != 2
        or action.shape[1] != 8
        or not len(action)
        or not np.isfinite(action).all()
        for action in commands
    ):
        raise ValueError(
            "Expected nonempty, finite sequences of eight absolute Panda targets"
        )
    if path.resolve().is_relative_to(REFERENCE.resolve()) or (
        path.is_file() and sha256(path) == source_sha256
    ):
        raise ValueError("Use a separate file for the generated commands")
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as output:
        temporary = Path(output.name)
        try:
            np.savez_compressed(
                output,
                task=np.asarray(recording.task),
                sim_freq=recording.sim_freq,
                control_freq=recording.control_freq,
                source_sha256=np.asarray(source_sha256),
                seeds=seed_ids,
                offsets=np.r_[0, np.cumsum([len(action) for action in commands])],
                commands=np.concatenate(commands),
            )
            output.close()
            temporary.replace(path)
        finally:
            output.close()
            temporary.unlink(missing_ok=True)


def read_commands(
    path: Path,
    source: Path | None = None,
) -> tuple[tasks.Recording, tasks.Solutions, tasks.Solutions, str]:
    """Decode frozen commands and their untouched initial-state reference."""
    with np.load(path, allow_pickle=False) as bundle:
        seeds = bundle["seeds"]
        if seeds.ndim != 1 or seeds.dtype.kind not in "iu":
            raise ValueError("Expected a vector of integer command seeds")
        recording, base, digest = recording_inputs(
            str(bundle["task"].item()),
            source,
            seeds.tolist(),
        )
        if digest != bundle["source_sha256"].item() or (
            bundle["sim_freq"].item(),
            bundle["control_freq"].item(),
        ) != (recording.sim_freq, recording.control_freq):
            raise ValueError(
                "Replay archive or clock differs from the generated commands"
            )
        offsets = bundle["offsets"]
        commands = bundle["commands"]
        if (
            offsets.ndim != 1
            or offsets.dtype.kind not in "iu"
            or len(offsets) != len(seeds) + 1
            or offsets[0] != 0
            or commands.ndim != 2
            or np.any(offsets > len(commands))
            or offsets[-1] != len(commands)
            or np.any(np.diff(offsets.astype(np.int64)) <= 0)
            or commands.dtype != np.float32
            or commands.shape != (len(commands), 8)
            or not np.isfinite(commands).all()
        ):
            raise ValueError("Malformed command bundle")
        data = replace(
            base,
            steps=np.diff(offsets),
            actions=np.split(commands, offsets[1:-1]),
        )
    return recording, base, data, digest


def replay_commands(
    path: Path,
    device: str,
    source: Path | None = None,
    *,
    integrators: Sequence[str] = ("implicitfast", "discrete"),
    include_original: bool = False,
    include_steel: bool = False,
    steel_rows: int | None = None,
) -> dict[str, Any]:
    """Score the same frozen commands under the selected solvers."""
    if steel_rows is not None:
        if not include_steel:
            raise ValueError("steel_rows requires include_steel")
        if type(steel_rows) is not int or steel_rows <= 0:
            raise ValueError("steel_rows must be a positive integer")
    if (
        not integrators
        or len(set(integrators)) != len(integrators)
        or any(name not in INTEGRATORS for name in integrators)
    ):
        raise ValueError("expected distinct supported integrators")
    command_sha256 = sha256(path)
    recording, base, data, digest = read_commands(path, source)
    seeds = data.seeds

    configs = {"revised": data}
    if include_original:
        configs["archived"] = base
    report: dict[str, Any] = {
        "task": recording.task,
        "device": device,
        "reference_sha256": digest,
        "commands_sha256": command_sha256,
        "seeds": seeds.tolist(),
        "sim_hz": recording.sim_freq,
        "control_and_collision_hz": recording.control_freq,
        "steps": data.steps.tolist(),
        "runs": {},
    }
    for name in [*integrators, *(["steel"] if include_steel else [])]:
        if name == "steel":
            config = SteelSimConfig(
                articulation_constraint_max=SteelSimConfig.articulation_constraint_max
                if steel_rows is None
                else steel_rows,
                sim_freq=recording.sim_freq,
                control_freq=recording.control_freq,
                use_cuda_graph=device != "cpu",
            )
            expected = "symplectic_euler"
        else:
            config = replay_config(recording, graph=device != "cpu", integrator=name)
            expected = name
        results: dict[str, Any] = {}
        for label, trajectories in configs.items():
            result = tasks.run_ms4(
                recording,
                trajectories,
                device,
                [tasks.ReplayRun(label, finals=True)],
                sim_config=config,
            )
            runtime = result.runtime_groups[0]["runtime"]
            settings = runtime["simulation"]["compiled"]
            compiled = settings["integrator"]
            if (
                name == "steel"
                and steel_rows is not None
                and settings["articulation_constraint_max"] != steel_rows
            ):
                raise RuntimeError("unexpected Steel articulation constraint capacity")
            if compiled != expected:
                raise RuntimeError(
                    f"Requested integrator {expected} compiled as {compiled}"
                )
            success = result.success(label)
            results[label] = {
                # Preserve the MuJoCo enum for existing consumers. Steel
                # has no MuJoCo enum. Its fixed scheme is in runtime.
                "compiled_integrator": INTEGRATORS.get(compiled),
                "integrator_name": compiled,
                "runtime": runtime,
                "success": int(success.sum()),
                "success_by_seed": success.tolist(),
                "finals": {
                    key: values.tolist() for key, values in result.finals(label).items()
                },
            }
        report["runs"][name] = results
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commands", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--include-original", action="store_true")
    parser.add_argument(
        "--steel-rows", type=int, help="Articulated rows per world with --include-steel"
    )
    parser.add_argument(
        "--include-steel",
        action="store_true",
        help="also replay with experimental Newton Steel",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inputs: list[Path] = [args.commands]
    if args.source is not None:
        inputs.extend([args.source, args.source.with_name("manifest.json")])
    else:
        inputs.extend(
            REFERENCE / f"{tasks.Recording(task, 240, 60).slug}.npz" for task in TASKS
        )
    output: Path = args.output
    if output.resolve().is_relative_to(REFERENCE.resolve()) or any(
        output.resolve() == path.resolve()
        or (output.exists() and path.exists() and output.samefile(path))
        for path in inputs
    ):
        parser.error("Use a separate report path")
    report = replay_commands(
        args.commands,
        args.device,
        args.source,
        include_original=args.include_original,
        include_steel=args.include_steel,
        steel_rows=args.steel_rows,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    for name, runs in report["runs"].items():
        print(name, {label: result["success"] for label, result in runs.items()})


if __name__ == "__main__":
    main()
