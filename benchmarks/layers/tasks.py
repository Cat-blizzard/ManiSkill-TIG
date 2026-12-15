"""Layer 3, task replays (Goal 5 design 6 and 7): ManiSkill 3's motion planning
solutions of PickCube, PushCube, PullCube and StackCube (Panda, ``pd_joint_pos``), seeds
0 to 49, recorded on PhysX CPU at 100/20 Hz and at 240/60 Hz, then replayed open loop
in the framework's scene on PhysX CPU, PhysX GPU, the MS4 CPU and the MS4 GPU, all
judged by one rewrite of ManiSkill 3's success checks (``ms3/task_success.py``). The
solutions use mplib, so they run in the planning environment (``--ms3-plan-python``);
without it the stored recordings are read, and without ``--ms3-python`` the stored
PhysX replays."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from benchmarks.common.ms3 import load_manifest, ms3_result, sha256
from benchmarks.common.physics_scores import TASK_TITLE, success_score
from benchmarks.common.workers import Job, run_jobs
from benchmarks.ms3.replay_input import read_recording
from benchmarks.scenes import tasks
from benchmarks.scenes.grasp import SET_B
from benchmarks.tolerances import TASK_REPLAY_MATCH, TASK_SUCCESS_RATE
from mani_skill.sim.newton.sim import NewtonSimConfig

if TYPE_CHECKING:
    from benchmarks.report import Check, Context, Section

Array = np.ndarray[Any, Any]
Key = tuple[tasks.Recording, str]

QUICK_SEEDS = 5
"""The quick suite replays the first seeds of each task at 100/20 Hz on the MS4 CPU."""
PHYSX_CPU, PHYSX_GPU, MS4_CPU, MS4_GPU = "PhysX CPU", "PhysX GPU", "MS4 CPU", "MS4 GPU"
MS4_CPU_B = f"MS4 CPU, finger set {SET_B.name}"
"""Layer 2's grasp finger set B, set only in the replay: how much of MS4's difference
comes from its soft fingers (M1 report 5.5). Replayed as recorded only."""
MS4_GPU_TABLE = (
    "MS4 GPU, stiff table + finger set B, per physics step, 60/20 iterations"
)
PLAIN_ONLY = (MS4_CPU_B, MS4_GPU_TABLE)


@dataclass(frozen=True)
class RecordingFile:
    path: Path
    sha256: str


def recorded(context: Context, recording: tasks.Recording) -> RecordingFile:
    """ManiSkill 3's solution runs of one task and frequency; stored or live."""
    path = ms3_result(
        context,
        "solutions",
        recording.spec(),
        f"tasks/{recording.slug}.npz",
        f"ManiSkill 3 motion planning solution of {recording.task} on PhysX CPU at "
        f"{recording.sim_freq}/{recording.control_freq} Hz, seeds "
        f"{tasks.SEEDS[0]}-{tasks.SEEDS[-1]}: start states, actions, success per step, "
        f"object poses every {tasks.EVERY} steps",
        plan=True,
    )
    return RecordingFile(path, sha256(path))


def ms3_replays(
    context: Context, recording: tasks.Recording, backend: str, plan: RecordingFile
) -> tasks.SideResult:
    """PhysX's replays of a recording (``tasks.replay_runs``); stored or live."""
    gpu = backend == "physx_cuda"
    side = "gpu" if gpu else "cpu"
    runs = tasks.replay_runs(recording, len(tasks.SEEDS), gpu)
    spec = tasks.replay_scene(recording).to_json()
    spec["run"] = {"backend": backend, "control_mode": "pd_joint_pos"}
    spec["task"] = {
        "env_id": recording.task,
        "recording": str(plan.path),
        "recording_sha256": plan.sha256,
        "objects": list(tasks.OBJECTS[recording.task]),
        "every": tasks.EVERY,
        "runs": [r.to_json() for r in runs],
    }
    relative = f"tasks/{recording.slug}_physx_{side}.npz"
    path = ms3_result(
        context,
        "replay",
        spec,
        relative,
        f"ManiSkill 3 PhysX {side.upper()} replays of the {recording.task} solutions "
        f"at {recording.sim_freq}/{recording.control_freq} Hz: each run's success, "
        "final states, object positions",
    )
    replay = tasks.SideResult.load(path)
    if replay.recording_sha256 is None and not context.live_ms3:
        # Older workers did not record what they read. The manifest identifies the
        # recording shipped alongside that output, even after a plan is regenerated.
        entries = load_manifest(context.reference_dir)["files"]
        archived = entries.get(relative, {}).get("archived_plan_sha256")
        baseline = context.reference_dir / "tasks" / f"{recording.slug}.npz"
        if plan.path.resolve() != baseline.resolve() or (
            archived is not None and archived != plan.sha256
        ):
            raise ValueError(
                f"{relative} predates the selected recording; rebuild with --ms3-python"
            )
    replay.check_recording(plan.sha256, allow_legacy=not context.live_ms3)
    return replay


# ---------------------------------------------------------------------------------- #
# MS4 runs, in worker processes
# ---------------------------------------------------------------------------------- #
def worker(config_path: str) -> None:
    config = json.loads(Path(config_path).read_text())
    recording = tasks.Recording(*config["recording"])
    arrays, digest = read_recording(config["solutions"], config["recording_sha256"])
    data = tasks.Solutions.from_npz(arrays).head(config["seeds"])
    runs = [tasks.ReplayRun.from_json(r) for r in config["runs"]]
    fingers = SET_B if config.get("fingers") == "B" else None
    result = tasks.run_ms4(
        recording,
        data,
        config["device"],
        runs,
        fingers,
        stiff_table=config.get("stiff_table", False),
        sim_config=NewtonSimConfig(
            sim_freq=recording.sim_freq,
            control_freq=recording.control_freq,
            collide_every_substep=config.get("collide_every_substep", False),
            solver_iterations=config.get(
                "solver_iterations", NewtonSimConfig.solver_iterations
            ),
            line_search_iterations=config.get(
                "line_search_iterations", NewtonSimConfig.line_search_iterations
            ),
        ),
    )
    result.recording_sha256 = digest
    result.save(config["out"])


def _ms4_groups(
    context: Context, recording: tasks.Recording, side: str, seeds: int
) -> list[list[tasks.ReplayRun]]:
    """The MS4 runs of one side, grouped by process: on the CPU one run each, on the
    GPU all in one, and the copies in another (other world count)."""
    runs = tasks.replay_runs(recording, seeds, gpu=side == MS4_GPU)
    if context.suite == "quick" or side in PLAIN_ONLY:
        runs = runs[:1]
    if side != MS4_GPU:
        return [[r] for r in runs]
    return [runs] if context.suite == "quick" else [runs, [tasks.copies_run(seeds)]]


def ms4_replays(
    context: Context,
    plan: dict[Key, int],
    recordings: dict[tasks.Recording, RecordingFile],
) -> tuple[dict[Key, tasks.SideResult], list[str]]:
    """Return the MS4 results and the warning table for their worker processes."""
    jobs: list[Job] = []
    batches: list[tuple[Key, Path, str]] = []
    for (recording, side), seeds in plan.items():
        gpu = side in (MS4_GPU, MS4_GPU_TABLE)
        tag = {
            MS4_CPU: "cpu",
            MS4_GPU: "gpu",
            MS4_CPU_B: "cpu_b",
            MS4_GPU_TABLE: "gpu_table_b",
        }[side]
        for group in _ms4_groups(context, recording, side, seeds):
            name = f"{recording.slug}_{tag}_{group[0].name}"
            out = context.work_dir / f"tasks_{name}.npz"
            config = {
                "recording": [
                    recording.task,
                    recording.sim_freq,
                    recording.control_freq,
                ],
                "solutions": str(recordings[recording].path),
                "recording_sha256": recordings[recording].sha256,
                "seeds": seeds,
                "device": "cuda" if gpu else "cpu",
                "runs": [r.to_json() for r in group],
                "fingers": "B" if side in (MS4_CPU_B, MS4_GPU_TABLE) else None,
                "stiff_table": side == MS4_GPU_TABLE,
                "collide_every_substep": side == MS4_GPU_TABLE,
                "solver_iterations": 60
                if side == MS4_GPU_TABLE
                else NewtonSimConfig.solver_iterations,
                "line_search_iterations": 20
                if side == MS4_GPU_TABLE
                else NewtonSimConfig.line_search_iterations,
                "out": str(out),
            }
            jobs.append(Job("benchmarks.layers.tasks", config, gpu=gpu))
            batches.append(((recording, side), out, ", ".join(r.name for r in group)))
    work = context.work_dir / "tasks_jobs"
    work.mkdir(exist_ok=True)
    warnings = run_jobs(jobs, work)
    lines = [
        "",
        "**MS4 solver warnings by replay batch**",
        "",
        "Counts are occurrences in each worker's combined stdout and stderr. A worker "
        "can cover several runs, worlds and steps. Zero means the log contained no "
        "matching messages. Unavailable means the log was missing. PhysX logs are "
        "outside this measurement.",
        "",
        "| Task | Hz | Variant | Replay runs in worker | Linesearch limit messages "
        "| Solver limit messages |",
        "|---|---|---|---|---:|---:|",
    ]
    results: dict[Key, tasks.SideResult] = {}
    for (key, path, runs), counts in zip(batches, warnings, strict=True):
        recording, side = key
        expected = recordings[recording].sha256
        partial = tasks.SideResult.load(path)
        partial.check_recording(expected)
        if key not in results:
            results[key] = tasks.SideResult({}, expected)
        if results[key].arrays.keys() & partial.arrays.keys():
            raise ValueError("duplicate worker results for the same replay")
        results[key].arrays.update(partial.arrays)
        results[key].runtime_groups.extend(partial.runtime_groups)
        line_count, solver_count = (
            (str(counts.linesearch), str(counts.solver))
            if counts is not None
            else ("Unavailable", "Unavailable")
        )
        lines.append(
            f"| {recording.task} | {_hz(recording)} | {side} | {runs} | "
            f"{line_count} | {solver_count} |"
        )
    return results, lines


# ---------------------------------------------------------------------------------- #
# Comparisons
# ---------------------------------------------------------------------------------- #
def flipped(result: tasks.SideResult, runs: list[str]) -> Array:
    """Per seed: whether its outcome is not the same in all ``runs``."""
    outcomes = np.stack([result.success(r) for r in runs])
    return outcomes.min(axis=0) != outcomes.max(axis=0)


def mixed_copies(result: tasks.SideResult, seeds: int) -> Array:
    """Per seed: whether its copies (``tasks.copies_run``) do not all end alike."""
    order = result.arrays["copies__order"]
    outcome = result.success("copies")
    return np.array(
        [outcome[order == k].min() != outcome[order == k].max() for k in range(seeds)]
    )


def side_flips(result: tasks.SideResult, gpu: bool) -> dict[str, Array]:
    flips = {kind: flipped(result, runs) for kind, runs in tasks.flip_sets(gpu).items()}
    if "copies__success" in result.arrays:
        flips["copies"] = mixed_copies(result, len(result.success(tasks.PLAIN)))
    return flips


def position_differences(
    side: tasks.SideResult, reference: tasks.SideResult
) -> tuple[Array, Array]:
    """Per seed, as recorded: the objects' largest final position difference and the
    largest over the frames both kept (metres)."""
    run = tasks.PLAIN
    final = np.linalg.norm(
        side.finals(run)["final_poses"][:, :, :3].astype(np.float64)
        - reference.finals(run)["final_poses"][:, :, :3],
        axis=-1,
    ).max(axis=1)
    frames = np.zeros(len(final))
    mine, mine_steps = side.frames(run)
    theirs, their_steps = reference.frames(run)
    for k in range(len(final)):
        _, a, b = np.intersect1d(mine_steps[k], their_steps[k], return_indices=True)
        gap = mine[k][a].astype(np.float64) - theirs[k][b]
        frames[k] = np.linalg.norm(gap, axis=-1).max(initial=0.0)
    return final, frames


def recording_difference(
    replay: tasks.SideResult, data: tasks.Solutions
) -> tuple[float, int]:
    """The framework's PhysX CPU replay against ManiSkill 3's recording: the largest
    position difference over every stored frame (metres), and how many planned seeds
    it judges otherwise."""
    positions, steps = replay.frames(tasks.PLAIN)
    outcome = replay.success(tasks.PLAIN)
    if len(positions) != len(data.seeds) or outcome.shape != data.final_success.shape:
        return float("inf"), -1
    largest = 0.0
    for k, (mine, mine_steps) in enumerate(zip(positions, steps, strict=True)):
        reference = data.poses[k][:, :, :3]
        if (
            mine.shape != reference.shape
            or not np.array_equal(mine_steps, data.pose_steps[k])
            or not np.isfinite(mine).all()
            or not np.isfinite(reference).all()
        ):
            return float("inf"), -1
        gap = mine.astype(np.float64) - reference
        largest = max(largest, float(np.abs(gap).max()))
    planned = data.planned.astype(bool)
    differ = int((outcome != data.final_success)[planned].sum())
    return largest, differ


def seed_classes(side: Array, reference: Array, unstable: Array) -> dict[str, Array]:
    """Design 6.5: seeds whose outcome agrees with the reference; disagree but flip
    on one of the two sides (chaos); disagree and are stable on both (physics)."""
    agree = side == reference
    return {
        "agree": agree.nonzero()[0],
        "chaos": (~agree & unstable).nonzero()[0],
        "physics": (~agree & ~unstable).nonzero()[0],
    }


def _hz(recording: tasks.Recording) -> str:
    return f"{recording.sim_freq}/{recording.control_freq}"


def _count(values: Array) -> str:
    return f"{int(values.sum())}/{len(values)}"


def _mm(value: float) -> str:
    return f"{1000 * value:.3g}"


def _recorded_table(
    recordings: dict[tasks.Recording, RecordingFile], checks: list[Check]
) -> tuple[list[str], dict[tasks.Recording, tasks.Solutions]]:
    from benchmarks.report import Check

    lines = [
        "**ManiSkill 3's solutions** (PhysX CPU, in ManiSkill 3's own task)",
        "",
        "| Task | Hz | Seeds | Planned | Solved (last step) | Steps: median, max |",
        "|---|---|---|---|---|---|",
    ]
    solutions: dict[tasks.Recording, tasks.Solutions] = {}
    for recording, plan in recordings.items():
        arrays, digest = read_recording(plan.path, plan.sha256)
        data = tasks.Solutions.from_npz(arrays)
        solutions[recording] = data
        n = len(data.seeds)
        planned = int(data.planned.sum())
        solved = int(data.final_success.sum())
        missing = data.seeds[~data.planned.astype(bool)].tolist()
        lines.append(
            f"| {recording.task} | {_hz(recording)} | {n} | {planned}"
            f"{f' (not seed {missing})' if missing else ''} | {solved} "
            f"({100 * solved / n:.0f} %) | {int(np.median(data.steps))}, "
            f"{int(data.steps.max())} |"
        )
        checks.append(
            Check(
                name=f"ManiSkill 3 solutions: {recording.task} {_hz(recording)} Hz",
                status="recorded",
                detail=(
                    f"{planned} of {n} planned, {solved} solved; "
                    f"recording sha256 {digest}"
                ),
            )
        )
    return lines, solutions


def run(context: Context) -> Section:
    from benchmarks.report import Check, Metric, Section

    full = context.suite == "full"
    if context.ms3_plan_python and not context.live_ms3:
        raise ValueError(
            "new motion plans require fresh PhysX replays with --ms3-python"
        )
    checks: list[Check] = []
    recordings = {r: recorded(context, r) for r in tasks.recordings()}
    recorded_lines, solutions = _recorded_table(recordings, checks)
    lines = [__doc__ or "", "", *recorded_lines]

    chosen = [r for r in tasks.recordings() if full or r.sim_freq == 100]
    seeds = len(tasks.SEEDS) if full else QUICK_SEEDS
    results: dict[Key, tasks.SideResult] = {}
    for recording in chosen:
        results[recording, PHYSX_CPU] = ms3_replays(
            context, recording, "physx_cpu", recordings[recording]
        )
        if full:
            results[recording, PHYSX_GPU] = ms3_replays(
                context, recording, "physx_cuda", recordings[recording]
            )
    ms4_sides = [MS4_CPU, MS4_GPU, MS4_CPU_B, MS4_GPU_TABLE] if full else [MS4_CPU]
    ms4_results, warning_lines = ms4_replays(
        context, {(r, side): seeds for r in chosen for side in ms4_sides}, recordings
    )
    results.update(ms4_results)
    for (recording, side), result in results.items():
        checks.append(
            Check(
                name=f"Replay input: {recording.task} {_hz(recording)} Hz, {side}",
                status="pass" if result.recording_sha256 is not None else "recorded",
                detail=(
                    f"worker verified recording sha256 {result.recording_sha256}"
                    if result.recording_sha256 is not None
                    else "Legacy replay. The worker recorded no input hash. Pairing unverified."
                ),
            )
        )

    lines += [
        "",
        "**The framework's PhysX CPU replay against the recording** (design 6.2: "
        f"every stored position within {TASK_REPLAY_MATCH.value:g} m, every planned "
        "seed judged alike)",
        "",
        "| Task | Hz | Largest position difference (m) | Planned seeds judged otherwise |",
        "|---|---|---|---|",
    ]
    for recording in chosen:
        largest, differ = recording_difference(
            results[recording, PHYSX_CPU], solutions[recording]
        )
        lines.append(
            f"| {recording.task} | {_hz(recording)} | {largest:.3g} | {differ} |"
        )
        good = largest <= TASK_REPLAY_MATCH.value and differ == 0
        checks.append(
            Check(
                name=f"PhysX CPU replay = recording: {recording.task} "
                f"{_hz(recording)} Hz",
                status="pass" if good else "exceeds",
                detail=f"largest difference {largest:.3g} m, {differ} judged otherwise",
                metrics=[
                    Metric(
                        "recording",
                        "max position error",
                        "m",
                        float(largest),
                        TASK_REPLAY_MATCH.value,
                        "max",
                    ),
                    Metric(
                        "recording",
                        "changed judgements",
                        "seeds",
                        int(differ),
                        0,
                        "max",
                    ),
                ],
            )
        )

    sides = [PHYSX_GPU, *ms4_sides] if full else ms4_sides
    replay_lines = [
        "",
        f"**Replays** ({seeds} seeds; settled: each start first held for "
        f"{tasks.SETTLE_SECONDS:g} s; positions: the objects' largest difference from "
        "PhysX CPU's, in mm)",
        "",
        "| Task | Hz | Side | Succeeded | Agrees with PhysX CPU | Settled: succeeded, "
        "agrees | Final position: median, max | Largest frame difference |",
        "|---|---|---|---|---|---|---|---|",
    ]
    flip_lines = [
        "",
        f"**Flip rate** (design 7): seeds whose outcome is not the same in all "
        f"{tasks.REPEATS} runs. Perturbed: the first object's start moved by "
        f"{tasks.PERTURBATION:g} m; repeated: GPU runs as recorded; shuffled: the "
        f"seeds on other GPU worlds; copies: the MS4 GPU runs every seed in "
        f"{tasks.COPIES} worlds at once, the seeds whose copies do not all end alike",
        "",
        "| Task | Hz | Side | Perturbed | Repeated | Shuffled | Copies |",
        "|---|---|---|---|---|---|---|",
    ]
    class_lines = [
        "",
        "**Seed classes** against PhysX CPU (design 6.5): agree; disagree but the "
        "seed flips on one of the two sides (chaos); disagree and both are stable "
        "(physics)",
        "",
        "| Task | Hz | Side | Agree | Chaos | Physics | Physics seeds |",
        "|---|---|---|---|---|---|---|",
    ]
    for recording in chosen:
        task = f"| {recording.task} | {_hz(recording)} |"
        reference = results[recording, PHYSX_CPU].head(seeds)
        seed_ids = solutions[recording].seeds[:seeds]
        base = reference.success(tasks.PLAIN)
        base_settled = reference.success(tasks.SETTLED)
        reference_flips = side_flips(reference, gpu=False)
        replay_lines.append(
            f"{task} {PHYSX_CPU} | {_count(base)} | - | "
            f"{_count(base_settled) if full else '-'}, - | - | - |"
        )
        flip_lines.append(
            f"{task} {PHYSX_CPU} | {_count(reference_flips['perturbed'])} | - | - | - |"
        )
        for side in sides:
            result = results[recording, side]
            outcome = result.success(tasks.PLAIN)
            agree = outcome == base
            final, frames = position_differences(result, reference)
            settled = "-"
            if full and side not in PLAIN_ONLY:
                mine = result.success(tasks.SETTLED)
                settled = f"{_count(mine)}, {_count(mine == base_settled)}"
            replay_lines.append(
                f"{task} {side} | {_count(outcome)} | {_count(agree)} | {settled} | "
                f"{_mm(float(np.median(final)))}, {_mm(float(final.max()))} | "
                f"{_mm(float(frames.max()))} |"
            )
            name = f"Success rate: {recording.task} {_hz(recording)} Hz, {side}"
            detail = f"{_count(outcome)} against PhysX CPU's {_count(base)}"
            if not full or side in PLAIN_ONLY:
                detail += f", {_count(agree)} agree"
                checks.append(Check(name=name, status="recorded", detail=detail))
                continue
            gpu = side != MS4_CPU
            flips = side_flips(result, gpu)
            flip_lines.append(
                f"{task} {side} | {_count(flips['perturbed'])} | "
                f"{_count(flips['repeated']) if gpu else '-'} | "
                f"{_count(flips['shuffled']) if gpu else '-'} | "
                f"{_count(flips['copies']) if 'copies' in flips else '-'} |"
            )
            unstable = np.logical_or.reduce(
                [*flips.values(), *reference_flips.values()]
            )
            classes = seed_classes(outcome, base, unstable)
            physics = ", ".join(str(int(seed_ids[i])) for i in classes["physics"])
            class_lines.append(
                f"{task} {side} | {len(classes['agree'])} | {len(classes['chaos'])} | "
                f"{len(classes['physics'])} | {physics or '-'} |"
            )
            detail += ", " + ", ".join(f"{k} {len(v)}" for k, v in classes.items())
            score = success_score(int(outcome.sum()), int(base.sum()), seeds)
            over = score.failed
            checks.append(
                Check(
                    name=name,
                    status="exceeds" if over else "pass",
                    detail=detail,
                    metrics=[score],
                    explained_by="Layer 3: task replays (seed classes: chaos only)"
                    if over and not len(classes["physics"])
                    else "",
                )
            )
    lines += replay_lines + warning_lines
    if full:
        lines += [*flip_lines, *class_lines]
    else:
        lines += [
            "",
            f"The quick suite replays the first {QUICK_SEEDS} seeds of each task at "
            "100/20 Hz, as recorded, on the MS4 CPU only, against the stored PhysX CPU "
            "replays; the full suite adds 240/60 Hz, all seeds, PhysX GPU, the MS4 "
            "GPU, the settled replays, the flip rates and the seed classes.",
        ]
    lines += [
        "",
        f"A success rate within {100 * TASK_SUCCESS_RATE.value:.0f} percentage points "
        "of PhysX CPU's passes (G6). One further off counts as explained when every "
        "seed judged otherwise flips on its own (chaos); seeds of the physics class "
        "are left for a reason.",
    ]
    return Section(
        title=TASK_TITLE,
        checks=checks,
        markdown="\n".join(lines),
        measurements={
            f"{rec.slug}/{side}": {
                "reference_sha256": result.recording_sha256,
                "seed_order": solutions[rec].seeds[:seeds].tolist(),
                "runtime_groups": result.runtime_groups,
                "outcomes": {
                    key: value[:seeds].tolist()
                    if "__" in key and key.split("__")[0] != "copies"
                    else value.tolist()
                    for key, value in result.arrays.items()
                    if key.endswith(("__success", "__order"))
                },
            }
            for (rec, side), result in results.items()
        },
    )


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "worker":
        worker(sys.argv[2])
