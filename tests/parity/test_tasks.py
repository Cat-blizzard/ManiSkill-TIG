# Checks layer 3 (benchmarks/scenes/tasks.py, benchmarks/layers/tasks.py): the stored
# ManiSkill 3 recordings are complete and consistent; the framework's PhysX CPU replay
# reproduces them and the success rewrite judges as ManiSkill 3 did; the runs, flip
# rates and seed classes are computed as the design says; MS4 replays a seed.

import json
from pathlib import Path

import numpy as np
import pytest
import warp as wp

from benchmarks.common.ms3 import MANIFEST
from benchmarks.common.workers import Job, SolverWarnings
from benchmarks.layers import tasks as layer
from benchmarks.ms3 import task_success
from benchmarks.ms3.replay_input import read_recording
from benchmarks.report import REFERENCE_DIR, Context, Suite
from benchmarks.scenes import tasks
from benchmarks.tolerances import TASK_REPLAY_MATCH
from mani_skill.sim.core.builders.actor import ActorBuilder


def test_every_recording_has_every_seed_and_fits_together() -> None:
    for recording in tasks.recordings():
        data = tasks.Solutions.from_npz(
            np.load(REFERENCE_DIR / "tasks" / f"{recording.slug}.npz")
        )
        n = len(tasks.SEEDS)
        assert data.seeds.tolist() == list(tasks.SEEDS), recording
        assert data.qpos0.shape == (n, 9)
        assert data.objects0.shape[0] == n and data.objects0.shape[2] == 7
        assert data.planned.sum() >= n - 2, recording
        for k in range(n):
            steps = int(data.steps[k])
            assert data.actions[k].shape == (steps, 8)
            assert len(data.success[k]) == steps
            assert data.pose_steps[k][0] == 0 and data.pose_steps[k][-1] == steps
            assert np.all(np.diff(data.pose_steps[k]) > 0)
            if data.planned[k]:
                # The outcome is ManiSkill 3's evaluate() after the last step.
                assert data.final_success[k] == data.success[k][-1]


def test_both_frequencies_start_from_the_same_states() -> None:
    # The same seed gives the same start at 100/20 and 240/60 Hz: the episode RNG
    # does not depend on the frequencies.
    for task in tasks.TASKS:
        slow, fast = (
            tasks.Solutions.from_npz(
                np.load(
                    REFERENCE_DIR / "tasks" / f"{tasks.Recording(task, s, c).slug}.npz"
                )
            )
            for s, c in tasks.FREQUENCIES
        )
        assert np.array_equal(slow.qpos0, fast.qpos0)
        assert np.allclose(slow.objects0, fast.objects0, atol=1e-6)


# ---------------------------------------------------------------------------------- #
# The replays (benchmarks/layers/tasks.py)
# ---------------------------------------------------------------------------------- #
def _stored(recording: tasks.Recording, side: str) -> tasks.SideResult:
    path = REFERENCE_DIR / "tasks" / f"{recording.slug}_physx_{side}.npz"
    return tasks.SideResult.load(path)


def _solutions(recording: tasks.Recording) -> tasks.Solutions:
    path = REFERENCE_DIR / "tasks" / f"{recording.slug}.npz"
    return tasks.Solutions.from_npz(np.load(path))


def test_the_success_rewrite_judges_as_maniskill_3() -> None:
    # The PhysX CPU replay reproduces the recording, so the rewrite must give
    # ManiSkill 3's own outcome of every planned seed, from the stored final states.
    for recording in tasks.recordings():
        data = _solutions(recording)
        replay = _stored(recording, "cpu")
        for run in (tasks.PLAIN, tasks.SETTLED):
            judged = task_success.success(recording.task, replay.finals(run), data.goal)
            assert np.array_equal(judged, replay.success(run)), (recording, run)
        planned = data.planned.astype(bool)
        assert np.array_equal(
            replay.success(tasks.PLAIN)[planned], data.final_success[planned]
        ), recording


def test_the_framework_replays_the_recording() -> None:
    for recording in tasks.recordings():
        largest, differ = layer.recording_difference(
            _stored(recording, "cpu"), _solutions(recording)
        )
        assert largest <= TASK_REPLAY_MATCH.value and differ == 0, recording


def test_stored_replays_hold_every_run() -> None:
    n = len(tasks.SEEDS)
    for recording in tasks.recordings():
        for side, gpu in (("cpu", False), ("gpu", True)):
            stored = _stored(recording, side)
            runs = {key.split("__")[0] for key in stored.arrays}
            assert runs == {r.name for r in tasks.replay_runs(recording, n, gpu)}
            assert all(len(stored.success(r)) == n for r in runs)
            positions, steps = stored.frames(tasks.PLAIN)
            assert len(positions) == len(steps) == n


def test_replay_runs() -> None:
    recording = tasks.recordings()[0]
    cpu = tasks.replay_runs(recording, 50, gpu=False)
    gpu = tasks.replay_runs(recording, 50, gpu=True)
    assert [r.name for r in cpu] == [r.name for r in gpu][: len(cpu)]
    assert len({r.name for r in gpu}) == len(gpu)
    for sets in (tasks.flip_sets(False), tasks.flip_sets(True)):
        assert all(len(runs) == tasks.REPEATS for runs in sets.values())
        assert {name for runs in sets.values() for name in runs} <= {
            r.name for r in gpu
        }
    settled = next(r for r in cpu if r.name == tasks.SETTLED)
    assert settled.settle == round(tasks.SETTLE_SECONDS * recording.control_freq)
    offsets = [np.asarray(r.offsets) for r in cpu if r.offsets is not None]
    assert len(offsets) == tasks.REPEATS
    for moved in offsets:
        assert np.allclose(np.linalg.norm(moved, axis=1), tasks.PERTURBATION)
        assert np.all(moved[:, 2] == 0)
    assert not np.allclose(offsets[0], offsets[1])
    orders = [r.order for r in gpu if r.order is not None]
    assert len(orders) == tasks.REPEATS and len(set(orders)) == tasks.REPEATS
    assert all(sorted(order) == list(range(50)) for order in orders)
    # The same everywhere: the four sides perturb and shuffle alike.
    assert tasks.replay_runs(recording, 50, gpu=True) == gpu
    assert tasks.ReplayRun.from_json(gpu[-1].to_json()) == gpu[-1]


def test_flips_and_seed_classes() -> None:
    def side(**runs: list[int]) -> tasks.SideResult:
        return tasks.SideResult(
            {f"{name}__success": np.array(v, bool) for name, v in runs.items()}
        )

    perturbed = {f"perturbed_{r}": [1, r % 2, 0] for r in range(tasks.REPEATS)}
    result = side(**perturbed)
    assert layer.flipped(result, list(perturbed)).tolist() == [False, True, False]
    outcome = np.array([1, 0, 0, 1], bool)
    reference = np.array([1, 1, 1, 0], bool)
    unstable = np.array([False, True, False, False])
    classes = layer.seed_classes(outcome, reference, unstable)
    assert classes["agree"].tolist() == [0]
    assert classes["chaos"].tolist() == [1]
    assert classes["physics"].tolist() == [2, 3]


def test_copies() -> None:
    run = tasks.copies_run(3)
    assert run.order is not None and len(run.order) == 3 * tasks.COPIES
    assert all(run.order.count(k) == tasks.COPIES for k in range(3))
    order = np.array([0, 0, 1, 1, 2, 2])
    result = tasks.SideResult(
        {
            "plain__success": np.array([True, True, False]),
            "copies__success": np.array([1, 1, 1, 0, 0, 0], bool),
            "copies__order": order,
            **{
                f"perturbed_{r}__success": np.array([True, False, False])
                for r in range(tasks.REPEATS)
            },
        }
    )
    assert layer.mixed_copies(result, 3).tolist() == [False, True, False]
    assert layer.side_flips(result, gpu=False)["copies"].tolist() == [
        False,
        True,
        False,
    ]


def test_side_result_frames_and_head() -> None:
    steps = np.array([0, 5, 7, 0, 5, 10, 12, 0, 3], np.int32)
    positions = np.arange(len(steps) * 3, dtype=np.float32).reshape(-1, 1, 3)
    result = tasks.SideResult(
        {
            "plain__success": np.array([True, False, True]),
            "plain__pose_steps": steps,
            "plain__positions": positions,
            "plain__arm_speed": np.array([0.1, 0.2, 0.3], np.float32),
        }
    )
    frames, frame_steps = result.frames("plain")
    assert [s.tolist() for s in frame_steps] == [[0, 5, 7], [0, 5, 10, 12], [0, 3]]
    assert np.array_equal(frames[1], positions[3:7])
    head = result.head(2)
    assert head.success("plain").tolist() == [True, False]
    assert head.arrays["plain__pose_steps"].tolist() == steps[:7].tolist()
    assert head.arrays["plain__arm_speed"].tolist() == pytest.approx([0.1, 0.2])


def test_is_grasping() -> None:
    direction = np.array([[[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]]] * 4)
    force = np.array(
        [
            [[0.0, 2.0, 0.0], [0.0, -2.0, 0.0]],  # squeezed: grasped
            [[0.0, 0.4, 0.0], [0.0, -2.0, 0.0]],  # one finger under 0.5 N
            [[2.0, 0.1, 0.0], [0.0, -2.0, 0.0]],  # 87 deg off the opening direction
            [[2.0, 0.2, 0.0], [0.0, -2.0, 0.0]],  # 84 deg
        ]
    )
    held = task_success.is_grasping(force, direction)
    assert held.tolist() == [True, False, False, True]


def test_stiff_table_replay_changes_only_the_table_collision() -> None:
    recording = tasks.Recording("StackCube-v1", 240, 60)
    for stiff_table in (False, True):
        scene = tasks.replay_scene(recording, stiff_table=stiff_table)
        table, cube_a, cube_b = scene.actors(ActorBuilder)
        expected = tasks.TABLE_CONTACT_PARAMS if stiff_table else {}
        assert table.collision_records[0].engine_params == expected
        assert not cube_a.collision_records[0].engine_params
        assert not cube_b.collision_records[0].engine_params


def test_ms4_replays_a_seed() -> None:
    recording = tasks.Recording("PickCube-v1", 100, 20)
    data = _solutions(recording).head(1)
    runs = tasks.replay_runs(recording, 1, gpu=False)[:1]
    result = tasks.run_ms4(recording, data, "cpu", runs)
    final = result.finals(tasks.PLAIN)
    assert final["final_poses"].shape == (1, 1, 7)
    assert final["finger_force"].shape == final["finger_direction"].shape == (1, 2, 3)
    _, steps = result.frames(tasks.PLAIN)
    assert np.array_equal(steps[0], data.pose_steps[0])
    assert result.success(tasks.PLAIN).shape == (1,)


@pytest.mark.gpu_sim
@pytest.mark.parametrize("settle", [0, 2])
def test_empty_plan_can_share_a_replay_batch(settle: int) -> None:
    if not wp.is_cuda_available():
        pytest.skip("CUDA is not available")
    recording = tasks.Recording("PickCube-v1", 240, 60)
    data = _solutions(recording).head(2)
    data.actions = [data.actions[0][:0], data.actions[1][:3]]
    data.steps = np.array([0, 3])
    run = tasks.ReplayRun(tasks.PLAIN, settle=settle, finals=True, frames=True)
    result = tasks.run_ms4(recording, data, "cuda", [run])
    _, steps = result.frames(tasks.PLAIN)
    assert steps[0].tolist() == ([0, settle] if settle else [0])
    assert steps[1][-1] == settle + 3
    if settle == 0:
        np.testing.assert_allclose(
            result.finals(tasks.PLAIN)["final_poses"][0], data.objects0[0], atol=1e-6
        )


def test_nonfinite_recording_frame_is_never_an_exact_replay() -> None:
    recording = tasks.Recording("PickCube-v1", 240, 60)
    data = _solutions(recording).head(1)
    replay = tasks.SideResult(
        {
            "plain__pose_steps": data.pose_steps[0],
            "plain__positions": data.poses[0][:, :, :3].copy(),
            "plain__success": data.final_success,
        }
    )
    assert layer.recording_difference(replay, data) == (0.0, 0)
    replay.arrays["plain__positions"][1, 0, 0] = np.nan
    assert not np.isfinite(layer.recording_difference(replay, data)[0])
    replay.arrays["plain__positions"] = replay.arrays["plain__positions"][:0]
    replay.arrays["plain__pose_steps"] = replay.arrays["plain__pose_steps"][:0]
    assert not np.isfinite(layer.recording_difference(replay, data)[0])


def test_invalid_final_state_cannot_be_reduced_to_a_success_flag() -> None:
    final = {"final_poses": np.array([[[np.nan, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]]])}
    with pytest.raises(ValueError, match="non-finite final_poses"):
        task_success.success("PullCube-v1", final, np.zeros((1, 3)))


def test_full_replays_share_one_recording_per_task_and_frequency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class AllInputsChecked(Exception):
        pass

    context = Context(
        "full",
        tmp_path,
        REFERENCE_DIR,
        "ms3-python",
        False,
        None,
        ms3_plan_python="planner",
    )
    paths: dict[tasks.Recording, layer.RecordingFile] = {}
    seen: list[tuple[tasks.Recording, str]] = []

    def record_once(ctx: Context, recording: tasks.Recording) -> layer.RecordingFile:
        assert recording not in paths
        path = ctx.reference_dir / "tasks" / f"{recording.slug}.npz"
        paths[recording] = layer.RecordingFile(path, layer.sha256(path))
        return paths[recording]

    def ms3(
        ctx: Context,
        recording: tasks.Recording,
        backend: str,
        path: layer.RecordingFile,
    ) -> tasks.SideResult:
        assert path == paths[recording]
        seen.append((recording, backend))
        return tasks.SideResult({})

    def ms4(
        ctx: Context,
        plan: dict[layer.Key, int],
        recordings: dict[tasks.Recording, layer.RecordingFile],
    ) -> None:
        assert recordings == paths
        assert {r for r, _ in plan} == set(tasks.recordings())
        assert set(seen) == {(r, b) for r in paths for b in ("physx_cpu", "physx_cuda")}
        raise AllInputsChecked

    monkeypatch.setattr(layer, "recorded", record_once)
    monkeypatch.setattr(layer, "ms3_replays", ms3)
    monkeypatch.setattr(layer, "ms4_replays", ms4)
    with pytest.raises(AllInputsChecked):
        layer.run(context)


def test_worker_digest_checks_actual_bytes_and_roundtrips(tmp_path: Path) -> None:
    path = tmp_path / "plan.npz"
    np.savez(path, actions=np.zeros(2))
    expected = layer.sha256(path)
    arrays, actual = read_recording(path, expected)
    assert actual == expected
    np.testing.assert_array_equal(arrays["actions"], [0, 0])
    replay = tasks.SideResult({"plain__success": np.array([True])}, actual)
    out = tmp_path / "replay.npz"
    replay.save(out)
    saved = tasks.SideResult.load(out).head(1)
    saved.check_recording(expected)
    assert saved.recording_sha256 == expected
    np.savez(path, actions=np.ones(2))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        read_recording(path, expected)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        saved.check_recording(layer.sha256(path), allow_legacy=True)
    with pytest.raises(ValueError, match="worker recorded None"):
        tasks.SideResult({}).check_recording(expected)


def test_stale_archived_physx_replay_is_rejected_after_plan_replacement(
    tmp_path: Path,
) -> None:
    recording = tasks.recordings()[0]
    side = "tasks/" + recording.slug + "_physx_cpu.npz"
    (tmp_path / "tasks").mkdir()
    plan = tmp_path / "tasks" / f"{recording.slug}.npz"
    np.savez(plan, actions=np.zeros(2))
    original = layer.sha256(plan)
    tasks.SideResult({}).save(tmp_path / side)
    (tmp_path / MANIFEST).write_text(
        json.dumps({"files": {side: {"archived_plan_sha256": original}}})
    )
    context = Context("quick", tmp_path, tmp_path, None, False, None)
    legacy = layer.ms3_replays(
        context, recording, "physx_cpu", layer.RecordingFile(plan, original)
    )
    assert legacy.recording_sha256 is None
    np.savez(plan, actions=np.ones(2))
    with pytest.raises(ValueError, match="rebuild with --ms3-python"):
        layer.ms3_replays(
            context,
            recording,
            "physx_cpu",
            layer.RecordingFile(plan, layer.sha256(plan)),
        )


def test_new_plans_require_live_physx_before_planning(tmp_path: Path) -> None:
    context = Context(
        "quick", tmp_path, tmp_path, None, False, None, ms3_plan_python="planner"
    )
    with pytest.raises(ValueError, match="fresh PhysX replays"):
        layer.run(context)


@pytest.mark.parametrize("suite", ["quick", "full"])
def test_warning_report_keeps_each_workers_variant_and_replay_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, suite: Suite
) -> None:
    context = Context(suite, tmp_path, REFERENCE_DIR, None, False, None)
    slow, fast = (tasks.Recording("PickCube-v1", s, c) for s, c in tasks.FREQUENCIES)
    plan = {(slow, layer.MS4_CPU): 2}
    if suite == "full":
        plan.update({(fast, layer.MS4_GPU): 2, (fast, layer.MS4_GPU_TABLE): 2})

    def replay(jobs: list[Job], work_dir: Path) -> list[SolverWarnings | None]:
        warnings: list[SolverWarnings | None] = []
        for job in jobs:
            cfg = job.config
            names = [r["name"] for r in cfg["runs"]]
            result = tasks.SideResult(
                {f"{r}__success": np.ones(2, dtype=bool) for r in names},
                cfg["recording_sha256"],
            )
            result.save(cfg["out"])
            if names == ["copies"]:
                warnings.append(None)
            elif cfg["stiff_table"]:
                warnings.append(SolverWarnings(5, 1))
            elif len(names) > 1:
                warnings.append(SolverWarnings(7, 3))
            else:
                warnings.append(SolverWarnings(0, 0))
        return warnings

    monkeypatch.setattr(layer, "run_jobs", replay)
    inputs = {r: layer.RecordingFile(tmp_path / r.slug, r.slug) for r, _ in plan}
    results, lines = layer.ms4_replays(context, plan, inputs)
    assert results.keys() == plan.keys()
    assert f"| PickCube-v1 | 100/20 | {layer.MS4_CPU} | plain | 0 | 0 |" in lines
    if suite == "full":
        runs = ", ".join(r.name for r in tasks.replay_runs(fast, 2, gpu=True))
        assert f"| PickCube-v1 | 240/60 | {layer.MS4_GPU} | {runs} | 7 | 3 |" in lines
        assert (
            f"| PickCube-v1 | 240/60 | {layer.MS4_GPU} | copies | Unavailable | Unavailable |"
            in lines
        )
        assert (
            f"| PickCube-v1 | 240/60 | {layer.MS4_GPU_TABLE} | plain | 5 | 1 |" in lines
        )
        assert "copies__success" in results[fast, layer.MS4_GPU].arrays


def test_runtime_metadata_round_trip(tmp_path: Path) -> None:
    rec = tasks.Recording("PickCube-v1", 100, 20)
    outcome = tasks.SideResult(
        {"plain__success": np.array([True, False])},
        "digest",
        [{"runs": ["plain"], "runtime": {"num_envs": 2, "env_id": None}}],
    )
    outcome.save(tmp_path / "result.npz")
    stored = tasks.SideResult.load(tmp_path / "result.npz")
    assert stored.runtime_groups == outcome.runtime_groups
    assert stored.head(1).runtime_groups == outcome.runtime_groups
    assert set(stored.arrays) == set(outcome.arrays)
    data = _solutions(rec).head(2)
    for run, device in [
        (tasks.ReplayRun("oops__name"), "cpu"),
        (tasks.ReplayRun("a", settle=-1), "cpu"),
        (tasks.ReplayRun("a", order=(0, 1)), "cpu"),
        (tasks.ReplayRun("a", order=(0, -1)), "cuda"),
        (tasks.ReplayRun("a", order=()), "cuda"),
        (tasks.ReplayRun("a", offsets=((0.0, 0.0, 0.0),)), "cpu"),
    ]:
        with pytest.raises(ValueError):
            tasks.run_ms4(rec, data, device, [run])


def test_replay_steel_preserves_inputs_and_reports_actual_solver() -> None:
    from mani_skill.sim.newton.steel import SteelSimConfig

    recording = tasks.Recording("PickCube-v1", 100, 20)
    data = _solutions(recording).head(1)
    data.actions = [data.actions[0][:4].copy()]
    data.steps = np.array([4])
    original = data.actions[0].copy()
    runs = [tasks.ReplayRun("case", finals=True)]
    cfg = SteelSimConfig(sim_freq=100, control_freq=20)
    with pytest.raises(ValueError, match="stiff_table"):
        tasks.run_ms4(recording, data, "cpu", runs, sim_config=cfg, stiff_table=True)
    result = tasks.run_ms4(recording, data, "cpu", runs, sim_config=cfg)
    compiled = result.runtime_groups[0]["runtime"]["simulation"]["compiled"]
    assert compiled["solver_implementation"] == "SolverSteel"
    assert compiled["integrator"] == "symplectic_euler"
    assert compiled["constraint_row_watermarks"]["articulation_raw_high_water"] > 0
    assert result.finals("case")["finger_force"].shape == (1, 2, 3)
    np.testing.assert_array_equal(data.actions[0], original)
