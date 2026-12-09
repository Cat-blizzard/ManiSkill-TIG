# Checks layer 3 (benchmarks/scenes/tasks.py, benchmarks/layers/tasks.py): the stored
# ManiSkill 3 recordings are complete and consistent; the framework's PhysX CPU replay
# reproduces them and the success rewrite judges as ManiSkill 3 did; the runs, flip
# rates and seed classes are computed as the design says; MS4 replays a seed.

import numpy as np
import pytest

from benchmarks.layers import tasks as layer
from benchmarks.ms3 import task_success
from benchmarks.report import REFERENCE_DIR
from benchmarks.scenes import tasks
from benchmarks.tolerances import TASK_REPLAY_MATCH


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
