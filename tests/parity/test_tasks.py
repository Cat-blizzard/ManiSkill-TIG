# Checks layer 3's stored ManiSkill 3 recordings (benchmarks/scenes/tasks.py): every
# task and frequency has every seed, with a start state, actions and outcome that fit
# together.

import numpy as np

from benchmarks.report import REFERENCE_DIR
from benchmarks.scenes import tasks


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
