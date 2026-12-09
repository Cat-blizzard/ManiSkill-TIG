"""Layer 3, task replays (Goal 5 design 6): ManiSkill 3's motion planning solutions of
PickCube, PushCube, PullCube and StackCube (Panda, ``pd_joint_pos``), seeds 0 to 49, run
on PhysX CPU at 100/20 Hz and at 240/60 Hz. This part shows what was recorded: how
many seeds were planned, how many ManiSkill 3 counts as solved at the last step, and
how long the solutions are. The solutions use mplib, so they run in the planning
environment (``--ms3-plan-python``); without it the stored recordings are read."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from benchmarks.common.ms3 import ms3_result
from benchmarks.scenes import tasks

if TYPE_CHECKING:
    from benchmarks.report import Check, Context, Section


def recorded(context: Context, recording: tasks.Recording) -> Path:
    """ManiSkill 3's solution runs of one task and frequency; stored or live."""
    return ms3_result(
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


def run(context: Context) -> Section:
    from benchmarks.report import Check, Section

    lines = [
        __doc__ or "",
        "",
        "| Task | Hz | Seeds | Planned | Solved (last step) | Steps: median, max |",
        "|---|---|---|---|---|---|",
    ]
    checks: list[Check] = []
    for recording in tasks.recordings():
        data = tasks.Solutions.from_npz(np.load(recorded(context, recording)))
        n = len(data.seeds)
        planned = int(data.planned.sum())
        solved = int(data.final_success.sum())
        lines.append(
            f"| {recording.task} | {recording.sim_freq}/{recording.control_freq} | {n} "
            f"| {planned} | {solved} ({100 * solved / n:.0f} %) | "
            f"{int(np.median(data.steps))}, {int(data.steps.max())} |"
        )
        checks.append(
            Check(
                name=f"ManiSkill 3 solutions: {recording.task} "
                f"{recording.sim_freq}/{recording.control_freq} Hz",
                status="recorded",
                detail=f"{planned} of {n} planned, {solved} solved",
            )
        )
    return Section(
        title="Layer 3: task replays", checks=checks, markdown="\n".join(lines)
    )
