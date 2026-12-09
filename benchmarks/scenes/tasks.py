"""Layer 3, task replays (Goal 5 design 6): ManiSkill 3's PickCube, PushCube, PullCube
and StackCube with the Panda (StackCube's default is the Panda with a wrist camera; a
camera does not change the physics), ``pd_joint_pos``. ManiSkill 3's own motion
planning solutions run once per seed on PhysX CPU, at 100/20 Hz (ManiSkill 3's
default) and at 240/60 Hz (MS4's), and their actions, start states and outcomes are
stored; every side then replays them."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

TASKS = ("PickCube-v1", "PushCube-v1", "PullCube-v1", "StackCube-v1")
FREQUENCIES = ((100, 20), (240, 60))
SEEDS = tuple(range(50))
EVERY = 5
"""Object poses are stored every EVERY control steps (and after the last)."""


@dataclass(frozen=True)
class Recording:
    """ManiSkill 3's solution runs of one task at one frequency, all seeds."""

    task: str
    sim_freq: int
    control_freq: int

    @property
    def slug(self) -> str:
        return f"{self.task.split('-')[0].lower()}_{self.sim_freq}hz"

    def spec(self) -> dict[str, Any]:
        """The spec of ``benchmarks/ms3/run.py solutions``."""
        return {
            "run": {"backend": "physx_cpu"},
            "task": {
                "env_id": self.task,
                "seeds": list(SEEDS),
                "sim_freq": self.sim_freq,
                "control_freq": self.control_freq,
                "every": EVERY,
            },
        }


def recordings() -> list[Recording]:
    return [Recording(t, s, c) for t in TASKS for s, c in FREQUENCIES]


@dataclass
class Solutions:
    """A stored recording, split per seed."""

    seeds: Any
    steps: Any
    planned: Any
    final_success: Any
    qpos0: Any
    objects0: Any
    goal: Any
    actions: list[Any]
    success: list[Any]
    poses: list[Any]
    pose_steps: list[Any]

    @staticmethod
    def from_npz(data: Any) -> Solutions:
        steps = data["steps"]
        ends = steps.cumsum()
        starts = ends - steps
        pose_steps = data["pose_steps"]
        frame_ends = (pose_steps == 0).nonzero()[0].tolist()[1:] + [len(pose_steps)]
        frame_starts = [0, *frame_ends[:-1]]
        return Solutions(
            seeds=data["seeds"],
            steps=steps,
            planned=data["planned"],
            final_success=data["final_success"],
            qpos0=data["qpos0"],
            objects0=data["objects0"],
            goal=data["goal"],
            actions=[data["actions"][a:b] for a, b in zip(starts, ends, strict=True)],
            success=[data["success"][a:b] for a, b in zip(starts, ends, strict=True)],
            poses=[
                data["poses"][a:b]
                for a, b in zip(frame_starts, frame_ends, strict=True)
            ],
            pose_steps=[
                pose_steps[a:b] for a, b in zip(frame_starts, frame_ends, strict=True)
            ],
        )
