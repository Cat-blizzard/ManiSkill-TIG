"""State invariants for indexed resets in the ManiSkill 3 PickCube adapter."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float32]


@dataclass
class ResetAudit:
    cleared_stale_grasps: int = 0
    partial_resets: int = 0
    unchanged_worlds: int = 0
    reread_worlds: int = 0
    max_position_difference_m: float = 0.0
    max_quaternion_difference: float = 0.0

    def save(self, directory: Path, *, role: Literal["train", "eval"]) -> None:
        """Keep role identity independent of which reset paths were exercised."""
        if self.partial_resets or self.cleared_stale_grasps:
            (directory / f"physx_{role}_reset_audit.json").write_text(
                json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8"
            )

    def begin_episode(self, obs: FloatArray, keep: NDArray[np.bool_]) -> None:
        """Contact from the preceding solve has no sample in a new episode."""
        self.cleared_stale_grasps += int(np.count_nonzero(obs[~keep, 18]))
        obs[~keep, 18] = 0

    def reconcile(
        self,
        previous: FloatArray,
        current: FloatArray,
        keep: NDArray[np.bool_],
        before: FloatArray,
        after: FloatArray,
        world_offsets: FloatArray,
    ) -> None:
        """Keep one sample per simulation time when only FK readback was repeated.

        PhysX computes Panda link poses on its float32 world grid. An indexed
        reset invokes FK even for siblings. First require the *entire* physical
        state and actuators of those siblings to be identical. Then check the
        derived TCP fields against a rounding budget of one grid ULP per link
        along the seven-axis chain plus the tool. Reject any other change.
        """
        ids = np.flatnonzero(keep)
        if not len(ids):
            return
        if not np.array_equal(before[keep], after[keep]):
            row, col = np.argwhere(before[keep] != after[keep])[0]
            raise RuntimeError(
                f"physical state changed on reset, world {ids[row]}, column {col}"
            )
        old, new = previous[keep], current[keep]
        delta = np.abs(new - old)
        # The object is unchanged. Its position relative to the TCP must still
        # be computed from the same two world-space points.
        if not np.array_equal(new[:, 36:39], new[:, 29:32] - new[:, 19:22]):
            raise RuntimeError("inconsistent TCP-to-object vector after reset")
        scale = 1 + np.max(np.abs(world_offsets[keep]), axis=1)
        position = delta[:, 19:22].max(axis=1)
        rotation = delta[:, 22:26].max(axis=1)
        # Also retain the original adapter's global readback cap.
        grid = 1 + float(np.max(np.abs(world_offsets)))
        allowed = np.minimum(
            8 * np.spacing(scale.astype(np.float32)),
            2 * np.finfo(np.float32).eps * grid,
        )
        valid = (position <= allowed) & (rotation <= 8 * np.finfo(np.float32).eps)
        if not valid.all():
            row = int(np.flatnonzero(~valid)[0])
            raise RuntimeError(
                f"TCP readback changed beyond FK precision in world {ids[row]} "
                f"(position {position[row]} m, quaternion {rotation[row]})"
            )
        separate = delta.copy()
        separate[:, 19:26] = 0
        separate[:, 36:39] = 0
        if np.any(separate):
            row, col = np.argwhere(separate != 0)[0]
            raise RuntimeError(
                f"observation changed on reset, world {ids[row]}, column {col}"
            )
        self.partial_resets += 1
        self.unchanged_worlds += len(ids)
        self.reread_worlds += int((delta != 0).any(axis=1).sum())
        self.max_position_difference_m = max(
            self.max_position_difference_m, float(position.max())
        )
        self.max_quaternion_difference = max(
            self.max_quaternion_difference, float(rotation.max())
        )
        current[keep, 19:26] = old[:, 19:26]
        current[keep, 36:39] = old[:, 36:39]
