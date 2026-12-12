"""Track workspace failures and non-fatal solver iteration flags separately."""

# Warp's kernel compiler supplies scalar indexing and scalar types in device code.
# pyright: basic, reportIndexIssue=false, reportOperatorIssue=false

import mujoco_warp
import numpy as np
import warp as wp
from newton.solvers import SolverMuJoCo

_ITERATION_FLAGS = (
    mujoco_warp.OverflowType.ITERATIONS,
    mujoco_warp.OverflowType.LS_ITERATIONS,
)
_ITERATION_MASK = sum(int(flag) for flag in _ITERATION_FLAGS)


def iteration_warning_prints(mask: int) -> dict[str, bool]:
    """Decode the two MJWarp printf switches independently of device counters."""
    return {str(flag.name): bool(mask & int(flag)) for flag in _ITERATION_FLAGS}


class NewtonCapacityError(RuntimeError):
    """The simulation exceeded a contact or solver workspace capacity."""


@wp.kernel(enable_backward=False)
def _remember_overflow(
    latest: wp.array[wp.int32],
    kinds: wp.array[wp.int32],
    monitored_flags: int,
    step_counts: wp.array[wp.int64],
    first_steps: wp.array2d[wp.int64],
    detected: wp.array[wp.int32],
    iteration_flags: wp.array[wp.int32],
    limit_counts: wp.array2d[wp.int64],
    first_limits: wp.array2d[wp.int64],
):
    world = wp.tid()
    step = step_counts[world] + wp.int64(1)
    step_counts[world] = step
    raw = latest[world]
    if raw == 0:
        return
    for i in range(iteration_flags.shape[0]):
        if raw & iteration_flags[i] != 0:
            if limit_counts[i, world] == 0:
                first_limits[i, world] = step
            limit_counts[i, world] += wp.int64(1)
    flags = raw & monitored_flags
    if flags != 0:
        wp.atomic_or(detected, 0, flags)  # pyright: ignore[reportArgumentType]
        for kind in range(kinds.shape[0]):
            if flags & kinds[kind] != 0 and first_steps[kind, world] == 0:
                first_steps[kind, world] = step


class CapacityMonitor:
    """Keep the first overflowing physical step by world and kind on the device."""

    def __init__(
        self,
        solver: SolverMuJoCo,
        num_envs: int,
        rigid_contact_max: int,
        *,
        summarize_iterations: bool = False,
    ) -> None:
        self.observables = solver.observables({solver.ObservableKind.OVERFLOW})
        self._latest = self.observables.overflow
        assert self._latest is not None
        self._device = self._latest.device
        self._num_envs = num_envs
        self._contact_kinds = tuple(solver.OverflowBits)
        # Reaching a solver's iteration limit is separate from exhausting a buffer.
        self._limit_kinds = _ITERATION_FLAGS
        if summarize_iterations:
            # MJWarp specializes the printf branches at kernel generation, before
            # graph capture. These bits do not mask the overflow observable.
            opt = solver.mjw_model.opt
            opt.warn_overflow = int(opt.warn_overflow) & ~_ITERATION_MASK
        self._limit_flags = wp.array(
            [int(x) for x in self._limit_kinds], dtype=wp.int32, device=self._device
        )
        shape = (len(self._limit_kinds), num_envs)
        self._limit_counts = wp.zeros(shape, dtype=wp.int64, device=self._device)
        self._first_limits = wp.zeros(shape, dtype=wp.int64, device=self._device)
        self._kinds = (
            *self._contact_kinds,
            *(
                kind
                for kind in mujoco_warp.OverflowType
                if not int(kind) & _ITERATION_MASK
            ),
        )
        kind_values = [int(kind) for kind in self._kinds]
        self._monitored_flags = sum(kind_values)
        self._first_steps = wp.zeros(
            (len(self._kinds), num_envs), dtype=wp.int64, device=self._device
        )
        self._step_counts = wp.zeros(num_envs, dtype=wp.int64, device=self._device)
        self._detected = wp.zeros(1, dtype=wp.int32, device=self._device)
        self._kind_values = wp.array(kind_values, dtype=wp.int32, device=self._device)
        self._budgets = (
            f"rigid_contact_max={rigid_contact_max}, "
            f"naconmax={solver.mjw_data.naconmax} (shared), "
            f"njmax={solver.mjw_data.njmax} per world"
        )

    def sample(self) -> None:
        """Accumulate immediately after each solve, including inside a CUDA graph."""
        wp.launch(
            _remember_overflow,
            dim=self._num_envs,
            inputs=[
                self._latest,
                self._kind_values,
                self._monitored_flags,
                self._step_counts,
                self._first_steps,
                self._detected,
                self._limit_flags,
                self._limit_counts,
                self._first_limits,
            ],
            device=self._device,
        )

    def iteration_stats(self) -> dict[str, object]:
        """Report MJWarp flags since compilation, independent of episode resets.

        Each flagged world and physics step counts once per flag. A flag is
        neither a measure of the residual nor evidence of discarded rows.
        """
        stats: dict[str, object] = {"world_steps": int(self._step_counts.numpy().sum())}
        for kind, counts, first in zip(
            self._limit_kinds,
            self._limit_counts.numpy(),
            self._first_limits.numpy(),
            strict=True,
        ):
            worlds = np.flatnonzero(counts)
            hit = None
            if len(worlds):
                world = int(worlds[first[worlds].argmin()])
                hit = {"world": world, "physics_step": int(first[world])}
            assert kind.name is not None
            stats[kind.name] = {
                "world_steps": int(counts.sum()),
                "worlds": len(worlds),
                "first": hit,
            }
        return stats

    def check(self) -> None:
        """Read the combined status at a host boundary and report the first hits."""
        if not self._detected.numpy()[0]:
            return
        details: list[str] = []
        for kind, steps in zip(self._kinds, self._first_steps.numpy(), strict=True):
            worlds = np.flatnonzero(steps)
            if not len(worlds):
                continue
            if kind in self._contact_kinds:
                # Newton broadcasts the shared pool's status to every world.
                details.append(
                    f"{kind.name} shared pool at physics step {min(steps[worlds])}"
                )
            else:
                first_worlds = sorted(worlds, key=lambda world: steps[world])[:8]
                where = ", ".join(
                    f"world {world} at physics step {steps[world]}"
                    for world in first_worlds
                )
                remaining = len(worlds) - len(first_worlds)
                if remaining:
                    where += f" (+{remaining} more worlds)"
                details.append(f"{kind.name}: {where}")
        raise NewtonCapacityError(
            f"Newton capacity exceeded ({self._budgets}). " + "; ".join(details)
        )
