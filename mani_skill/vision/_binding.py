"""Select a read-only scene adapter independently of the requested image backend."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

from .scene import SceneSource

if TYPE_CHECKING:
    from mani_skill.envs import BaseEnv


class LiveSource(SceneSource, Protocol):
    """Binding to the current topology, with no ownership of the simulator."""

    @property
    def device(self) -> object:
        """Device of the borrowed transforms."""
        ...

    def is_current(self, env: BaseEnv) -> bool:
        """Check the topology binding independently of the simulation clock."""
        ...


def bind_source(env: BaseEnv, reservations: tuple[tuple[str, int], ...]) -> LiveSource:
    """Keep the source choice out of both image renderers and the task wrapper."""
    from .newton_source import NewtonSource

    return NewtonSource(env, reserved_labels=reservations)
