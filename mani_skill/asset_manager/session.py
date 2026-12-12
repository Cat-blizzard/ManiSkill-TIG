"""Explicit environment ownership and leased asset lifetimes."""

from __future__ import annotations

from collections.abc import Callable
from numbers import Integral
from typing import Any, Generic, TypeVar

from ._history import Capture
from ._snapshot import Record
from .errors import ManifestError
from .visual import VisualExporter

_Env = TypeVar("_Env")
_Result = TypeVar("_Result")


def _reset_request(kwargs: Record, count: int) -> Record:
    """Describe a successful MS4 reset. The native API validates the request."""
    options = dict(kwargs.get("options") or {})
    idx = options.pop("env_idx", kwargs.get("env_idx"))
    mask = options.pop("reset_mask", None)
    if mask is not None:
        idx = [i for i, v in enumerate(mask) if v]
    worlds = None if idx is None else [int(i) for i in idx]
    seed = kwargs.get("seed")
    if seed is not None:
        seed = int(seed) if isinstance(seed, Integral) else [int(s) for s in seed]
    return {
        "scope": "full"
        if worlds is None or len(worlds) == count
        else "partial"
        if worlds
        else "empty",
        "worlds": worlds,
        "seed": seed,
        "reconfigure_requested": bool(
            options.pop("reconfigure", False) or kwargs.get("reconfigure", False)
        ),
        "other_option_names": sorted(options),
    }


class EnvironmentSession(Generic[_Env]):
    """Created by AssetRecorder.environment. One task and optionally one owner.

    Use session.reset for recorded resets. Actions are deliberately issued on
    owner itself. A failed lifecycle operation invalidates this session.
    """

    def __init__(
        self,
        native: _Env,
        start: int | None,
        capture: Callable[[], Capture],
        publish: Callable[[Capture, str, Any, Record, VisualExporter | None], None],
    ) -> None:
        self.native = native
        self._native: Any = native
        self._owner: Any = native
        self._start = start
        self._capture = capture
        self._publish = publish
        self._scene = self._owner.scene
        self._generation = 0
        self._closed = False
        self._failed = False

    @property
    def generation(self) -> int:
        """Zero for the original native scene. Advances on observed replacement."""
        return self._generation

    @property
    def owner(self) -> Any:
        """The native task until an owning wrapper has been bound."""
        self._require_live()
        return self._owner

    def _require_live(self) -> None:
        if self._closed or self._failed:
            raise ManifestError("environment session closed or invalidated")
        if self._native.scene is not self._scene:
            self._failed = True
            raise ManifestError("scene changed outside session.reset")

    def _operate(
        self,
        operation: str,
        call: Callable[[], _Result],
        kwargs: Record | None = None,
        visual: VisualExporter | None = None,
    ) -> _Result:
        self._require_live()
        try:
            capture = self._capture()
            if operation == "checkpoint":
                capture.observer = None
            with capture.window():
                result = call()
            scene = self._native.scene
            changed = scene is not self._scene
            if changed and operation != "reset":
                raise ManifestError(f"unexpected scene replacement during {operation}")
            generation = self._generation + int(changed)
            details: Record = {
                "session": self._start,
                "generation": generation,
                "scene_changed": changed,
                "reset": None,
            }
            if kwargs is not None:
                details["reset"] = _reset_request(kwargs, self._native.num_envs)
            self._publish(capture, operation, self._owner, details, visual)
            self._generation = generation
            self._scene = scene
            return result
        except BaseException:
            self._failed = True
            raise

    def bind(
        self, factory: Callable[[_Env], _Result], *, owns_on_entry: bool = False
    ) -> _Result:
        """Bind an owning wrapper. Set owns_on_entry if it closes on factory error."""
        if self._owner is not self.native:
            raise ManifestError("an owning wrapper is already bound")

        def create() -> _Result:
            try:
                wrapper = factory(self.native)
            except BaseException:
                if owns_on_entry:
                    self._closed = True
                raise
            if (
                wrapper is self.native
                or getattr(wrapper, "env", None) is not self.native
                or not callable(getattr(wrapper, "close", None))
            ):
                raise ManifestError(
                    "wrapper must own this native env and expose close()"
                )
            # Transfer immediately on return. An observer or readback can still fail.
            self._owner = wrapper
            return wrapper

        return self._operate("bind", create)

    def reset(self, **kwargs: Any) -> Any:
        """Forward the request unchanged and check resources across the reset."""
        return self._operate("reset", lambda: self._owner.reset(**kwargs), kwargs)

    def checkpoint(self, *, visual: VisualExporter | None = None) -> None:
        """Check the live task, optionally exporting current visual parts under lease."""
        self._operate("checkpoint", lambda: None, visual=visual)

    def close(self) -> None:
        """Release the owner once. The enclosing context releases leases last."""
        if self._closed:
            return
        self._closed = True
        try:
            self._owner.close()
        except BaseException:
            if self._owner is not self.native:
                # MS4 close is idempotent. A failed wrapper may not reach it.
                self._native.close()
            raise
        finally:
            self._scene = None
