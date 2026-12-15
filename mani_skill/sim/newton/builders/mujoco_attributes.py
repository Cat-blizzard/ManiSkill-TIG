"""Keep Newton 1.8's MuJoCo attribute callbacks from owning their targets."""

from __future__ import annotations

import weakref
from collections.abc import Callable
from typing import Any, cast

import newton

_Finalizer = Callable[
    [newton.ModelBuilder, newton.Model, newton.ModelBuilder.CustomAttribute], None
]


def _nonowning_finalizer(finalize: _Finalizer) -> _Finalizer:
    """Allow Newton to install an alias without retaining the compiled model."""

    def apply(
        builder: newton.ModelBuilder,
        model: newton.Model,
        attribute: newton.ModelBuilder.CustomAttribute,
    ) -> None:
        # Newton creates legacy getters during finalization. Keep its conversion,
        # warnings and live array lookup, without model -> getter -> model.
        finalize(builder, weakref.proxy(model), attribute)

    return apply


class _Registration:
    """Forward schema registration without giving USD parsers the owning builder.

    Newton's equality schema constructs both records through type(builder).
    A bare weak proxy has the wrong type for those lookups. The parser callbacks
    can read the target for as long as its owning template is alive.
    """

    CustomAttribute = newton.ModelBuilder.CustomAttribute
    CustomFrequency = newton.ModelBuilder.CustomFrequency

    def __init__(self, builder: newton.ModelBuilder) -> None:
        self._target = weakref.proxy(builder)

    def __getattr__(self, key: str) -> Any:
        return getattr(self._target, key)


def register_mujoco_attributes(builder: newton.ModelBuilder) -> None:
    """Register attributes on this builder without patching the Newton process."""
    newton.solvers.SolverMuJoCo.register_custom_attributes(
        cast(newton.ModelBuilder, _Registration(builder))
    )


class SceneModelBuilder(newton.ModelBuilder):
    """Adapt only the final scene builder after every template merge.

    Newton 1.8 compares finalizers by identity when merging. Keep native and MS4
    templates interchangeable. Its two joint-spring finalizers create closures
    on the model, so pass a weak view only during those calls. No global hook,
    live getter table or third-party template is changed.
    """

    def finalize_scene(self, device: str | None) -> newton.Model:
        callbacks = self._custom_attribute_model_finalizers
        original: dict[str, _Finalizer] = {}
        try:
            for key in ("mujoco:dof_passive_stiffness", "mujoco:dof_springref"):
                if key in callbacks:
                    original[key] = callbacks[key]
                    callbacks[key] = _nonowning_finalizer(callbacks[key])
            return self.finalize(device=device)
        finally:
            callbacks.update(original)
