"""Resolve names and devices before constructing the shared Newton scene."""

import re
import warnings
from dataclasses import dataclass


@dataclass(frozen=True)
class BackendInfo:
    physics_backend_package: str
    physics_backend: str
    physics_device_id: str
    render_backend_package: str
    render_backend: str
    render_device_id: str


def _resolve(value: object, *, physics: bool) -> tuple[str, str]:
    name = "newton.mj_warp" if physics else "newton.warp"
    option = "physics_backend" if physics else "render_backend"
    if not isinstance(value, str):
        raise TypeError(f"{option} must be a string")
    backend, separator, device = value.partition(":")
    if physics and backend == "newton.mujoco_warp":
        warnings.warn(
            "newton.mujoco_warp is a legacy alias. Use newton.mj_warp.",
            FutureWarning,
            stacklevel=4,
        )
        backend = name
    choices = (name, "newton.steel") if physics else (name,)
    if backend not in choices or (
        separator and not re.fullmatch(r"cpu|cuda(?::[0-9]+)?", device)
    ):
        raise ValueError(
            f"Invalid {option} {value!r}. Supported forms are "
            + " or ".join(
                f"{key}, {key}:cpu, {key}:cuda and {key}:cuda:<index>"
                for key in choices
            )
            + "."
        )
    if not separator or device == "cpu":
        return backend, "cpu"
    index = device.partition(":")[2]
    return backend, f"cuda:{int(index or '0')}"


def parse_sim_and_render_backend(
    physics_backend: str, render_backend: str | None
) -> BackendInfo:
    """An omitted renderer follows the model device. Bare names select CPU."""
    physics, device = _resolve(physics_backend, physics=True)
    if render_backend is None:
        renderer, render_device = "newton.warp", device
    else:
        renderer, render_device = _resolve(render_backend, physics=False)
    if device != render_device:
        raise ValueError(
            f"Newton shares one model. physics_backend and render_backend must use "
            f"the same device, got {device} and {render_device}."
        )
    return BackendInfo("newton", physics, device, "newton", renderer, render_device)
