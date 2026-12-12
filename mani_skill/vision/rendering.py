"""Select an explicit sensor backend without changing the task's interactive viewer."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal

from .camera import Camera
from .output import CHANNELS, Channel
from .scene import Appearance, Scene

if TYPE_CHECKING:
    from .newton_renderer import NewtonRenderer
    from .osmesa_renderer import OSMesaRenderer

Backend = Literal["newton", "osmesa"]


def resolve_device(
    renderer: Backend, requested: str | None, poses: object, use_cuda_graph: bool
) -> str:
    """Reject incompatible replay placement before allocating the display model."""
    if requested is None:
        requested = "cpu" if renderer == "osmesa" else str(poses)
    if renderer == "newton" and use_cuda_graph:
        import warp as wp

        if wp.get_device(requested) != poses:
            raise ValueError("visual graph replay needs poses on the render device")
    return requested


def make_renderer(
    scene: Scene,
    cameras: Sequence[Camera],
    *,
    renderer: Backend = "newton",
    device: str = "cpu",
    channels: Sequence[Channel] = CHANNELS,
    appearance: Appearance | None = None,
    use_cuda_graph: bool = False,
) -> NewtonRenderer | OSMesaRenderer:
    """Load only the selected image generator. Never downgrade a device or feature."""
    if renderer == "osmesa":
        if device != "cpu" or use_cuda_graph:
            raise ValueError("OSMesa requires device='cpu' and eager execution")
        from .osmesa_renderer import OSMesaRenderer

        return OSMesaRenderer(scene, cameras, channels=channels, appearance=appearance)
    if renderer == "newton":
        from .newton_renderer import NewtonRenderer

        return NewtonRenderer(
            scene,
            cameras,
            device=device,
            channels=channels,
            appearance=appearance,
            use_cuda_graph=use_cuda_graph,
        )
    raise ValueError(f"unknown visual renderer {renderer!r}")
