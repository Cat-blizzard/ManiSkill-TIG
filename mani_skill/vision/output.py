"""Describe calibrated image batches independently of how rays intersect a scene."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol, cast

import numpy as np
from numpy.typing import NDArray

from .camera import Camera
from .scene import SceneFrame

Channel = Literal["rgb", "depth", "segmentation", "pointcloud"]
CHANNELS: tuple[Channel, ...] = ("rgb", "depth", "segmentation", "pointcloud")


def validate_request(cameras: Sequence[Camera], channels: Sequence[Channel]) -> None:
    """Reject empty, duplicate or unavailable channels and duplicate view names."""
    if not cameras or len({c.name for c in cameras}) != len(cameras):
        raise ValueError("require at least one camera and unique camera names")
    if (
        not channels
        or len(set(channels)) != len(channels)
        or not set(channels) <= set(CHANNELS)
    ):
        raise ValueError(f"choose distinct channels from {CHANNELS}")


def select_names(
    cameras: Mapping[str, Any], names: Sequence[str] | None
) -> tuple[str, ...]:
    """Resolve a validated list of camera names before updating any frame."""
    selected = tuple(cameras) if names is None else tuple(names)
    if (
        not selected
        or len(set(selected)) != len(selected)
        or not set(selected) <= cameras.keys()
    ):
        raise ValueError("choose distinct, configured camera names")
    return selected


def _host(array: Any) -> NDArray[Any]:
    """Detach an array, using the device download itself as the copy when possible."""
    if isinstance(array, np.ndarray):
        return cast(NDArray[Any], array.copy())
    values: NDArray[Any] = array.numpy()
    return values.copy() if array.device.is_cpu else values


@dataclass(frozen=True, slots=True, eq=False)
class CameraFrame:
    """A calibrated batch. Buffers are Warp device arrays or NumPy host arrays.

    Each requested channel is (N,H,W,C). camera_to_world is (N,4,4) with CV
    axes. A borrowed batch expires on the next capture into the same camera.
    Newton marks invalid optical poses with a non-finite matrix on the device.
    Checking parameters explicitly reports the error at host readback.
    """

    camera: Camera
    time: float
    camera_to_world: Any
    data: Mapping[Channel, Any]

    def numpy(self) -> dict[str, NDArray[Any]]:
        """Return independent host images, synchronizing device work if needed."""
        return {key: _host(value) for key, value in self.data.items()}

    def camera_points_numpy(self) -> NDArray[np.float32]:
        """Lift axial depth into CV camera coordinates in metres on the host.

        Request depth explicitly. Invalid samples stay at (0, 0, 0) and are
        identified by their depth mask even when the world origin is visible.
        This convenience method downloads the depth channel on a GPU.
        """
        if "depth" not in self.data:
            raise ValueError("camera-local reconstruction requires depth")
        z = _host(self.data["depth"])
        rays = self.camera.intrinsics.rays().astype(np.float32)
        return np.multiply(z, rays, dtype=np.float32)

    def checked_pose_numpy(self) -> NDArray[Any]:
        """Read this draw's optical poses on the host and reject invalid worlds."""
        poses = _host(self.camera_to_world)
        if not np.isfinite(poses).all():
            raise ValueError(f"invalid optical pose for camera {self.camera.name!r}")
        return poses

    def parameters(self) -> dict[str, NDArray[Any]]:
        """Return batched K, world-to-CV and GL-to-world matrices in host memory."""
        poses = self.checked_pose_numpy().astype(np.float64, copy=False)
        k = self.camera.intrinsics.matrix
        return {
            "intrinsic_cv": np.broadcast_to(k, (len(poses), 3, 3)).copy(),
            "extrinsic_cv": np.linalg.inv(poses),
            "cam2world_gl": poses * np.array([1.0, -1.0, -1.0, 1.0]),
        }


class Renderer(Protocol):
    """Compiled camera sensor. One renderer owns the resources for multiple cameras."""

    def capture(
        self,
        frame: SceneFrame,
        *,
        copy: bool = True,
        names: Sequence[str] | None = None,
    ) -> dict[str, CameraFrame]:
        """Capture requested cameras at one state, returning owned images by default."""
        ...

    def close(self) -> None:
        """Release buffers and acceleration data without closing the source."""
        ...


def rgb_array(
    renderer: Renderer, frame: SceneFrame, name: str, *, validate_pose: bool = False
) -> NDArray[np.uint8]:
    """Record a detached NHWC RGB batch from a named view without starting a viewer."""
    sample = renderer.capture(frame, copy=False, names=(name,))[name]
    if validate_pose:
        sample.checked_pose_numpy()
    if "rgb" not in sample.data:
        raise ValueError("recording requires an RGB channel")
    return _host(sample.data["rgb"])
