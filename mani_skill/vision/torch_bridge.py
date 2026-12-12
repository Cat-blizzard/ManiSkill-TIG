"""Optional Torch access to a Warp camera batch on its producer stream."""

from __future__ import annotations

import importlib
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from typing import Any

import warp as wp

# Runtime tensor and stream factories have incomplete optional Torch annotations.
_warp: Any = wp


@contextmanager
def on_camera_stream(device: str) -> Generator[None, None, None]:
    """Use one stream for both the camera producer and Torch consumer.

    Enclose camera initialization, acquisition and training. GPU work already
    queued on the caller's Torch stream precedes this block. Work on that
    caller's stream after exit waits for the block, without blocking the CPU.
    """
    torch = importlib.import_module("torch")
    target = wp.get_device(device)
    if target.is_cpu:
        yield
        return
    with wp.ScopedDevice(target):
        caller = torch.cuda.current_stream(device=str(target))
        optical: Any = _warp.stream_to_torch(wp.get_stream(target))
        optical.wait_stream(caller)
        try:
            with torch.cuda.stream(optical):
                yield
        finally:
            caller.wait_stream(optical)


def tensor_views(channels: Mapping[str, Any]) -> dict[str, Any]:
    """Share the current NHWC buffers. Do not mutate or retain borrowed views.

    Take a copy or compute features before the producer's next capture. Use
    on_camera_stream on CUDA, as pointer aliasing alone provides no ordering.
    """
    torch = importlib.import_module("torch")
    views: dict[str, Any] = {}
    for key, array in channels.items():
        if not isinstance(array, _warp.array):
            raise TypeError("tensor_views requires Warp camera output")
        buf: Any = array
        if buf.device.is_cuda:
            consumer = torch.cuda.current_stream(device=str(buf.device))
            producer: Any = wp.get_stream(buf.device)
            if consumer.cuda_stream != producer.cuda_stream:
                raise RuntimeError("use on_camera_stream for GPU camera consumption")
        tensor: Any = _warp.to_torch(buf)
        if tensor.data_ptr() != buf.ptr or tuple(tensor.shape) != buf.shape:
            raise RuntimeError("unexpected copy or shape change in the Warp bridge")
        views[key] = tensor
    return views
