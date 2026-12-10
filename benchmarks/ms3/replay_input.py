"""Read the same solution bytes for the digest and the replay in both environments."""

import hashlib
import io
from pathlib import Path
from typing import Any

import numpy as np


def action_at_step(
    actions: np.ndarray[Any, Any], initial_qpos: np.ndarray[Any, Any], step: int
) -> np.ndarray[Any, Any]:
    """Return one Panda command, holding the start during settling or for an empty plan."""
    if step < 0 or len(actions) == 0:
        return np.concatenate([initial_qpos[:7], [1.0]]).astype(np.float32)
    return actions[min(step, len(actions) - 1)]


def read_recording(
    path: str | Path, expected_sha256: str | None = None
) -> tuple[dict[str, np.ndarray[Any, Any]], str]:
    payload = Path(path).read_bytes()
    actual = hashlib.sha256(payload).hexdigest()
    if expected_sha256 is not None and actual != expected_sha256:
        raise ValueError(
            f"recording SHA-256 mismatch for {path}: expected {expected_sha256}, read {actual}"
        )
    with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}, actual
