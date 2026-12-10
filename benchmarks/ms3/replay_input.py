"""Read the same solution bytes for the digest and the replay in both environments."""

import hashlib
import io
from pathlib import Path
from typing import Any

import numpy as np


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
