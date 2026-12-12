"""Keep public camera APIs independent of backend initialization and USD schema order."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path


def test_public_api_defers_renderer_imports() -> None:
    """Measure a fresh interpreter because collection may have loaded a backend.

    Loading Newton before the first USD stage can change default collision
    attributes. Choosing camera calibration or importing the high-level wrapper
    must not implicitly make that choice for an application.
    """
    code = """
import json
import sys

initial = set(sys.modules)
from mani_skill.vision.pick_cube import pick_cube_cameras
cameras = pick_cube_cameras(80, 60)
after_calibration = set(sys.modules)
from mani_skill.vision.env import VisionEnv, make_vision

backends = {"newton", "pxr.Usd", "torch", "OpenGL", "gymnasium",
            "mani_skill.vision.newton_source", "mani_skill.vision.newton_renderer"}
print(json.dumps({
    "cameras": [camera.name for camera in cameras],
    "calibration": sorted((after_calibration - initial) & (backends | {"warp"})),
    "wrapper": sorted((set(sys.modules) - initial) & backends),
}))
"""
    output = subprocess.check_output(
        [sys.executable, "-c", code],
        cwd=Path(__file__).resolve().parents[2],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        text=True,
    )
    assert json.loads(output.splitlines()[-1]) == {
        "cameras": ["front", "wrist"],
        "calibration": [],
        "wrapper": [],
    }
