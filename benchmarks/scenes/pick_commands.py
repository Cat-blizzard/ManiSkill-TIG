"""Fixed PickCube-v1 delta commands and absolute targets for controlled replay."""

from __future__ import annotations

import hashlib
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation  # pyright: ignore[reportMissingTypeStubs]

from benchmarks.scenes.box_geometry import Array, box_gap, rotation
from mani_skill import PACKAGE_ASSET_DIR

URDF = PACKAGE_ASSET_DIR / "robots" / "panda" / "panda_v2.urdf"
FINGERS = ("panda_leftfinger", "panda_rightfinger")
HALF = np.full(3, 0.02)


def array_digest(values: Array) -> str:
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


@dataclass(frozen=True)
class Commands:
    initial: Array
    action: Array
    target: Array

    @classmethod
    def load(cls, path: Path, sha256: str) -> Commands:
        """Check the actual source bytes, dimensions and controller equations."""
        import io

        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != sha256:
            raise ValueError("command archive sha256 mismatch")
        with np.load(io.BytesIO(data), allow_pickle=False) as f:
            obs, action, target = f["obs"], f["action"], f["target"]
        if action.ndim != 3 or action.shape[2] != 8 or min(action.shape) < 1:
            raise ValueError("expected action shape (steps, worlds, 8)")
        steps, n, _ = action.shape
        if obs.shape != (steps + 1, n, 42) or target.shape != (steps, n, 9):
            raise ValueError("expected T+1 states and T drive targets for every world")
        if any(
            a.dtype != np.float32 or not np.isfinite(a).all()
            for a in (obs, action, target)
        ):
            raise ValueError("expected finite float32 states and commands")
        if (np.abs(action) > 1).any():
            raise ValueError("delta action outside [-1, 1]")
        if np.any(obs[0, :, 18]) or np.any(obs[0, :, 9:18]):
            raise ValueError(
                "a command trace must start at reset, at rest and ungrasped"
            )
        # One float32 multiply and add, bounded by two ULP at |q| <= 3.
        if not np.allclose(
            obs[:-1, :, :7] + action[:, :, :7] * 0.1,
            target[:, :, :7],
            rtol=0,
            atol=5e-7,
        ):
            raise ValueError("inconsistent absolute Panda arm target")
        if not np.allclose(
            0.015 + action[:, :, 7:] * 0.025, target[:, :, 7:], rtol=0, atol=8e-9
        ):
            raise ValueError("inconsistent finger targets")
        return cls(obs[0].copy(), action, target)

    def select(self, ids: list[int]) -> Commands:
        n = len(self.initial)
        if (
            not ids
            or len(set(ids)) != len(ids)
            or any(type(i) is not int or i < 0 or i >= n for i in ids)
        ):
            raise ValueError("select distinct worlds inside the archive")
        return Commands(
            self.initial[ids].copy(),
            self.action[:, ids].copy(),
            self.target[:, ids].copy(),
        )


def finger_gaps(cube: Array, fingers: Array) -> tuple[Array, Array]:
    """Minimum gap to each finger and each finger's distance to the table.

    Use every collision box in the packaged URDF and measured link poses.
    No solver contact activation, margin, target position or force is used.
    """
    root = ET.parse(URDF)
    cube_rotation = rotation(cube[..., 3:])
    gaps: list[Array] = []
    table: list[Array] = []
    for side, name in enumerate(FINGERS):
        poses = fingers[..., side, :]
        orient = rotation(poses[..., 3:])
        parts: list[Array] = []
        heights: list[Array] = []
        for shape in root.findall(f"./link[@name='{name}']/collision"):
            xyz = shape.find("origin")
            box = shape.find("geometry/box")
            if box is None or xyz is None:
                raise ValueError("expected Panda collision boxes with local origins")
            offset = np.fromstring(xyz.attrib["xyz"], sep=" ")
            rotation_local = Rotation.from_euler(
                "xyz", np.fromstring(xyz.attrib["rpy"], sep=" ")
            ).as_matrix()
            half = np.fromstring(box.attrib["size"], sep=" ") / 2
            center = poses[..., :3] + orient @ offset
            axes = orient @ rotation_local
            parts.append(
                box_gap(cube[..., :3], cube_rotation, HALF, center, axes, half)
            )
            heights.append(center[..., 2] - np.abs(axes[..., 2, :]) @ half)
        gaps.append(np.min(parts, axis=0))
        table.append(np.min(heights, axis=0))
    return np.stack(gaps, axis=-1), np.stack(table, axis=-1)
