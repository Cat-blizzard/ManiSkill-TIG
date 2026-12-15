"""Exercise R2-05 with the real CPU renderer and an independently stale pose stream."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import cast

import numpy as np
import pytest
import warp as wp
from numpy.typing import NDArray

from mani_skill.vision.newton_source import NewtonSource
from mani_skill.vision.scene import SceneFrame
from tools.qa import pickcube as probe


def test_one_boundary_latency_is_a_camera_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Render coherent previous poses at the current time after the second action."""
    original = NewtonSource.read
    held: wp.array[wp.transformf] | None = None
    injections: list[float] = []

    def stale(source: NewtonSource) -> SceneFrame:
        nonlocal held
        frame = original(source)
        if frame.time == 4 / 240:
            held = wp.array(
                cast(NDArray[np.float32], frame.body_poses.numpy()).copy(),
                dtype=wp.transformf,
                device="cpu",
            )
        if frame.time == 8 / 240:
            assert held is not None
            injections.append(frame.time)
            return replace(frame, body_poses=held)
        return frame

    monkeypatch.setattr(NewtonSource, "read", stale)
    status = probe._run("C", "cpu", tmp_path)
    assert injections and set(injections) == {8 / 240}
    assert status == 1
    errors = json.loads((tmp_path / "camera-errors.json").read_text())
    assert list(errors) == probe.MODES["cpu"]
    for failures in errors.values():
        assert failures
        for error in failures:
            assert error["camera"] == "wrist"
            assert error["time"] == 8 / 240 and error["elapsed"] == [1, 2]
            assert error["kind"] == "extrinsics"
            assert (
                np.max(
                    np.abs(
                        np.array(error["camera_to_world"])
                        - error["expected_camera_to_world"]
                    )
                )
                > 2e-6
            )


def test_recorded_timeline_has_every_view_and_boundary(tmp_path: Path) -> None:
    """The reset and first step share time, but they require separate image evidence."""
    assert probe._run("D", "cpu", tmp_path) == 0
    meta = json.loads((tmp_path / "runtime.json").read_text())
    assert meta["camera_boundaries"] == [
        "initial",
        "step1",
        "partial_reset",
        "step2",
        "step3",
    ]
    with np.load(tmp_path / "frames.npz") as saved:
        for view in ("front", "wrist"):
            for channel, (width, dtype) in probe.CHANNELS.items():
                frames = saved[f"{view}_{channel}"]
                assert frames.shape == (3, 5, 2, 60, 80, width)
                assert frames.dtype == dtype
                np.testing.assert_array_equal(frames[0], frames[1])
                np.testing.assert_array_equal(frames[0], frames[2])
                np.testing.assert_array_equal(frames[:, 1, 1], frames[:, 2, 1])
            observed = saved[f"{view}_camera_to_world"]
            physical = saved[f"{view}_expected"]
            assert observed.shape == physical.shape == (3, 5, 2, 4, 4)
            np.testing.assert_allclose(observed, physical, atol=2e-6, rtol=0)
        assert saved["hand_pose"].shape == (3, 5, 2, 7)
        assert not np.array_equal(
            saved["wrist_rgb"][:, 1, 0], saved["wrist_rgb"][:, 2, 0]
        )
        assert not np.array_equal(
            saved["wrist_expected"][:, 2], saved["wrist_expected"][:, 3]
        )
