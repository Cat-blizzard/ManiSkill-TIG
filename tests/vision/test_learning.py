"""Optional tensor bridge, true terminal probe and bounded actor-critic tests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import warp as wp

from benchmarks.vision.repeatability import check
from examples.vision.learn_pixels import Settings, pixels, targets, train
from mani_skill.vision.env import make_vision
from mani_skill.vision.pick_cube import pick_cube_cameras
from mani_skill.vision.torch_bridge import on_camera_stream, tensor_views

torch: Any = pytest.importorskip("torch")


def test_target_boundaries() -> None:
    """Terminate, truncate, both and continue give four distinct continuation rules."""
    rewards = torch.tensor([[1.0] * 4, [2.0] * 4])
    terminal = torch.tensor([[True, False, True, False], [False] * 4])
    timeout = torch.tensor([[False, True, True, False], [False] * 4])
    final = torch.tensor([[10.0, 20.0, 30.0, 40.0], [0.0] * 4])
    values = targets(rewards, terminal, timeout, final, torch.full((4,), 4.0), 0.5)
    np.testing.assert_array_equal(values.numpy(), [[1, 11, 1, 3], [4, 4, 4, 4]])


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu_sim)]
)
def test_alias_and_storage(device: str) -> None:
    """Mutations of the producer after consumption do not change the saved features."""
    if device != "cpu" and not (
        wp.get_cuda_device_count() and torch.cuda.is_available()
    ):
        pytest.skip("Warp and Torch CUDA required")
    with (
        on_camera_stream(device),
        make_vision(
            cameras=pick_cube_cameras(64, 64)[:1],
            obs_mode="rgbd",
            num_envs=2,
            physics_backend=f"newton.mj_warp:{device}",
            output="warp",
            borrow_observations=True,
            use_cuda_graph=device != "cpu",
        ) as env,
    ):
        first = env.reset(seed=1)[0]
        channels = first["sensor_data"]["front"]
        views = tensor_views(channels)
        for key in views:
            assert views[key].data_ptr() == channels[key].ptr
            assert str(views[key].device) == device
        x = pixels(first)
        fixed = x.clone()
        assert x.shape == (2, 4, 64, 64)
        assert not x.requires_grad
        second = env.reset(seed=6)[0]
        later = pixels(second)
        assert not torch.equal(x, later)
        assert torch.equal(x, fixed)
        with pytest.raises(TypeError, match="Warp"):
            tensor_views({"rgb": np.zeros((1, 8, 8, 3), np.uint8)})
        if device != "cpu":
            with torch.cuda.stream(torch.cuda.Stream()):
                with pytest.raises(RuntimeError, match="on_camera_stream"):
                    pixels(second)


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu_sim)]
)
def test_learning_artifacts(device: str, tmp_path: Path) -> None:
    """Save and reload a policy and verify the terminal, timeout and video paths."""
    if device != "cpu" and not (
        wp.get_cuda_device_count() and torch.cuda.is_available()
    ):
        pytest.skip("Warp and Torch CUDA required")
    ffmpeg = pytest.importorskip("imageio_ffmpeg")
    out = tmp_path / "run"
    settings = Settings(
        worlds=2,
        device=device,
        mode="rgb" if device == "cpu" else "rgbd",
        graph=device != "cpu",
        horizon=13,
        updates=4,
        evaluation_steps=3,
    )
    report = train(out, settings)
    assert json.loads((out / "training.json").read_text()) == json.loads(
        json.dumps(report, allow_nan=False)
    )
    assert report["transitions"] == 104
    assert report["held_action_max_change"] > 0
    assert report["parameter_change_l2"] > 0
    assert report["boundary_probe"]["terminated"] == [True, False]
    assert sum(r["timeouts"] for r in report["updates"]) >= 2
    assert any(
        len(reset["rows"]) == 1 for r in report["updates"] for reset in r["resets"]
    )
    assert report["evaluation"]["max_repeat_action_delta"] < 1e-4
    assert (
        report["policy_sha256"]
        == hashlib.sha256((out / "policy.pt").read_bytes()).hexdigest()
    )
    assert (
        report["evaluation"]["video_sha256"]
        == hashlib.sha256((out / "evaluation.mp4").read_bytes()).hexdigest()
    )
    with np.load(out / "evaluation.npz", allow_pickle=False) as data:
        assert data["actions"].shape == (3, 2, 8)
        assert np.all(np.abs(data["actions"]) <= 1)
        np.testing.assert_allclose(
            data["actions"], data["repeat_actions"], rtol=0, atol=1e-4, equal_nan=False
        )
    assert report["input_shape_nchw"] == [2, 3 if device == "cpu" else 4, 64, 64]
    reader = ffmpeg.read_frames(str(out / "evaluation.mp4"))
    try:
        assert next(reader)["size"] == (320, 240)
        assert sum(1 for _ in reader) == settings.evaluation_steps
    finally:
        reader.close()
    audit = check(out)
    assert audit["replayed_controls"] == 6
    assert audit["same_tensor_action_max_error"] == 0
    assert audit["same_state_input_max_error"] == 0
    assert audit["open_loop_max_error"]["flags"] == 0
    assert audit["open_loop_max_error"]["prediction"] < 1e-4
    (out / "policy.pt").write_bytes(b"truncated")
    with pytest.raises(ValueError, match="policy digest"):
        check(out)
