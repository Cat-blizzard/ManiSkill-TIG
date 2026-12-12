"""Join scene provenance, control outcomes and calibrated observations by event."""

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import warp as wp

from examples.integration import pickcube
from mani_skill.asset_manager import verify_manifest
from mani_skill.envs import BaseEnv, make


@pytest.mark.parametrize(
    ("device", "solver", "integrator"),
    [
        ("cpu", "mj_warp", "implicitfast"),
        ("cpu", "steel", "symplectic_euler"),
        pytest.param("cuda:0", "mj_warp", "discrete", marks=pytest.mark.gpu_sim),
        pytest.param("cuda:0", "steel", "symplectic_euler", marks=pytest.mark.gpu_sim),
    ],
)
def test_pickcube_recording(
    tmp_path: Path, device: str, solver: str, integrator: str
) -> None:
    gpu = device != "cpu"
    if gpu and not wp.is_cuda_available():
        pytest.skip("CUDA required")
    folder = tmp_path / "run"
    pickcube.record(
        folder,
        physics_backend=f"newton.{solver}:{device}",
        discrete=integrator == "discrete",
        camera_graph=gpu,
    )
    index = json.loads((folder / "run.json").read_text())
    runtime = index["runtime"]
    compiled = runtime["simulation"]["compiled"]
    assert compiled["integrator"] == integrator
    assert runtime["obs_mode"] == "state"
    vision = runtime["vision"]
    assert vision["visual_cuda_graph_captured"] is gpu
    assert vision["pose_device"] == vision["render_device"] == device
    path = folder / "assets.json"
    verify_manifest(path, strict_framework=True).require_match()
    manifest = json.loads(path.read_text())
    assert manifest["manifest_sha256"] == index["asset_manifest_sha256"]
    uses = {use["asset"].split("@")[0]: use for use in manifest["uses"]}
    assert set(uses) == {"panda", "table"}
    for use in uses.values():
        assert use["operation"] == "environment"
        assert use["runtime"] == {
            "env_id": "PickCube-v1",
            "backend": f"newton.{solver}",
            "solver": compiled["solver_implementation"],
        }
    assert uses["panda"]["source_sha256"] == runtime["robot_description_sha256"]

    events = index["events"]
    assert [e["clock"]["physics_steps"] for e in events] == [0, 4, 8, 8, 4, 8]
    assert events[3]["clock"]["elapsed_steps"] == [0, 2, 0]
    assert events[3]["inputs"] == {"env_idx": [2, 0], "seed": 8}
    for event in events:
        data = folder / event["file"]
        assert hashlib.sha256(data.read_bytes()).hexdigest() == event["sha256"]
        with np.load(data, allow_pickle=False) as sample:
            for camera in vision["cameras"]:
                name = camera["name"]
                shape = (3, camera["height"], camera["width"])
                for channel in ("rgb", "depth", "segmentation", "pointcloud"):
                    assert sample[f"{name}_{channel}"].shape[:3] == shape
                ids = np.unique(sample[f"{name}_segmentation"])
                assert set(ids) <= {0, *vision["labels"].values()}
                np.testing.assert_allclose(
                    sample[f"{name}_intrinsic_cv"][0], camera["K"]
                )

    with (
        np.load(folder / "checkpoint.npz") as saved,
        np.load(folder / "restored.npz") as restored,
        np.load(folder / "next.npz") as step,
        np.load(folder / "reset_selected.npz") as reset,
        np.load(folder / "replayed.npz") as replay,
    ):
        for key in restored:
            np.testing.assert_array_equal(restored[key], saved[key], err_msg=key)
            np.testing.assert_array_equal(reset[key][1], step[key][1], err_msg=key)
        assert not np.array_equal(step["state"][0], reset["state"][0])
        for key in ("action", "success", "terminated", "truncated"):
            np.testing.assert_array_equal(step[key], replay[key], err_msg=key)
        if not gpu:
            for key in step:
                np.testing.assert_allclose(replay[key], step[key], rtol=0, atol=2e-5)
    with pytest.raises(FileExistsError):
        pickcube.record(folder)


@pytest.mark.parametrize("stage", ["cameras", "binding"])
def test_binding_failure_closes_the_verified_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    """Exactly one owner closes the native task on either setup failure."""
    tasks: list[BaseEnv] = []
    closes: list[BaseEnv] = []

    def track(*args: Any, **kwargs: Any) -> BaseEnv:
        """Monitor public close calls independently of idempotent scene cleanup."""
        task = make(*args, **kwargs)
        tasks.append(task)
        close = task.close

        def count_close() -> None:
            """Record every attempt to release this task."""
            closes.append(task)
            close()

        monkeypatch.setattr(task, "close", count_close)
        return task

    def reject_cameras(*args: Any) -> None:
        """Fail before the wrapper acquires any resources."""
        raise ValueError("camera setup failed")

    monkeypatch.setattr(pickcube, "make", track)
    if stage == "cameras":
        monkeypatch.setattr(pickcube, "pick_cube_cameras", reject_cameras)
    with pytest.raises(
        ValueError, match="camera setup failed" if stage == "cameras" else "CUDA"
    ):
        pickcube.record(tmp_path / "failed", camera_graph=True, worlds=1)
    assert not (tmp_path / "failed" / "run.json").exists()
    assert len(tasks) == 1
    assert closes == tasks
    with pytest.raises(RuntimeError, match="closed"):
        tasks[0].get_observation_clock()
