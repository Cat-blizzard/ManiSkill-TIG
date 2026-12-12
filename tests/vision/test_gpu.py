"""Check Linux CUDA image contracts, split devices, batch isolation and graph replay."""

from typing import Any

import numpy as np
import pytest
import warp as wp

from mani_skill.envs import make
from mani_skill.sim.newton.sim import NewtonSimConfig
from mani_skill.vision.env import make_vision
from mani_skill.vision.newton_renderer import NewtonRenderer
from mani_skill.vision.newton_source import NewtonSource
from mani_skill.vision.pick_cube import pick_cube_cameras

pytestmark = pytest.mark.gpu_sim
_warp: Any = wp


@pytest.fixture(autouse=True)
def require_cuda() -> None:
    """Skip GPU checks cleanly on CPU-only machines."""
    if not wp.get_cuda_device_count():
        pytest.skip("CUDA device required")


@pytest.mark.parametrize("physics", ["cpu", "cuda:0"])
def test_split_render_devices(physics: str) -> None:
    """Render identical physical poses through CPU and CUDA, then reset only one world."""
    env = make("PickCube-v1", num_envs=2, physics_backend=f"newton.mj_warp:{physics}")
    try:
        env.reset(seed=42)
        source = NewtonSource(env)
        cameras = pick_cube_cameras(100, 76)
        with (
            NewtonRenderer(source.scene, cameras, device="cpu") as cpu,
            NewtonRenderer(source.scene, cameras, device="cuda:0") as gpu,
        ):
            before = gpu.capture(source.read())
            env.reset(env_idx=[0], seed=37)
            gpu_images = gpu.capture(source.read())
            cpu_images = cpu.capture(source.read())
            for name, sample in gpu_images.items():
                assert all(buf.device.is_cuda for buf in sample.data.values())
                # DLPack transport shares device memory without an image download.
                source_rgb = sample.data["rgb"]
                alias = _warp.from_dlpack(source_rgb)
                assert alias.ptr == source_rgb.ptr
                assert alias.shape == source_rgb.shape
                a, b = sample.numpy(), cpu_images[name].numpy()
                for key, values in a.items():
                    np.testing.assert_array_equal(
                        values[1], before[name].numpy()[key][1]
                    )
                assert not np.array_equal(a["rgb"][0], before[name].numpy()["rgb"][0])
                np.testing.assert_allclose(
                    sample.camera_to_world.numpy(),
                    cpu_images[name].camera_to_world.numpy(),
                    atol=2e-6,
                )
                mask = a["segmentation"] == b["segmentation"]
                dz = np.abs(a["depth"][mask] - b["depth"][mask])
                print(
                    physics,
                    name,
                    "label agreement",
                    mask.mean(),
                    "p99 matched depth m",
                    np.percentile(dz, 99),
                )
                assert mask.mean() > 0.998
                assert np.percentile(dz, 99) < 1e-4
    finally:
        env.close()


@pytest.mark.parametrize("physics_graph", [False, True])
def test_graph_and_restore(physics_graph: bool) -> None:
    """Check control graph on/off and a distinct visual graph at committed boundaries."""
    env = make(
        "PickCube-v1",
        num_envs=4,
        physics_backend="newton.mj_warp:cuda:0",
        sim_config=NewtonSimConfig(use_cuda_graph=physics_graph),
        control_mode="pd_joint_delta_pos",
    )
    try:
        env.reset(seed=31)
        assert (
            env.get_runtime_config()["simulation"]["compiled"]["cuda_graph"]
            is physics_graph
        )
        source = NewtonSource(env)
        with NewtonRenderer(
            source.scene, pick_cube_cameras(96, 72), device="cuda:0"
        ) as renderer:
            snapshot = env.capture_episode()
            prior = renderer.capture(source.read())
            wp.synchronize_device("cuda:0")
            with wp.ScopedCapture(device="cuda:0") as capture:
                captured = renderer.capture(source.read(), copy=False)
            graph: Any = capture.graph
            assert graph is not None
            for stage in ("initial", "stepped", "reset", "restored"):
                if stage == "stepped":
                    env.step(np.full((4, 8), 0.8, dtype=np.float32))
                elif stage == "reset":
                    env.reset(env_idx=[1, 3], seed=46)
                elif stage == "restored":
                    env.restore_episode(snapshot)
                wp.capture_launch(graph)
                replayed = {n: image.numpy() for n, image in captured.items()}
                poses = {
                    n: image.camera_to_world.numpy() for n, image in captured.items()
                }
                eager = renderer.capture(source.read())
                for name in captured:
                    np.testing.assert_array_equal(
                        poses[name], eager[name].camera_to_world.numpy()
                    )
                    for key, values in replayed[name].items():
                        np.testing.assert_array_equal(values, eager[name].numpy()[key])
                        if stage == "restored":
                            np.testing.assert_array_equal(
                                values, prior[name].numpy()[key]
                            )
                    if stage in ("stepped", "reset"):
                        assert not np.array_equal(
                            replayed[name]["depth"], prior[name].numpy()["depth"]
                        )
            # Release the graph before the renderer's private buffers go away.
            del graph, capture
    finally:
        env.close()


def test_replay_refreshes_time_and_owns_outputs() -> None:
    """Run both graphs through one environment and replace the input storage."""
    from dataclasses import replace

    env = make("PickCube-v1", num_envs=3, physics_backend="newton.mj_warp:cuda:0")
    try:
        env.reset(seed=42)
        source = NewtonSource(env)
        cameras = pick_cube_cameras(80, 60)
        with (
            NewtonRenderer(
                source.scene, cameras, device="cuda:0", use_cuda_graph=True
            ) as graph,
            NewtonRenderer(source.scene, cameras, device="cuda:0") as eager,
        ):
            before = graph.capture(source.read())
            original = before["wrist"].numpy()["depth"]
            for i in range(3):
                env.step(None)
                if i == 1:
                    env.reset(env_idx=[2], seed=135)
                frame = source.read()
                if i == 2:
                    frame = replace(frame, body_poses=_warp.clone(frame.body_poses))
                expected = eager.capture(frame)
                actual = graph.capture(frame, copy=False)
                for name in expected:
                    assert actual[name].time == pytest.approx((i + 1) / 60)
                    for key, values in actual[name].numpy().items():
                        np.testing.assert_array_equal(
                            values, expected[name].numpy()[key]
                        )
            np.testing.assert_array_equal(before["wrist"].numpy()["depth"], original)
            assert before["wrist"].time == 0
    finally:
        env.close()


def test_repeated_worlds_and_large_batch() -> None:
    """Check every output row in a repeated two-seed experiment, including the tail."""
    env = make("PickCube-v1", num_envs=128, physics_backend="newton.mj_warp:cuda:0")
    try:
        env.reset(seed=[11, 92] * 64)
        source = NewtonSource(env)
        with NewtonRenderer(
            source.scene,
            pick_cube_cameras(96, 72),
            device="cuda:0",
            use_cuda_graph=True,
        ) as renderer:
            prior = renderer.capture(source.read())
            env.reset(env_idx=[127, 0], seed=[38, 37])
            later = renderer.capture(source.read())
            for name in prior:
                a = prior[name].numpy()
                b = later[name].numpy()
                assert not np.array_equal(a["segmentation"][0], a["segmentation"][1])
                for key, value in a.items():
                    assert value.shape[0] == 128
                    np.testing.assert_array_equal(value[2:], value[:-2])
                    np.testing.assert_array_equal(value[1:-1], b[key][1:-1])
                for row in (0, 127):
                    assert not np.array_equal(a["depth"][row], b["depth"][row])
    finally:
        env.close()


def test_policy_and_recording_cuda() -> None:
    """Check graph-backed owned Warp policy observations alongside a host recording."""
    with make_vision(
        num_envs=4,
        physics_backend="newton.mj_warp:cuda:0",
        cameras=pick_cube_cameras(96, 64),
        record_camera=pick_cube_cameras(120, 94)[0],
        render_mode="rgb_array",
        obs_mode="rgbd",
        output="warp",
        use_cuda_graph=True,
    ) as env:
        first, _ = env.reset(seed=42)
        snapshot = env.capture_episode()
        orig = first["sensor_data"]["wrist"]
        assert all(a.device.is_cuda for a in orig.values())
        images = {k: v.numpy() for k, v in orig.items()}
        recording = env.render()
        assert recording is not None and recording.shape == (4, 94, 120, 3)
        later = env.reset(seed=37, env_idx=[1, 3])[0]["sensor_data"]["wrist"]
        for key, image in images.items():
            assert orig[key].ptr != later[key].ptr
            np.testing.assert_array_equal(image, orig[key].numpy())
            after = later[key].numpy()
            np.testing.assert_array_equal(image[::2], after[::2])
            assert not np.array_equal(image[1::2], after[1::2])
        env.step(None)
        env.restore_episode(snapshot)
        restored = env.get_obs()["sensor_data"]["wrist"]
        for key, image in images.items():
            np.testing.assert_array_equal(image, restored[key].numpy())
        np.testing.assert_array_equal(env.render(), recording)
