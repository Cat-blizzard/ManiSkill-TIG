"""QA-07. Check each Newton optical frame at the public camera boundary."""

from typing import Any

import numpy as np
import pytest
import warp as wp
from scipy.spatial.transform import Rotation  # pyright: ignore[reportMissingTypeStubs]

from mani_skill.envs import make
from mani_skill.vision import Camera, Intrinsics, Scene, SceneFrame, look_at
from mani_skill.vision.env import Observation, VisionEnv
from mani_skill.vision.newton_renderer import NewtonRenderer
from mani_skill.vision.output import CHANNELS
from mani_skill.vision.pick_cube import pick_cube_cameras
from mani_skill.vision.scene import Body, Visual

_SEEDS = [2800, 45]
_MODES = [
    ("cpu", False),
    pytest.param("cuda:0", False, marks=pytest.mark.gpu_sim),
    pytest.param("cuda:0", True, marks=pytest.mark.gpu_sim),
]


def _check_capture(env: VisionEnv, obs: Observation) -> None:
    """Compare both calibration APIs and all rendered hits to the live hand pose."""
    raw: Any = env.env
    sim = raw.scene.physics_sim
    bodies = sim.state.body_q.numpy().copy()
    time = sim.sim_time
    frames = env.capture()
    assert time == sim.sim_time
    np.testing.assert_array_equal(bodies, sim.state.body_q.numpy())
    hands = raw.agent.robot.find_link_by_name("panda_hand").pose.numpy()
    mounts = np.broadcast_to(np.eye(4), (2, 4, 4)).copy()
    mounts[:, :3, :3] = Rotation.from_quat(hands[:, 3:]).as_matrix()
    mounts[:, :3, 3] = hands[:, :3]
    assert frames.keys() == {"front", "wrist"}
    for name, frame in frames.items():
        assert frame.time == time
        images = obs["sensor_data"][name]
        assert images.keys() == set(CHANNELS)
        for key, values in frame.numpy().items():
            np.testing.assert_array_equal(values, images[key])
        poses = frame.camera_to_world.numpy()
        expected = (
            mounts @ frame.camera.pose
            if name == "wrist"
            else np.broadcast_to(frame.camera.pose, poses.shape)
        )
        np.testing.assert_allclose(poses, expected, rtol=0, atol=2e-6)
        k = frame.camera.intrinsics
        for world, pose in enumerate(poses):
            depth = images["depth"][world, ..., 0]
            assert depth.shape == (60, 80)
            y, x = np.nonzero(depth)
            assert len(y)
            uv = np.column_stack((x, y))
            z = depth[y, x]
            xyz = images["pointcloud"][world, y, x]
            # Pass the returned float32 matrix unchanged to both public methods.
            lifted = k.unproject(uv, z, pose)
            pixels, axial = k.project(xyz, pose)
            np.testing.assert_allclose(xyz, lifted, rtol=0, atol=2e-6)
            np.testing.assert_allclose(axial, z, rtol=0, atol=2e-6)
            np.testing.assert_allclose(pixels, uv, rtol=0, atol=1e-3)


@pytest.mark.parametrize(("device", "graph"), _MODES)
def test_pickcube_optical_frames(device: str, graph: bool) -> None:
    """Exercise 34 initial states, motion, a partial reset, restore and rebuild."""
    if device != "cpu" and not wp.get_cuda_device_count():
        pytest.skip("CUDA device required")
    raw = make(
        "PickCube-v1",
        physics_backend=f"newton.mj_warp:{device}",
        obs_mode="state",
        num_envs=2,
        control_mode="pd_joint_delta_pos",
        max_episode_steps=3,
    )
    with VisionEnv(
        raw,
        pick_cube_cameras(80, 60),
        obs_mode="+".join(CHANNELS),
        use_cuda_graph=graph,
    ) as env:
        initial, _ = env.reset(seed=_SEEDS)
        _check_capture(env, initial)
        assert env.get_runtime_config()["vision"]["visual_cuda_graph_captured"] is graph
        snapshot = env.capture_episode()
        action = np.random.default_rng(36).uniform(-0.4, 0.4, (2, 8)).astype(np.float32)
        action[0] = [0] * 7 + [1]
        stepped = env.step(action)[0]
        _check_capture(env, stepped)
        partial = env.reset(env_idx=[0])[0]
        _check_capture(env, partial)
        for name, images in stepped["sensor_data"].items():
            for key, value in images.items():
                np.testing.assert_array_equal(
                    partial["sensor_data"][name][key][1], value[1]
                )
        env.restore_episode(snapshot)
        restored = env.get_obs()
        _check_capture(env, restored)
        for name, images in initial["sensor_data"].items():
            for key, value in images.items():
                np.testing.assert_array_equal(restored["sensor_data"][name][key], value)
        _check_capture(env, env.reset(seed=_SEEDS, reconfigure=True)[0])
        assert env.binding_generation == 2
        for i in range(0, 32, 2):
            _check_capture(env, env.reset(seed=[i, i + 1])[0])


@pytest.mark.parametrize(("device", "graph"), _MODES)
def test_scaled_and_invalid_mounts(device: str, graph: bool) -> None:
    """A translated mount and a floor expose inconsistent ray and matrix rotations."""
    if device != "cpu" and not wp.get_cuda_device_count():
        pytest.skip("CUDA device required")
    scene = Scene(
        worlds=2,
        bodies=(Body(0, "hand"), Body(1, "hand")),
        visuals=(Visual(-1, "floor", "plane", (0, 0, 0), (0.5, 0.5, 0.5), 0),),
        pose_count=1,
    )
    cal = Intrinsics.from_fov(21, 15, 0.6)
    local = look_at((0.2, -0.1, 0.08), (0.2, -0.1, -1.0), (0, 1, 0))
    camera = Camera("mounted", cal, local, mount="hand")
    # The same rotation at scales where a float32 sum of squares under/overflows.
    q = np.array([0.125, -0.0625, 0.25, 1.0])
    rows = np.zeros((2, 7), dtype=np.float32)
    rows[:, 2] = 0.9
    rows[0, 3:] = q * (2.0**-80)
    rows[1, 3:] = -q * (2.0**80)
    frame = SceneFrame(
        scene,
        wp.array(rows, dtype=wp.transformf, device=device),
        wp.array([[0, 0, 0, 0, 0, 0, 1]], dtype=wp.transformf, device=device),
        time=0.0,
    )
    bodies: Any = frame.body_poses
    mount = np.eye(4)
    mount[:3, :3] = Rotation.from_quat(q).as_matrix()
    mount[2, 3] = rows[0, 2]
    expected = mount @ local
    dz = cal.rays() @ expected[2, :3]
    expected_z = -expected[2, 3] / dz
    with NewtonRenderer(
        scene, [camera], device=device, use_cuda_graph=graph
    ) as renderer:
        image = renderer.capture(frame)["mounted"]
        for pose in image.camera_to_world.numpy():
            np.testing.assert_allclose(pose, expected, atol=2e-6, rtol=0)
        data = image.numpy()
        for world in range(2):
            np.testing.assert_allclose(
                data["depth"][world, ..., 0], expected_z, atol=2e-6, rtol=0
            )
            np.testing.assert_allclose(
                data["pointcloud"][world, ..., 2], 0, atol=2e-6, rtol=0
            )
        np.testing.assert_array_equal(bodies.numpy(), rows)
        for column, invalid in (
            (slice(3, None), 0.0),
            (4, np.inf),
            (5, np.nan),
            (1, np.nan),
        ):
            bad = rows.copy()
            bad[0, column] = invalid
            bodies.assign(bad)
            rejected = renderer.capture(frame)["mounted"]
            poses = rejected.camera_to_world.numpy()
            assert np.isnan(poses[0]).all()
            np.testing.assert_array_equal(poses[1], image.camera_to_world.numpy()[1])
            with pytest.raises(ValueError, match="rigid"):
                cal.unproject([0, 0], 1, poses[0])
            with pytest.raises(ValueError, match="rigid"):
                cal.project([0, 0, 0], poses[0])
            with pytest.raises(ValueError, match="optical pose"):
                rejected.parameters()
            for key, pixels in rejected.data.items():
                values = pixels.numpy()
                np.testing.assert_array_equal(values[1], data[key][1])
                if key == "rgb":
                    assert not values[0].any()
                elif key == "segmentation":
                    assert (values[0] == -1).all()
                else:
                    assert np.isnan(values[0]).all()
        bodies.assign(rows)
        recovered = renderer.capture(frame)["mounted"]
        np.testing.assert_array_equal(
            recovered.camera_to_world.numpy(), image.camera_to_world.numpy()
        )
        for key, pixels in recovered.numpy().items():
            np.testing.assert_array_equal(pixels, data[key])
