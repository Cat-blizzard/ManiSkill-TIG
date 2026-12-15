"""Check PickCube optical frames against the live hand and public camera API."""

import os
from typing import Any

import numpy as np
import pytest
import warp as wp
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation  # pyright: ignore[reportMissingTypeStubs]

from mani_skill.envs import make
from mani_skill.vision import Camera, Intrinsics, Scene, SceneFrame, look_at
from mani_skill.vision.env import Observation, VisionEnv
from mani_skill.vision.newton_renderer import NewtonRenderer
from mani_skill.vision.output import CHANNELS
from mani_skill.vision.pick_cube import pick_cube_cameras
from mani_skill.vision.rendering import Backend
from mani_skill.vision.scene import Body, Visual

_SEEDS = [2800, 45]
_MODES = [
    ("cpu", False),
    pytest.param("cuda:0", False, marks=pytest.mark.gpu_sim),
    pytest.param("cuda:0", True, marks=pytest.mark.gpu_sim),
]


def _check_capture(env: VisionEnv, obs: Observation, event: str = "") -> NDArray[Any]:
    """Tie returned pixels and calibration to the public hand pose at this boundary."""
    raw: Any = env.env
    sim = raw.scene.physics_sim
    bodies = sim.state.body_q.numpy().copy()
    clock = env.get_observation_clock()
    hands = raw.agent.robot.find_link_by_name("panda_hand").pose.numpy()
    mounts = np.broadcast_to(np.eye(4), (2, 4, 4)).copy()
    mounts[:, :3, :3] = Rotation.from_quat(hands[:, 3:]).as_matrix()
    mounts[:, :3, 3] = hands[:, :3]

    frames = env.capture()
    assert frames.keys() == {"front", "wrist"}
    matrices = {name: frame.checked_pose_numpy() for name, frame in frames.items()}
    pose_error = point_error = pixel_error = axial_error = 0.0
    for camera in env.cameras:
        frame = frames[camera.name]
        assert frame.time == clock["sim_time_seconds"]
        images = obs["sensor_data"][camera.name]
        assert images.keys() == set(CHANNELS)
        for key, values in frame.numpy().items():
            np.testing.assert_array_equal(values, images[key])
        poses = matrices[camera.name]
        expected = (
            mounts @ camera.pose
            if camera.name == "wrist"
            else np.broadcast_to(camera.pose, mounts.shape)
        )
        pose_error = max(pose_error, float(np.max(np.abs(poses - expected))))
        np.testing.assert_allclose(poses, expected, rtol=0, atol=2e-6)
        params = frame.parameters()
        np.testing.assert_allclose(
            params["extrinsic_cv"], np.linalg.inv(expected), rtol=0, atol=2e-6
        )
        np.testing.assert_allclose(
            params["cam2world_gl"], expected * [1, -1, -1, 1], rtol=0, atol=2e-6
        )
        k = camera.intrinsics
        for world, pose in enumerate(poses):
            depth = images["depth"][world, ..., 0]
            assert depth.shape == (60, 80)
            y, x = np.nonzero(depth)
            assert len(y)
            uv = np.column_stack((x, y))
            z = depth[y, x]
            xyz = images["pointcloud"][world, y, x]
            # Independent pinhole lift using only the configured K and physical mount.
            rays = np.column_stack(
                ((x - k.cx) / k.fx, (y - k.cy) / k.fy, np.ones(len(y)))
            )
            rotation, origin = expected[world, :3, :3], expected[world, :3, 3]
            physical = (rays * z[:, None]) @ rotation.T + origin
            point_error = max(point_error, float(np.max(np.abs(xyz - physical))))
            np.testing.assert_allclose(xyz, physical, rtol=0, atol=2e-6)
            local = (xyz - origin) @ rotation
            uv_live = local[:, :2] / local[:, 2:] * (k.fx, k.fy) + (k.cx, k.cy)
            axial_error = max(axial_error, float(np.max(np.abs(local[:, 2] - z))))
            pixel_error = max(pixel_error, float(np.max(np.abs(uv_live - uv))))
            np.testing.assert_allclose(local[:, 2], z, rtol=0, atol=2e-6)
            np.testing.assert_allclose(uv_live, uv, rtol=0, atol=1e-3)
            # Pass the renderer's own unmodified pose to both public methods as well.
            lifted = k.unproject(uv, z, pose)
            pixels, axial = k.project(xyz, pose)
            np.testing.assert_allclose(xyz, lifted, rtol=0, atol=2e-6)
            np.testing.assert_allclose(axial, z, rtol=0, atol=2e-6)
            np.testing.assert_allclose(pixels, uv, rtol=0, atol=1e-3)
    if event:
        np.testing.assert_array_equal(env.render(), obs["sensor_data"]["wrist"]["rgb"])
        print(
            "live_optics",
            env.renderer,
            event,
            clock["physics_steps"],
            "max_pose",
            pose_error,
            "max_xyz_m",
            point_error,
            "max_z_m",
            axial_error,
            "max_uv_px",
            pixel_error,
        )
    assert clock == env.get_observation_clock()
    np.testing.assert_array_equal(bodies, sim.state.body_q.numpy())
    return matrices["wrist"]


def _assert_images(
    first: Observation, second: Observation, *, row: int | None = None
) -> None:
    """Compare all camera channels without tolerating drift in a preserved world."""
    for name, images in first["sensor_data"].items():
        for key, value in images.items():
            other = second["sensor_data"][name][key]
            if row is None:
                np.testing.assert_array_equal(value, other)
            else:
                np.testing.assert_array_equal(value[row], other[row])


def _check_timeline(env: VisionEnv, graph: bool) -> None:
    """Follow the three QA controls, including a reset that keeps the physical clock."""
    initial, _ = env.reset(seed=_SEEDS)
    start = _check_capture(env, initial, "initial")
    assert env.get_runtime_config()["vision"]["visual_cuda_graph_captured"] is graph
    snapshot = env.capture_episode()
    actions = np.random.default_rng(36).uniform(-0.4, 0.4, (3, 2, 8)).astype(np.float32)
    actions[0, 0] = [0] * 7 + [1]
    previous = start
    for step, action in enumerate(actions, 1):
        stepped = env.step(action)[0]
        pose = _check_capture(env, stepped, f"action-{step}")
        assert np.max(np.abs(pose[1] - previous[1])) > 1e-5
        if step == 1:
            before = env.get_observation_clock()
            moving = env.capture_episode()
            partial = env.reset(env_idx=[0])[0]
            selected = _check_capture(env, partial, "partial")
            after = env.get_observation_clock()
            assert before["physics_steps"] == after["physics_steps"]
            assert after["elapsed_steps"] == [0, 1]
            np.testing.assert_array_equal(selected[1], pose[1])
            _assert_images(stepped, partial, row=1)
            assert not np.array_equal(selected[0], pose[0])
            assert not np.array_equal(
                stepped["sensor_data"]["front"]["depth"][0],
                partial["sensor_data"]["front"]["depth"][0],
            )
            # A same-time restore has no new tick to invalidate a cached image.
            env.restore_episode(moving)
            restored = env.get_obs()
            np.testing.assert_array_equal(
                _check_capture(env, restored, "restore-same-time"), pose
            )
            _assert_images(restored, stepped)
            assert env.get_observation_clock() == before
            repeated = env.reset(env_idx=[0])[0]
            _assert_images(repeated, partial)
            np.testing.assert_array_equal(
                _check_capture(env, repeated, "partial-replay"), selected
            )
        previous = pose
    env.restore_episode(snapshot)
    restored = env.get_obs()
    np.testing.assert_array_equal(_check_capture(env, restored, "rewind"), start)
    _assert_images(restored, initial)
    different = env.reset(seed=[5, 6])[0]
    changed = _check_capture(env, different, "other-seeds")
    assert np.max(np.abs(changed - start)) > 1e-4
    rebuilt = env.reset(seed=_SEEDS, reconfigure=True)[0]
    assert env.binding_generation == 2
    np.testing.assert_array_equal(_check_capture(env, rebuilt, "rebuilt"), start)
    _assert_images(rebuilt, initial)


@pytest.mark.parametrize(
    "device,graph,solver,renderer",
    [
        pytest.param("cpu", False, "mj_warp", "newton", id="cpu-False"),
        ("cpu", False, "steel", "newton"),
        ("cpu", False, "mj_warp", "osmesa"),
        ("cpu", False, "steel", "osmesa"),
        pytest.param(
            "cuda:0",
            False,
            "mj_warp",
            "newton",
            marks=pytest.mark.gpu_sim,
            id="cuda:0-False",
        ),
        pytest.param(
            "cuda:0",
            True,
            "mj_warp",
            "newton",
            marks=pytest.mark.gpu_sim,
            id="cuda:0-True",
        ),
    ],
)
def test_pickcube_optical_frames(
    device: str, graph: bool, solver: str, renderer: Backend
) -> None:
    """Check each physics boundary, including all 34 QA seeds on Newton MJ Warp."""
    if device != "cpu" and not wp.get_cuda_device_count():
        pytest.skip("CUDA device required")
    if renderer == "osmesa":
        if os.environ.get("PYOPENGL_PLATFORM") != "osmesa":
            pytest.skip("select PYOPENGL_PLATFORM=osmesa")
        pytest.importorskip("OpenGL.osmesa")
    cameras = pick_cube_cameras(80, 60)
    raw = make(
        "PickCube-v1",
        physics_backend=f"newton.{solver}:{device}",
        obs_mode="state",
        num_envs=2,
        control_mode="pd_joint_delta_pos",
        max_episode_steps=3,
    )
    with VisionEnv(
        raw,
        cameras,
        obs_mode="+".join(CHANNELS),
        use_cuda_graph=graph,
        renderer=renderer,
        render_mode="rgb_array",
        record_camera=cameras[1],
    ) as env:
        print("trajectory", solver, renderer, device, "graph", graph)
        _check_timeline(env, graph)
        if solver == "mj_warp" and renderer == "newton":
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
