"""Exercise PickCube timelines, static subsets and isolation from Newton episode state."""

from typing import Any

import numpy as np
import pytest
from scipy.spatial.transform import Rotation  # pyright: ignore[reportMissingTypeStubs]

from mani_skill.envs import BaseEnv, make
from mani_skill.sim.core import Pose
from mani_skill.sim.core.base_sim import BaseSimConfig
from mani_skill.vision import Camera, CameraFrame, Intrinsics, look_at
from mani_skill.vision.env import make_vision
from mani_skill.vision.newton_renderer import NewtonRenderer
from mani_skill.vision.newton_source import NewtonSource
from mani_skill.vision.pick_cube import pick_cube_cameras


def assert_same(
    first: dict[str, CameraFrame], second: dict[str, CameraFrame], i: int, j: int
) -> None:
    """Compare every pixel and the live camera transform between two world rows."""
    assert first.keys() == second.keys()
    for name in first:
        a, b = first[name], second[name]
        np.testing.assert_array_equal(
            a.camera_to_world.numpy()[i], b.camera_to_world.numpy()[j]
        )
        for key in a.data:
            np.testing.assert_array_equal(
                a.data[key].numpy()[i], b.data[key].numpy()[j]
            )


def assert_wrist(env: BaseEnv, sample: CameraFrame) -> None:
    """Derive wrist optics independently from the public articulation link pose."""
    assert env.agent is not None
    poses = env.agent.robot.find_link_by_name("panda_hand").pose.numpy()
    transforms = np.broadcast_to(np.eye(4), (len(poses), 4, 4)).copy()
    transforms[:, :3, :3] = Rotation.from_quat(poses[:, 3:]).as_matrix()
    transforms[:, :3, 3] = poses[:, :3]
    np.testing.assert_allclose(
        sample.camera_to_world.numpy(),
        transforms @ sample.camera.pose,
        atol=2e-6,
        rtol=0,
    )


@pytest.mark.parametrize("solver", ["mj_warp", "steel"])
def test_pick_cube_timeline(solver: str) -> None:
    """Capture first frames, indexed resets, single ticks, episode restore and movement."""
    env = make(
        "PickCube-v1",
        num_envs=3,
        physics_backend=f"newton.{solver}:cpu",
        control_mode="pd_joint_delta_pos",
    )
    try:
        source = NewtonSource(env)
        with NewtonRenderer(source.scene, pick_cube_cameras(96, 72)) as renderer:
            initial = renderer.capture(source.read())
            assert initial["front"].time == 0
            assert_wrist(env, initial["wrist"])
            env.reset(seed=2026)
            for i in range(3):
                assert_same(initial, renderer.capture(source.read()), i, i)
            env.reset(seed=42)
            at_reset = renderer.capture(source.read())
            snapshot = env.capture_episode()
            pixels = at_reset["wrist"].numpy()
            action = np.full((3, 8), 0.55, dtype=np.float32)
            for _ in range(3):
                env.step(action)
            moved = renderer.capture(source.read())
            assert moved["front"].time == pytest.approx(3 / 60)
            assert_wrist(env, moved["wrist"])
            assert (
                np.max(
                    np.abs(
                        moved["wrist"].camera_to_world.numpy()
                        - at_reset["wrist"].camera_to_world.numpy()
                    )
                )
                > 1e-4
            )
            np.testing.assert_array_equal(
                at_reset["wrist"].numpy()["rgb"], pixels["rgb"]
            )
            env.reset(seed=[37, 19], env_idx=[2, 0])
            partial = renderer.capture(source.read())
            np.testing.assert_array_equal(env.elapsed_steps, [0, 3, 0])
            assert_same(moved, partial, 1, 1)
            for i in (0, 2):
                for name in partial:
                    assert not np.array_equal(
                        moved[name].numpy()["rgb"][i], partial[name].numpy()["rgb"][i]
                    )
            assert_wrist(env, partial["wrist"])
            env.scene.physics_sim.physics_step()
            tick = renderer.capture(source.read())
            assert tick["front"].time == pytest.approx(13 / 240)
            assert_wrist(env, tick["wrist"])
            env.restore_episode(snapshot)
            restored = renderer.capture(source.read())
            assert restored["front"].time == 0
            for i in range(3):
                assert_same(at_reset, restored, i, i)
            different = NewtonSource(env)
            with pytest.raises(ValueError, match="different scene"):
                renderer.capture(different.read())
    finally:
        env.close()


def test_single_vs_batch() -> None:
    """Check the same seed stream at a different index and repeated identical worlds."""
    images: list[dict[str, CameraFrame]] = []
    for seeds in ([45], [19, 45, 45]):
        env = make(
            "PickCube-v1", num_envs=len(seeds), physics_backend="newton.mj_warp:cpu"
        )
        try:
            env.reset(seed=seeds)
            source = NewtonSource(env)
            with NewtonRenderer(source.scene, pick_cube_cameras(81, 65)) as renderer:
                images.append(renderer.capture(source.read()))
        finally:
            env.close()
    assert_same(images[0], images[1], 0, 1)
    assert_same(images[0], images[1], 0, 2)


def test_no_physics_or_task_mutation() -> None:
    """Replay commands and compare control outputs and every captured physics array."""
    env = make(
        "PickCube-v1",
        num_envs=2,
        physics_backend="newton.mj_warp:cpu",
        control_mode="pd_joint_delta_pos",
    )
    try:
        env.reset(seed=47)
        saved = env.capture_episode()
        commands = (
            np.random.default_rng(36).uniform(-0.5, 0.5, (4, 2, 8)).astype(np.float32)
        )
        expected = [env.step(action) for action in commands]
        expected_next = env.reset()[0]
        env.restore_episode(saved)
        source = NewtonSource(env)
        with NewtonRenderer(source.scene, pick_cube_cameras(56, 48)) as renderer:
            before: Any = env.capture_episode().physics
            renderer.capture(source.read())
            after: Any = env.capture_episode().physics
            assert before.steps == after.steps
            for field in before.buffers:
                np.testing.assert_array_equal(
                    before.buffers[field].numpy(),
                    after.buffers[field].numpy(),
                    err_msg=field,
                )
            for action, control in zip(commands, expected, strict=True):
                step = env.step(action)
                renderer.capture(source.read())
                for actual, target in zip(step[:4], control[:4], strict=True):
                    np.testing.assert_array_equal(actual, target)
                for key in control[4]:
                    np.testing.assert_array_equal(step[4][key], control[4][key])
            np.testing.assert_array_equal(env.reset()[0], expected_next)
    finally:
        env.close()


class StaticSubset(BaseEnv):
    """A world-attached visible landmark exists only in two non-adjacent worlds."""

    def _load_scene(self) -> None:
        """Use the public scene builder to test static masks and pose edits."""
        builder = self.scene.create_actor_builder().set_scene_idxs([2, 0])
        builder.add_box_visual(half_size=(0.1, 0.1, 0.1))
        self.marker = builder.build_static("marker")
        ground = self.scene.create_actor_builder()
        ground.add_plane_visual(pose=Pose((0, 0, -0.5)), width=0, length=0)
        self.floor = ground.build_shared_static("floor")


def test_static_subset_moves_at_same_time() -> None:
    """Read world-attached shape transforms again even when the clock is unchanged."""
    env = StaticSubset(num_envs=3, physics_backend="newton.mj_warp:cpu")
    try:
        source = NewtonSource(env)
        cal = Intrinsics.from_fov(31, 31, 1.1)
        camera = Camera("top", cal, look_at((0, 0, 1), (0, 0, 0), (0, 1, 0)))
        with NewtonRenderer(source.scene, [camera]) as renderer:
            frame = renderer.capture(source.read())["top"]
            np.testing.assert_allclose(
                frame.numpy()["depth"][:, 15, 15, 0], [0.9, 1.5, 0.9], atol=1e-5
            )
            env.marker.set_pose(Pose((0.4, 0, 0)), [2])
            moved = renderer.capture(source.read())["top"]
            assert frame.time == moved.time
            np.testing.assert_allclose(
                moved.numpy()["depth"][:, 15, 15, 0], [0.9, 1.5, 1.5], atol=1e-5
            )
    finally:
        env.close()


@pytest.mark.parametrize("solver", ["mj_warp", "steel"])
def test_reconfigured_three_tick_clock(solver: str) -> None:
    """An odd tick count must preserve wrist pose ownership and the configured clock."""
    with make_vision(
        physics_backend=f"newton.{solver}:cpu",
        sim_config=BaseSimConfig(sim_freq=240, control_freq=80),
        cameras=pick_cube_cameras(70, 52),
        num_envs=2,
        render_mode="rgb_array",
    ) as view:
        for rebuild in (False, True):
            view.reset(seed=22, reconfigure=rebuild)
            assert view.env.sim_config.control_freq == 80
            assert view.env.backend.physics_backend == f"newton.{solver}"
            start = view.capture()
            assert start["wrist"].time == 0.0
            snapshot = view.capture_episode()
            for tick in (1, 2, 3):
                images, *_ = view.step(None)
                sample = view.capture()["wrist"]
                assert sample.time == pytest.approx(tick / 80)
                assert_wrist(view.env, sample)
                np.testing.assert_array_equal(
                    images["sensor_data"]["wrist"]["rgb"], sample.numpy()["rgb"]
                )
            view.render()
            view.restore_episode(snapshot)
            replay = view.capture()
            assert replay["front"].time == 0.0
            assert_same(start, replay, 0, 0)
            assert_same(start, replay, 1, 1)
