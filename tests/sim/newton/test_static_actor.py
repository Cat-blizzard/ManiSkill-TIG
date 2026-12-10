# Verifies that static Newton actors can be placed at any pose, in every world.

import math
from typing import Any, cast

import numpy as np
import pytest
import warp as wp

from mani_skill.envs.scene import ManiSkillScene
from mani_skill.sim.core.entities.actor import Actor
from mani_skill.sim.core.pose import Pose
from mani_skill.sim.newton.entities.actor import NewtonActor
from mani_skill.sim.newton.sim import NewtonSim, NewtonSimConfig

TABLE_POSITION = (0.3, -0.2, 0.4)
TABLE_YAW = math.radians(37.0)
TABLE_HALF = (0.4, 0.3, 0.02)
CUBE_HALF = 0.02
DROP = 0.001
"""Gap between the cube and the table top at the start [m]."""
SETTLE_SECONDS = 2.0


Array = np.ndarray[Any, Any]


def _numpy(value: Any) -> Array:
    """Return a Warp array as a statically typed NumPy array."""
    return cast(Array, value.numpy())


def _yaw(angle: float) -> list[float]:
    """Return the xyzw quaternion of a rotation about z."""
    return [0.0, 0.0, math.sin(0.5 * angle), math.cos(0.5 * angle)]


def _quat_angle(a: Array, b: Array) -> Array:
    """Return the rotation angle between rows of xyzw quaternions.

    The angle is taken from the relative rotation ``conj(a) * b`` with ``atan2``, which
    stays accurate for tiny angles; ``arccos`` of the dot product does not (a float32
    rounding of 1e-8 in the dot product reads as 3e-4 rad).
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    av, aw = a[..., :3], a[..., 3:]
    bv, bw = b[..., :3], b[..., 3:]
    vector = aw * bv - bw * av - np.cross(av, bv)
    scalar = np.abs(aw[..., 0] * bw[..., 0] + np.sum(av * bv, axis=-1))
    return 2.0 * np.arctan2(np.linalg.norm(vector, axis=-1), scalar)


def _quat_multiply(a: Array, b: Array) -> Array:
    """Return the Hamilton product of two xyzw quaternions."""
    av, aw = a[:3], a[3]
    bv, bw = b[:3], b[3]
    return np.array([*(aw * bv + bw * av + np.cross(av, bv)), aw * bw - av @ bv])


def _rotate(q: Array, v: Array) -> Array:
    """Rotate a vector by a unit xyzw quaternion."""
    t = 2.0 * np.cross(q[:3], v)
    return v + q[3] * t + np.cross(q[:3], t)


def _compose(a: Array, b: Array) -> Array:
    """Return the packed pose ``a * b`` in float64."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return np.array([*(a[:3] + _rotate(a[3:], b[:3])), *_quat_multiply(a[3:], b[3:])])


def _inverse(a: Array) -> Array:
    """Return the inverse of a packed pose."""
    a = np.asarray(a, dtype=np.float64)
    conjugate = np.array([-a[3], -a[4], -a[5], a[6]])
    return np.array([*(-_rotate(conjugate, a[:3])), *conjugate])


def _table_pose(position: tuple[float, float, float], yaw: float) -> Array:
    return np.array([*position, *_yaw(yaw)], dtype=np.float64)


def _cube_on_table(table: Array) -> Array:
    """Return the cube pose just above the top of a table, off its centre."""
    local = np.array(
        [0.05, -0.04, TABLE_HALF[2] + CUBE_HALF + DROP, 0.0, 0.0, 0.0, 1.0]
    )
    return _compose(table, local)


def _build_table_and_cube(
    num_envs: int, table_kind: str, device: str | None = None
) -> tuple[NewtonSim, Actor, Actor]:
    """Build a table of the given kind at the test pose with a cube above it."""
    sim = NewtonSim(
        num_envs=num_envs, cfg=NewtonSimConfig(spacing=0.0), physics_device=device
    )
    scene = ManiSkillScene(physics_sim=sim, render_sim=sim)
    table_pose = _table_pose(TABLE_POSITION, TABLE_YAW)

    builder = scene.create_actor_builder()
    builder.set_initial_pose(Pose(table_pose[:3].tolist(), table_pose[3:].tolist()))
    builder.add_box_collision(half_size=TABLE_HALF)
    builder.add_box_visual(half_size=TABLE_HALF)
    table = (
        builder.build_static("table")
        if table_kind == "static"
        else builder.build_kinematic("table")
    )

    cube_pose = _cube_on_table(table_pose)
    builder = scene.create_actor_builder()
    builder.set_initial_pose(Pose(cube_pose[:3].tolist(), cube_pose[3:].tolist()))
    builder.add_box_collision(half_size=(CUBE_HALF,) * 3)
    builder.add_box_visual(half_size=(CUBE_HALF,) * 3)
    cube = builder.build("cube")
    sim.compile_physical_scene()
    return sim, table, cube


def _settle(sim: NewtonSim, cube: Actor) -> tuple[Array, Array]:
    """Run the settling time and return the cube poses at 1 s before the end and at the end."""
    steps = int(SETTLE_SECONDS * sim.cfg.control_freq)
    midway: Array | None = None
    for step in range(steps):
        sim.control_step()
        if step == steps - sim.cfg.control_freq - 1:
            midway = cube.pose.numpy()
    assert midway is not None
    return midway, cube.pose.numpy()


def _assert_resting_on(
    table_poses: Array,
    cube: Actor,
    midway: Array,
    final: Array,
) -> None:
    """Check that every cube rests still on top of its table."""
    linear = np.linalg.norm(_numpy(cube.linear_velocity), axis=1)
    angular = np.linalg.norm(_numpy(cube.angular_velocity), axis=1)
    assert linear.max() < 1e-3, linear.max()
    assert angular.max() < 1e-2, angular.max()
    drift = np.linalg.norm(final[:, :3] - midway[:, :3], axis=1)
    assert drift.max() < 1e-4, drift.max()
    # Height of the cube centre above the table top, measured along the table normal.
    for table, pose in zip(table_poses, final):
        local = _compose(_inverse(table), pose)
        height = local[2] - TABLE_HALF[2]
        assert abs(height - CUBE_HALF) < 1e-3, height
        assert abs(local[0] - 0.05) < 1e-3 and abs(local[1] + 0.04) < 1e-3, local[:3]


def _check_static_table_matches_kinematic(num_envs: int, device: str | None) -> None:
    table_pose = _table_pose(TABLE_POSITION, TABLE_YAW)
    results: dict[str, Array] = {}
    for kind in ("static", "kinematic"):
        sim, table, cube = _build_table_and_cube(num_envs, kind, device)
        if kind == "static":
            np.testing.assert_allclose(
                table.pose.numpy(), np.tile(table_pose, (num_envs, 1)), atol=1e-6
            )
        midway, final = _settle(sim, cube)
        _assert_resting_on(np.tile(table_pose, (num_envs, 1)), cube, midway, final)
        results[kind] = final
        sim.close()
    position = np.linalg.norm(
        results["static"][:, :3] - results["kinematic"][:, :3], axis=1
    )
    angle = _quat_angle(results["static"][:, 3:], results["kinematic"][:, 3:])
    assert position.max() < 1e-5, position.max()
    assert angle.max() < 1e-4, angle.max()


def test_static_table_at_any_pose_holds_a_cube_like_a_kinematic_table() -> None:
    _check_static_table_matches_kinematic(1, None)


@pytest.mark.gpu_sim
def test_static_table_at_any_pose_holds_a_cube_like_a_kinematic_table_1024() -> None:
    if not wp.is_cuda_available():
        pytest.skip("CUDA is not available")
    _check_static_table_matches_kinematic(1024, "cuda:0")


def _per_world_table_poses(num_envs: int) -> Array:
    poses = [
        _table_pose(
            (0.1 * world - 0.3, 0.05 * world, 0.2 + 0.03 * world),
            math.radians(-60.0 + 17.0 * world),
        )
        for world in range(num_envs)
    ]
    return np.stack(poses)


def test_static_actor_pose_is_written_per_world() -> None:
    num_envs = 8
    sim, table, cube = _build_table_and_cube(num_envs, "static")
    table_poses = _per_world_table_poses(num_envs)

    table.pose = Pose.create(table_poses.astype(np.float32))
    np.testing.assert_allclose(table.pose.numpy(), table_poses, atol=1e-6)

    cube.pose = Pose.create(
        np.stack([_cube_on_table(pose) for pose in table_poses]).astype(np.float32)
    )
    midway, final = _settle(sim, cube)
    _assert_resting_on(table_poses, cube, midway, final)
    np.testing.assert_allclose(table.pose.numpy(), table_poses, atol=1e-6)


def test_static_actor_writes_only_the_selected_worlds() -> None:
    num_envs = 4
    sim, table, _ = _build_table_and_cube(num_envs, "static")
    initial = table.pose.numpy()
    moved = _table_pose((1.0, 2.0, 3.0), 0.5)

    table.set_pose(Pose.create(moved.astype(np.float32)), env_idx=[2, 0])

    expected = initial.copy()
    expected[[0, 2]] = moved
    np.testing.assert_allclose(table.pose.numpy(), expected, atol=1e-6)
    actor = cast(NewtonActor, table.physics_actor)
    shapes = _numpy(sim.model.shape_transform)[_numpy(actor._shape_indices)]
    np.testing.assert_allclose(shapes[:, 0], expected, atol=1e-6)
    with pytest.raises(ValueError, match="out of range"):
        table.set_pose(Pose.create(moved.astype(np.float32)), env_idx=[4])
    sim.close()


def _build_tilted_compound(sim: NewtonSim, kind: str, pose: Array) -> Actor:
    """Build an actor made of shapes at different local poses, at a tilted pose."""
    scene = ManiSkillScene(physics_sim=sim, render_sim=sim)
    builder = scene.create_actor_builder()
    builder.set_initial_pose(Pose(pose[:3].tolist(), pose[3:].tolist()))
    builder.add_box_collision(
        pose=Pose([0.1, 0.0, 0.05], _yaw(0.3)), half_size=(0.2, 0.1, 0.05)
    )
    builder.add_capsule_collision(
        pose=Pose([0.0, 0.2, 0.0], [0.0, 0.0, 0.70710678, 0.70710678]),
        radius=0.03,
        half_length=0.1,
    )
    builder.add_sphere_collision(pose=Pose([-0.1, -0.1, 0.1]), radius=0.04)
    builder.add_box_visual(half_size=(0.2, 0.1, 0.05))
    return (
        builder.build_static("compound")
        if kind == "static"
        else builder.build_kinematic("compound")
    )


def _shape_world_poses(sim: NewtonSim) -> Array:
    """Return the world pose of every shape of the compiled model."""
    model = sim.model
    shape_body = _numpy(model.shape_body)
    shape_transform = _numpy(model.shape_transform)
    state: Any = sim.state
    body_q = _numpy(state.body_q)
    poses: list[Array] = []
    for shape, body in enumerate(shape_body):
        local = shape_transform[shape].astype(np.float64)
        poses.append(local if body < 0 else _compose(body_q[body], local))
    return np.stack(poses)


def test_static_actor_pose_reads_back_and_places_every_shape() -> None:
    num_envs = 3
    # Tilted: rotated about a skew axis.
    axis = np.array([1.0, -2.0, 0.5]) / np.linalg.norm([1.0, -2.0, 0.5])
    angle = 0.7
    pose = np.array(
        [0.25, -0.4, 0.9, *(axis * math.sin(0.5 * angle)), math.cos(0.5 * angle)]
    )
    world_poses: dict[str, Array] = {}
    for kind in ("static", "kinematic"):
        sim = NewtonSim(num_envs=num_envs, cfg=NewtonSimConfig(spacing=0.0))
        actor = _build_tilted_compound(sim, kind, pose)
        sim.compile_physical_scene()
        np.testing.assert_allclose(
            actor.pose.numpy(), np.tile(pose, (num_envs, 1)), atol=1e-6
        )
        world_poses[kind] = _shape_world_poses(sim)
        if kind == "static":
            np.testing.assert_array_equal(
                _numpy(actor.linear_velocity), np.zeros((num_envs, 3))
            )
            np.testing.assert_array_equal(
                _numpy(actor.angular_velocity), np.zeros((num_envs, 3))
            )
            with pytest.raises(TypeError, match="static"):
                actor.linear_velocity = wp.array(
                    np.zeros((1, 3), np.float32), dtype=wp.vec3f
                )
            with pytest.raises(TypeError, match="static"):
                actor.angular_velocity = wp.array(
                    np.zeros((1, 3), np.float32), dtype=wp.vec3f
                )
        sim.close()
    static, kinematic = world_poses["static"], world_poses["kinematic"]
    assert static.shape == kinematic.shape == (num_envs * 4, 7)
    np.testing.assert_allclose(static[:, :3], kinematic[:, :3], atol=1e-6)
    assert _quat_angle(static[:, 3:], kinematic[:, 3:]).max() < 1e-6


def test_shared_static_actor_has_one_global_copy() -> None:
    num_envs = 3
    sim = NewtonSim(num_envs=num_envs, cfg=NewtonSimConfig(spacing=0.0))
    scene = ManiSkillScene(physics_sim=sim, render_sim=sim)
    builder = scene.create_actor_builder()
    builder.set_initial_pose(Pose([0.0, 0.0, -0.1]))
    builder.add_plane_collision()
    builder.add_plane_visual()
    ground = builder.build_shared_static("ground")
    sim.compile_physical_scene()

    np.testing.assert_allclose(
        ground.pose.numpy(), [[0.0, 0.0, -0.1, 0.0, 0.0, 0.0, 1.0]]
    )
    actor = cast(NewtonActor, ground.physics_actor)
    indices = _numpy(actor._shape_indices)
    assert indices.shape == (1, 2)
    np.testing.assert_array_equal(_numpy(sim.model.shape_world)[indices], [[-1, -1]])
    np.testing.assert_allclose(
        _numpy(sim.model.shape_transform)[indices[0], 2], [-0.1, -0.1], atol=1e-7
    )
    ground.pose = Pose([0.0, 0.0, -0.2])
    np.testing.assert_allclose(
        _numpy(sim.model.shape_transform)[indices[0], 2], [-0.2, -0.2], atol=1e-7
    )
    sim.close()


@pytest.mark.parametrize("owner", [0, 1])
@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu_sim)]
)
def test_restricted_table_only_holds_the_cube_in_its_world(
    owner: int, device: str
) -> None:
    if device == "cuda:0" and not wp.is_cuda_available():
        pytest.skip("CUDA is not available")
    sim = NewtonSim(num_envs=2, physics_device=device)
    scene = ManiSkillScene(physics_sim=sim, render_sim=sim)
    table = scene.create_actor_builder()
    table.set_scene_idxs([owner])
    table.add_box_collision(half_size=(1.0, 1.0, 0.02))
    table.add_box_visual(half_size=(1.0, 1.0, 0.02))
    support = table.build_static("table")
    cube = scene.create_actor_builder()
    cube.set_initial_pose(Pose((0.0, 0.0, 0.12)))
    cube.add_box_collision(half_size=(0.02, 0.02, 0.02))
    falling = cube.build("cube")
    sim.compile_physical_scene()
    support.set_pose(Pose((0.0, 0.0, 0.01)), env_idx=[owner])
    assert len(support.pose) == 1
    with pytest.raises(ValueError, match="absent in world"):
        support.set_pose(Pose(), env_idx=[1 - owner])
    for _ in range(30):
        sim.control_step()
    heights = falling.pose.numpy()[:, 2]
    assert heights[owner] == pytest.approx(0.05, abs=0.003)
    assert heights[1 - owner] < -0.5
    sim.close()


def test_empty_static_actor_retains_per_world_pose() -> None:
    sim = NewtonSim(num_envs=2)
    scene = ManiSkillScene(physics_sim=sim, render_sim=sim)
    marker = scene.create_actor_builder().build_static("target")
    sim.compile_physical_scene()
    marker.set_pose(Pose((3.0, 2.0, 1.0)), env_idx=[1])
    np.testing.assert_array_equal(marker.pose.numpy()[:, :3], [[0, 0, 0], [3, 2, 1]])
    sim.close()
