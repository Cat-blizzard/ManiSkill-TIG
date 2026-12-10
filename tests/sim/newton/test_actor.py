# Verifies Newton actor compilation and batched rigid-body state access.

from pathlib import Path
from typing import Any, cast

import newton
import numpy as np
import pytest
import trimesh
import warp as wp

from mani_skill.envs.scene import ManiSkillScene
from mani_skill.sim.core.builders.records import (
    MeshData,
    NonconvexMeshCollisionRecord,
    VisualMaterialRecord,
)
from mani_skill.sim.core.entities.actor import Actor
from mani_skill.sim.core.pose import Pose
from mani_skill.sim.newton.builders.actor import _load_mesh
from mani_skill.sim.newton.entities.actor import NewtonActor
from mani_skill.sim.newton.sim import NewtonSim, NewtonSimConfig


def _warp_to_numpy(value: wp.array[Any] | None) -> np.ndarray[Any, Any]:
    """Return a Warp array as a statically typed NumPy array."""
    assert value is not None
    return cast(np.ndarray[Any, Any], value.numpy())


def _add_box(
    scene: ManiSkillScene,
    name: str,
    position: list[float],
    scene_idxs: list[int] | None = None,
) -> Actor:
    """Build one box actor in a scene for a test.

    Args:
        scene: Scene that receives the actor.
        name: Actor name.
        position: Initial actor position.
        scene_idxs: Optional parallel scene IDs in which to create the actor.

    Returns:
        The backend-neutral box actor.
    """
    builder = scene.create_actor_builder()
    if scene_idxs is not None:
        builder.set_scene_idxs(scene_idxs)
    builder.set_initial_pose(Pose(position))
    builder.add_box_collision(half_size=(0.5, 0.5, 0.5))
    builder.add_box_visual(half_size=(0.5, 0.5, 0.5))
    return builder.build(name)


def test_actor_builder_reuses_shared_backend_actor() -> None:
    sim = NewtonSim()
    scene = ManiSkillScene(physics_sim=sim, render_sim=sim)

    actor = _add_box(scene, "box", [0.0, 0.0, 0.0])

    assert isinstance(actor.physics_actor, NewtonActor)
    assert actor.render_actor is actor.physics_actor
    assert actor.physics_sim is sim
    assert actor.render_sim is sim
    assert len(sim.scene_mb.body_q) == 1
    assert len(sim.scene_mb.shape_body) == 0
    assert len(cast(NewtonActor, actor.physics_actor).mb.shape_body) == 2
    assert sim.actors == {"box": actor.physics_actor}


def test_actor_builder_splits_physics_and_render_backends() -> None:
    physics_sim = NewtonSim()
    render_sim = NewtonSim()
    scene = ManiSkillScene(physics_sim=physics_sim, render_sim=render_sim)

    actor = _add_box(scene, "box", [0.0, 0.0, 0.0])

    assert actor.physics_actor is not actor.render_actor
    assert len(cast(NewtonActor, actor.physics_actor).mb.shape_body) == 1
    assert len(cast(NewtonActor, actor.render_actor).mb.shape_body) == 1
    assert physics_sim.actors == {"box": actor.physics_actor}
    assert render_sim.actors == {"box": actor.render_actor}


def test_newton_compiles_primitive_collision_and_visual_records() -> None:
    sim = NewtonSim()
    scene = ManiSkillScene(physics_sim=sim, render_sim=sim)
    builder = scene.create_actor_builder()
    builder.add_plane_collision()
    builder.add_box_collision()
    builder.add_capsule_collision()
    builder.add_cylinder_collision()
    builder.add_sphere_collision()
    builder.add_plane_visual()
    builder.add_box_visual()
    builder.add_capsule_visual()
    builder.add_cylinder_visual()
    builder.add_sphere_visual()

    builder.build_static("primitives")
    sim.compile_physical_scene()

    assert sim.model.body_count == 1
    assert sim.model.shape_count == 10


def test_newton_shows_the_colour_of_a_visual_material() -> None:
    sim = NewtonSim()
    scene = ManiSkillScene(physics_sim=sim, render_sim=sim)
    builder = scene.create_actor_builder()
    red = VisualMaterialRecord(base_color=(1.0, 0.0, 0.0, 0.5))
    builder.add_box_visual(material=red, name="red")
    builder.add_sphere_visual(material=object(), name="native")
    builder.build_static("painted")
    sim.compile_physical_scene()

    colours = _warp_to_numpy(sim.model.shape_color)
    labels = [label.rsplit("/", 1)[-1] for label in sim.model.shape_label]
    np.testing.assert_array_equal(colours[labels.index("red")], [1.0, 0.0, 0.0])
    # A material Newton does not understand leaves the palette colour.
    assert not np.array_equal(colours[labels.index("native")], [1.0, 0.0, 0.0])


def test_newton_compiles_mesh_collision_and_visual_records(tmp_path: Path) -> None:
    mesh_path = tmp_path / "box.obj"
    trimesh.creation.box().export(mesh_path)  # pyright: ignore[reportUnknownMemberType]
    sim = NewtonSim()
    scene = ManiSkillScene(physics_sim=sim, render_sim=sim)
    builder = scene.create_actor_builder()
    builder.add_convex_collision_from_file(str(mesh_path))
    builder.add_multiple_convex_collisions_from_file(str(mesh_path))
    builder.add_nonconvex_collision_from_file(str(mesh_path))
    builder.add_visual_from_file(str(mesh_path))

    builder.build_static("meshes")
    sim.compile_physical_scene()

    assert sim.model.body_count == 1
    assert sim.model.shape_count == 4


def test_newton_inline_meshes_match_the_same_mesh_from_a_file(tmp_path: Path) -> None:
    box = trimesh.creation.box(extents=(0.2, 0.4, 0.6))
    mesh_path = tmp_path / "box.obj"
    box.export(mesh_path)  # pyright: ignore[reportUnknownMemberType]
    data = MeshData(vertices=box.vertices, faces=box.faces)
    sim = NewtonSim()
    scene = ManiSkillScene(physics_sim=sim, render_sim=sim)
    builder = scene.create_actor_builder()
    builder.add_convex_collision_from_file(str(mesh_path))
    builder.add_visual_from_file(str(mesh_path))
    builder.build("file_convex")
    builder = scene.create_actor_builder()
    builder.add_convex_collision_from_mesh(data)
    builder.add_visual_from_mesh(data)
    builder.build("inline_convex")
    builder = scene.create_actor_builder()
    builder.collision_records.append(NonconvexMeshCollisionRecord(mesh=data))
    builder.build("inline_nonconvex")
    sim.compile_physical_scene()

    assert sim.model.shape_count == 5
    labels = list(sim.model.body_label)
    mass = _warp_to_numpy(sim.model.body_mass)
    inertia = _warp_to_numpy(sim.model.body_inertia)
    file_body = labels.index("file_convex")
    assert mass[file_body] == pytest.approx(1000.0 * 0.2 * 0.4 * 0.6, rel=1e-6)
    for name in ("inline_convex", "inline_nonconvex"):
        body = labels.index(name)
        assert mass[body] == pytest.approx(mass[file_body], rel=1e-6)
        np.testing.assert_allclose(
            inertia[body], inertia[file_body], rtol=1e-5, atol=1e-9
        )


def test_newton_compiles_ellipsoids_with_their_exact_mass() -> None:
    radii = (0.1, 0.2, 0.3)
    sim = NewtonSim()
    scene = ManiSkillScene(physics_sim=sim, render_sim=sim)
    builder = scene.create_actor_builder()
    builder.add_ellipsoid_collision(radii=radii, density=500.0)
    builder.build("ellipsoid")
    sim.compile_physical_scene()

    shape_type = _warp_to_numpy(sim.model.shape_type)
    assert list(shape_type) == [int(newton.GeoType.ELLIPSOID)]
    np.testing.assert_allclose(
        _warp_to_numpy(sim.model.shape_scale)[0], radii, rtol=1e-7
    )
    body = list(sim.model.body_label).index("ellipsoid")
    a, b, c = radii
    mass = 500.0 * 4.0 / 3.0 * np.pi * a * b * c
    assert _warp_to_numpy(sim.model.body_mass)[body] == pytest.approx(mass, rel=1e-6)
    np.testing.assert_allclose(
        np.diag(_warp_to_numpy(sim.model.body_inertia)[body]),
        mass / 5.0 * np.array([b * b + c * c, a * a + c * c, a * a + b * b]),
        rtol=1e-5,
    )


def test_newton_aligns_capsules_and_cylinders_with_the_record_x_axis() -> None:
    sim = NewtonSim()
    scene = ManiSkillScene(physics_sim=sim, render_sim=sim)
    builder = scene.create_actor_builder()
    builder.add_capsule_collision(radius=0.1, half_length=0.5)
    builder.add_cylinder_collision(
        pose=Pose([1.0, 0.0, 0.0], [0.0, 0.0, 0.70710678, 0.70710678]),
        radius=0.1,
        half_length=0.5,
    )
    builder.add_capsule_visual(radius=0.1, half_length=0.5)
    builder.add_cylinder_visual(radius=0.1, half_length=0.5)
    actor = builder.build("rods")
    sim.compile_physical_scene()

    shapes = cast(NewtonActor, actor.physics_actor).mb.shape_transform
    assert len(shapes) == 4
    expected_axes = [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0), (1.0, 0.0, 0.0)]
    for transform, expected in zip(shapes, expected_axes):
        axis = wp.quat_rotate(
            wp.transform_get_rotation(transform), wp.vec3(0.0, 0.0, 1.0)
        )
        np.testing.assert_allclose(np.array(axis), expected, atol=1e-6)
    np.testing.assert_allclose(
        np.array(wp.transform_get_translation(shapes[1])), [1.0, 0.0, 0.0], atol=1e-7
    )

    sim.close()


def test_newton_mesh_loading_keeps_the_file_normals(tmp_path: Path) -> None:
    box = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    up = np.tile([0.0, 0.0, 1.0], (len(box.vertices), 1))
    box = trimesh.Trimesh(box.vertices, box.faces, vertex_normals=up, process=False)
    scene = trimesh.Scene()
    scene.add_geometry(
        box, transform=trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0])
    )
    scene.add_geometry(box.copy(include_cache=True))
    path = tmp_path / "boxes.glb"
    scene.export(path)

    mesh = _load_mesh(str(path), compute_inertia=False)
    normals = np.asarray(mesh.normals)
    count = len(box.vertices)
    assert normals.shape == (2 * count, 3)
    # The rotated piece's +z normals turn into -y; the other piece keeps +z.
    minus_y = np.all(np.abs(normals - [0.0, -1.0, 0.0]) < 1e-6, axis=1)
    plus_z = np.all(np.abs(normals - [0.0, 0.0, 1.0]) < 1e-6, axis=1)
    assert minus_y.sum() == count
    assert plus_z.sum() == count


def test_newton_actor_batched_state_round_trip() -> None:
    sim = NewtonSim(num_envs=2, cfg=NewtonSimConfig(spacing=0.0))
    scene = ManiSkillScene(physics_sim=sim, render_sim=sim)
    first = _add_box(scene, "first", [1.0, 2.0, 3.0])
    second = _add_box(scene, "second", [4.0, 5.0, 6.0])

    sim.compile_physical_scene()

    np.testing.assert_array_equal(
        _warp_to_numpy(cast(NewtonActor, first.physics_actor)._body_indices),
        [1, 4],
    )
    np.testing.assert_array_equal(
        _warp_to_numpy(cast(NewtonActor, second.physics_actor)._body_indices),
        [2, 5],
    )
    np.testing.assert_allclose(
        first.pose.numpy(),
        [[1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0]] * 2,
    )

    first.pose = Pose([[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]], device="cpu")
    first.linear_velocity = wp.array(
        [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
        dtype=wp.vec3,
        device="cpu",
    )
    first.angular_velocity = wp.array(
        [[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]],
        dtype=wp.vec3,
        device="cpu",
    )

    np.testing.assert_allclose(
        first.pose.numpy(),
        [
            [7.0, 8.0, 9.0, 0.0, 0.0, 0.0, 1.0],
            [10.0, 11.0, 12.0, 0.0, 0.0, 0.0, 1.0],
        ],
    )
    np.testing.assert_allclose(
        _warp_to_numpy(first.linear_velocity),
        [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
    )
    np.testing.assert_allclose(
        _warp_to_numpy(first.angular_velocity),
        [[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]],
    )


@pytest.mark.xfail(
    raises=NotImplementedError,
    strict=True,
    reason="Different objects in different environments (heterogeneous worlds) are "
    "not implemented yet; planned for milestone M6.",
)
def test_newton_actor_replication_respects_scene_idxs() -> None:
    sim = NewtonSim(num_envs=3, cfg=NewtonSimConfig(spacing=0.0))
    sim.physics_device = None
    scene = ManiSkillScene(physics_sim=sim, render_sim=sim)
    all_scenes = _add_box(scene, "all", [1.0, 2.0, 3.0])
    selected_scenes = _add_box(
        scene,
        "selected",
        [4.0, 5.0, 6.0],
        scene_idxs=[2, 0],
    )

    sim.compile_render_scene()

    assert sim.model.body_count == 8
    assert selected_scenes.scene_idxs == [2, 0]
    np.testing.assert_array_equal(
        _warp_to_numpy(cast(NewtonActor, all_scenes.physics_actor)._body_indices),
        [1, 4, 6],
    )
    np.testing.assert_array_equal(
        _warp_to_numpy(cast(NewtonActor, selected_scenes.physics_actor)._body_indices),
        [7, 2],
    )
    np.testing.assert_allclose(
        selected_scenes.pose.numpy(),
        [[4.0, 5.0, 6.0, 0.0, 0.0, 0.0, 1.0]] * 2,
    )


def test_newton_actor_broadcasts_single_pose_and_velocity() -> None:
    sim = NewtonSim(num_envs=3, cfg=NewtonSimConfig(spacing=0.0))
    scene = ManiSkillScene(physics_sim=sim, render_sim=sim)
    box = _add_box(scene, "box", [1.0, 2.0, 3.0])
    other = _add_box(scene, "other", [4.0, 5.0, 6.0])
    sim.compile_physical_scene()

    box.pose = Pose([0.5, 0.25, 0.75])
    box.linear_velocity = wp.array([[1.0, 2.0, 3.0]], dtype=wp.vec3, device="cpu")

    np.testing.assert_allclose(
        box.pose.numpy(), [[0.5, 0.25, 0.75, 0.0, 0.0, 0.0, 1.0]] * 3
    )
    np.testing.assert_allclose(
        _warp_to_numpy(box.linear_velocity), [[1.0, 2.0, 3.0]] * 3
    )
    # Writing one actor must not touch the other actor's bodies.
    np.testing.assert_allclose(
        other.pose.numpy(), [[4.0, 5.0, 6.0, 0.0, 0.0, 0.0, 1.0]] * 3
    )


def test_newton_actor_rejects_wrong_batch_size() -> None:
    sim = NewtonSim(num_envs=3, cfg=NewtonSimConfig(spacing=0.0))
    scene = ManiSkillScene(physics_sim=sim, render_sim=sim)
    box = _add_box(scene, "box", [1.0, 2.0, 3.0])
    sim.compile_physical_scene()

    with pytest.raises(ValueError, match="expected 1 or 3"):
        box.pose = Pose([[0.0, 0.0, 1.0], [0.0, 0.0, 2.0]])


def test_scene_close_closes_shared_backend_once() -> None:
    sim = NewtonSim(num_envs=1, cfg=NewtonSimConfig(spacing=0.0))
    scene = ManiSkillScene(physics_sim=sim, render_sim=sim)
    _add_box(scene, "box", [0.0, 0.0, 1.0])
    sim.compile_physical_scene()

    scene.close()


@pytest.mark.gpu_sim
def test_newton_actor_accepts_cpu_pose_on_cuda_sim() -> None:
    if not wp.is_cuda_available():
        pytest.skip("CUDA is not available")
    sim = NewtonSim(
        num_envs=2, cfg=NewtonSimConfig(spacing=0.0), physics_device="cuda:0"
    )
    scene = ManiSkillScene(physics_sim=sim, render_sim=sim)
    box = _add_box(scene, "box", [1.0, 2.0, 3.0])
    sim.compile_physical_scene()

    box.pose = Pose([0.0, 0.0, 4.0], device="cpu")

    np.testing.assert_allclose(
        box.pose.numpy(), [[0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 1.0]] * 2
    )


def test_actor_names_and_registration_lifetime() -> None:
    sim = NewtonSim()
    scene = ManiSkillScene(physics_sim=sim, render_sim=sim)
    first = _add_box(scene, "box", [0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="already exists"):
        _add_box(scene, "box", [0.0, 0.0, 2.0])
    sim.compile_physical_scene()
    with pytest.raises(RuntimeError, match="after the scene is compiled"):
        _add_box(scene, "late", [0.0, 0.0, 1.0])
    assert first.pose.numpy()[0, 2] == 0.0
    sim.close()


@pytest.mark.parametrize(
    ("sim_freq", "control_freq"), [(100, 60), (60, 120), (0, 60), (240, 0)]
)
def test_reject_invalid_control_interval(sim_freq: int, control_freq: int) -> None:
    with pytest.raises(ValueError, match="integer multiple"):
        NewtonSimConfig(sim_freq=sim_freq, control_freq=control_freq)


def test_explicit_actor_mass_frame_overrides_shape_density_per_world() -> None:
    sim = NewtonSim(num_envs=2)
    scene = ManiSkillScene(physics_sim=sim, render_sim=sim)
    builder = scene.create_actor_builder()
    builder.add_box_collision(half_size=(0.05, 0.05, 0.05))
    # A 90-degree turn about z exchanges the x and y principal moments.
    builder.set_mass_and_inertia(
        7.0, Pose((0.01, 0.0, 0.0), q=(0.0, 0.0, 2**-0.5, 2**-0.5)), (0.02, 0.03, 0.04)
    )
    cube = builder.build("load")
    sim.compile_physical_scene()
    actor = cast(NewtonActor, cube.physics_actor)
    bodies = _warp_to_numpy(actor._body_indices)
    np.testing.assert_allclose(_warp_to_numpy(sim.model.body_mass)[bodies], [7.0, 7.0])
    np.testing.assert_allclose(
        _warp_to_numpy(sim.model.body_com)[bodies], [[0.01, 0, 0], [0.01, 0, 0]]
    )
    expected = np.tile(np.diag([0.03, 0.02, 0.04]), (2, 1, 1))
    np.testing.assert_allclose(
        _warp_to_numpy(sim.model.body_inertia)[bodies], expected, atol=1e-7
    )
    sim.close()


def test_reused_static_builder_keeps_each_actors_initial_pose() -> None:
    sim = NewtonSim()
    scene = ManiSkillScene(physics_sim=sim, render_sim=sim)
    builder = scene.create_actor_builder().set_name("first")
    builder.add_box_collision(half_size=(0.02,) * 3)
    first = builder.set_initial_pose(Pose((1, 0, 0))).build_static()
    second = builder.set_initial_pose(Pose((2, 0, 0))).build_static("second")
    sim.compile_physical_scene()
    assert first.name == "first"
    np.testing.assert_array_equal(first.pose.numpy()[0, :3], [1, 0, 0])
    np.testing.assert_array_equal(second.pose.numpy()[0, :3], [2, 0, 0])
    sim.close()


def test_render_build_failure_leaves_no_unbound_physics_actor() -> None:
    physics_sim = NewtonSim()
    render_sim = NewtonSim()
    scene = ManiSkillScene(physics_sim=physics_sim, render_sim=render_sim)
    render_sim.compile_render_scene()
    with pytest.raises(RuntimeError, match="compiled"):
        scene.create_actor_builder().build_static("table")
    assert "table" not in physics_sim.actors
    physics_sim.close()
    render_sim.close()
