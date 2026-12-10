# Reference 1 of the USD import (design section 5): synthetic stages written with
# OpenUSD, one or more per feature, whose expected records are computed in float64 from
# the values written into the file.

import logging
import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import pytest
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade
from scipy.spatial.transform import Rotation
from usd_stages import (
    BOOL,
    DOUBLE,
    DOUBLES,
    FLOAT,
    INT,
    TOKEN,
    StageWriter,
    axis_angle,
)

from benchmarks.common.records_io import from_json, to_json
from mani_skill.envs.scene import ManiSkillScene
from mani_skill.sim.core.builders.actor import ActorBuilder
from mani_skill.sim.core.builders.articulation import ArticulationBuilder, LinkBuilder
from mani_skill.sim.core.builders.records import (
    BoxCollisionRecord,
    BoxVisualRecord,
    CapsuleCollisionRecord,
    ContinuousJointRecord,
    ConvexMeshCollisionRecord,
    CylinderCollisionRecord,
    EllipsoidCollisionRecord,
    FixedJointRecord,
    JointLimitResponse,
    MeshVisualRecord,
    MultiAxisJointRecord,
    NonconvexMeshCollisionRecord,
    PhysicalMaterialRecord,
    PlaneCollisionRecord,
    PoseRecord,
    PrismaticJointRecord,
    RevoluteJointRecord,
    SphereCollisionRecord,
    SphereVisualRecord,
    UndefinedJointRecord,
)
from mani_skill.sim.core.loaders.mjcf import INTERMEDIATE_MASS_FRACTION
from mani_skill.sim.core.loaders.usd import CONE_SEGMENTS, ParsedUSDData, USDLoader
from mani_skill.sim.newton.sim import NewtonSim, NewtonSimConfig


def f32(*values: float) -> np.ndarray:
    """Values as USD stores them in single precision, in float64."""
    return np.asarray(values, dtype=np.float32).astype(np.float64)


RTOL = 1e-12
"""Relative tolerance of values computed from the file (design 5, reference 1)."""
ATOL = 1e-12
"""Absolute tolerance [m, rad] of poses composed in float64."""
MESH_RTOL = 1e-9
"""Relative tolerance of masses computed by trimesh from meshes."""
TETRA = [(0.0, 0.0, 0.0), (0.3, 0.0, 0.0), (0.0, 0.2, 0.0), (0.0, 0.0, 0.1)]
TETRA_FACES = [0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3]

Frame = tuple[np.ndarray, Rotation]


def _parse(path: str, **settings: Any) -> ParsedUSDData:
    loader = USDLoader()
    for key, value in settings.items():
        setattr(loader, key, value)
    return loader.parse(path)


def _frame(record: PoseRecord) -> Frame:
    return np.asarray(record.position, dtype=np.float64), Rotation.from_quat(
        record.orientation
    )


def _mul(a: Frame, b: Frame) -> Frame:
    return a[0] + a[1].apply(b[0]), a[1] * b[1]


def _inv(a: Frame) -> Frame:
    rotation = a[1].inv()
    return -rotation.apply(a[0]), rotation


def _gf(quaternion: Any) -> Rotation:
    """A Gf quaternion (w, x, y, z) as a scipy rotation."""
    imaginary = quaternion.GetImaginary()
    return Rotation.from_quat([*imaginary, quaternion.GetReal()])


def _close(a: Frame, b: Frame, atol: float = ATOL) -> None:
    np.testing.assert_allclose(a[0], b[0], rtol=0.0, atol=atol)
    assert (a[1].inv() * b[1]).magnitude() <= atol


def _motion(link: LinkBuilder, q: dict[str, float]) -> Frame:
    record = link.joint_record
    if isinstance(record, MultiAxisJointRecord):
        translation = np.zeros(3)
        rotation = Rotation.identity()
        for axis in record.axes:
            value = q.get(axis.name, 0.0)
            if axis.kind == "prismatic":
                translation += np.asarray(axis.axis) * value
            else:
                rotation = rotation * Rotation.from_rotvec(
                    np.asarray(axis.axis) * value
                )
        return translation, rotation
    value = q.get(record.name, 0.0)
    if isinstance(record, PrismaticJointRecord):
        return np.array([value, 0.0, 0.0]), Rotation.identity()
    if isinstance(record, (RevoluteJointRecord, ContinuousJointRecord)):
        return np.zeros(3), Rotation.from_rotvec([value, 0.0, 0.0])
    return np.zeros(3), Rotation.identity()


def _link_poses(builder: ArticulationBuilder, q: dict[str, float]) -> dict[str, Frame]:
    """World pose of every link for the joint positions ``q``."""
    poses: list[Frame] = []
    for link in builder.link_builders:
        record = link.joint_record
        if link.parent is None:
            poses.append(_frame(builder.initial_pose))
            continue
        parent = poses[link.parent.index]
        poses.append(
            _mul(
                _mul(_mul(parent, _frame(record.pose_in_parent)), _motion(link, q)),
                _inv(_frame(record.pose_in_child)),
            )
        )
    return {link.link_name: pose for link, pose in zip(builder.link_builders, poses)}


def _link(builder: ArticulationBuilder, name: str) -> LinkBuilder:
    return next(link for link in builder.link_builders if link.link_name == name)


def _actor(parsed: ParsedUSDData, name: str) -> ActorBuilder:
    for key in (
        "actor_builders",
        "static_actor_builders",
        "kinematic_actor_builders",
    ):
        for builder in parsed[key]:  # type: ignore[literal-required]
            if builder.name == name:
                return builder
    raise KeyError(name)


def _world_frame(prim: Usd.Prim) -> Frame:
    """World frame of a prim without scale, from the file, in float64."""
    matrix = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0)).T
    linear = matrix[:3, :3]
    scale = np.linalg.norm(linear, axis=0)
    rotation = linear / scale
    if np.linalg.det(rotation) < 0:
        rotation[:, 2] *= -1
    return matrix[:3, 3].copy(), Rotation.from_matrix(rotation)


# ---------------------------------------------------------------------------- #
# Units, up axis and scale
# ---------------------------------------------------------------------------- #
def test_units_convert_lengths_masses_limits_and_drives(tmp_path: Path) -> None:
    mpu, kpu = 0.01, 0.001  # centimeters and grams
    w = StageWriter(
        tmp_path / "units.usda", meters_per_unit=mpu, kilograms_per_unit=kpu
    )
    w.body("/World/base", translate=(100.0, 0.0, 0.0), articulation_root=True)
    w.cube("/World/base/box", 4.0, translate=(10.0, 0.0, 0.0))
    w.mesh("/World/base/tetra", TETRA, [3] * 4, TETRA_FACES, approximation="convexHull")
    w.joint("Fixed", "/World/anchor", None, "/World/base", pos0=(100.0, 0.0, 0.0))
    w.body("/World/slider", translate=(100.0, 0.0, 50.0), density=2.0)
    w.cube("/World/slider/box", 4.0)
    slide = w.joint(
        "Prismatic", "/World/slide", "/World/base", "/World/slider", axis="X",
        pos0=(0.0, 0.0, 50.0), lower=-50.0, upper=50.0,
    )  # fmt: skip
    w.drive(slide, "linear", stiffness=2.0, damping=3.0, max_force=4.0)
    w.attr(slide, "newton:armature", 500.0, FLOAT)
    parsed = _parse(w.save())
    builder = parsed["articulation_builders"][0]
    base = _link(builder, "base")
    _close(
        _frame(builder.initial_pose), (np.array([1.0, 0.0, 0.0]), Rotation.identity())
    )
    box = base.collision_records[0]
    assert isinstance(box, BoxCollisionRecord)
    np.testing.assert_allclose(box.half_size, [0.02] * 3, rtol=RTOL)
    np.testing.assert_allclose(box.pose.position, [0.1, 0.0, 0.0], rtol=RTOL)
    tetra = base.collision_records[1]
    assert isinstance(tetra, ConvexMeshCollisionRecord) and tetra.mesh is not None
    np.testing.assert_allclose(
        tetra.mesh.vertices, f32(*np.ravel(TETRA)).reshape(-1, 3) * mpu, rtol=RTOL
    )
    record = _link(builder, "slider").joint_record
    assert isinstance(record, PrismaticJointRecord)
    assert record.armature == pytest.approx(500.0 * kpu)
    np.testing.assert_allclose(record.limits, [-0.5, 0.5], rtol=RTOL)
    assert record.drive is not None and record.drive.mode == "position"
    # Force unit g·cm/s² = 1e-5 N, per cm: g/s² = kpu.
    assert record.drive.stiffness == pytest.approx(2.0 * kpu, rel=RTOL)
    assert record.drive.damping == pytest.approx(3.0 * kpu, rel=RTOL)
    assert record.drive.force_limit == pytest.approx(4.0 * kpu * mpu, rel=RTOL)
    mass = _link(builder, "slider").mass_properties
    assert mass is not None
    side = 4.0 * mpu
    expected = 2.0 * kpu / mpu**3 * side**3
    assert mass.mass == pytest.approx(expected, rel=RTOL)
    np.testing.assert_allclose(mass.inertia, [expected * side**2 / 6.0] * 3, rtol=RTOL)
    base_mass = base.mass_properties
    assert base_mass is not None
    tetra_volume = float(np.prod(f32(0.3, 0.2, 0.1))) / 6.0 * mpu**3
    assert base_mass.mass == pytest.approx(
        1000.0 * (side**3 + tetra_volume), rel=MESH_RTOL
    )


@pytest.mark.parametrize(
    ("mpu", "kpu"), [(1.0, 1.0), (0.01, 0.001)], ids=["meters-kg", "centimeters-g"]
)
def test_prismatic_armature_acceleration_is_unit_invariant(
    tmp_path: Path, mpu: float, kpu: float
) -> None:
    mass, armature, force = 1.5, 0.5, 6.0  # kg, kg, N
    w = StageWriter(
        tmp_path / "slider.usda", meters_per_unit=mpu, kilograms_per_unit=kpu
    )
    w.body("/World/base", articulation_root=True)
    w.cube("/World/base/box", 0.1 / mpu, translate=(-0.2 / mpu, 0.0, 0.0))
    w.joint("Fixed", "/World/anchor", None, "/World/base")
    w.body("/World/slider", mass=mass / kpu)
    w.cube("/World/slider/box", 0.1 / mpu)
    slide = w.joint(
        "Prismatic", "/World/slide", "/World/base", "/World/slider", axis="X"
    )
    w.attr(slide, "newton:armature", armature / kpu, FLOAT)

    frequency = 240
    sim = NewtonSim(
        cfg=NewtonSimConfig(sim_freq=frequency, control_freq=frequency),
        physics_device="cpu",
    )
    try:
        scene = ManiSkillScene(physics_sim=sim, render_sim=sim)
        slider = scene.create_usd_loader().load(w.save())
        sim.compile_physical_scene()
        solver: Any = sim._solver  # pyright: ignore[reportPrivateUsage]
        assert solver.mjw_model.dof_armature.numpy().item() == pytest.approx(armature)
        initial_velocity = slider.get_qvel().numpy().item()
        slider.set_qf(np.array([[force]], dtype=np.float32))
        sim.control_step()
        acceleration = (slider.get_qvel().numpy().item() - initial_velocity) * frequency
        assert acceleration == pytest.approx(force / (mass + armature), rel=1e-5)
    finally:
        sim.close()


def test_unauthored_meters_per_unit_reads_meters_and_warns_once(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    w = StageWriter(tmp_path / "plain.usda", meters_per_unit=None)
    w.cube("/World/a", 2.0)
    w.cube("/World/b", 2.0)
    with caplog.at_level(logging.WARNING):
        parsed = _parse(w.save())
    assert caplog.text.count("does not set metersPerUnit") == 1
    record = parsed["static_actor_builders"][0].collision_records[0]
    assert isinstance(record, BoxCollisionRecord) and record.half_size == (
        1.0,
        1.0,
        1.0,
    )


def _two_link_robot(path: Path, up: str) -> str:
    """A floating two-link articulation plus a cart on a rail; the Y-up file holds the
    same robot below a ``/World`` rotated by -90° about x."""
    w = StageWriter(
        path, up=up, world_orient=axis_angle((1, 0, 0), -90.0) if up == "Y" else None
    )
    w.body("/World/a", translate=(0.1, 0.2, 1.0), articulation_root=True)
    w.cube("/World/a/box", 0.2)
    w.body("/World/b", translate=(0.1, 0.2, 1.5), orient=axis_angle((1, 1, 0), 30.0))
    w.sphere("/World/b/ball", 0.1)
    w.joint(
        "Revolute", "/World/hinge", "/World/a", "/World/b", axis="Y",
        pos0=(0.0, 0.0, 0.5), rot1=Gf.Quatf(axis_angle((1, 1, 0), -30.0)),
    )  # fmt: skip
    w.body("/World/cart", translate=(1.0, 2.0, 3.0))
    w.cube("/World/cart/box", 0.2)
    w.joint(
        "Prismatic",
        "/World/rail",
        "/World",
        "/World/cart",
        axis="X",
        pos0=(1.0, 2.0, 3.0),
    )
    return w.save()


def test_y_up_stages_give_the_same_world_poses(tmp_path: Path) -> None:
    z_up = _parse(_two_link_robot(tmp_path / "z.usda", "Z"))
    y_up = _parse(_two_link_robot(tmp_path / "y.usda", "Y"))
    rng = np.random.default_rng(0)
    for z_builder, y_builder in zip(
        z_up["articulation_builders"], y_up["articulation_builders"], strict=True
    ):
        assert z_builder.movable_joint_names == y_builder.movable_joint_names
        for _ in range(20):
            q = {
                name: float(rng.uniform(-2, 2))
                for name in z_builder.movable_joint_names
            }
            expected = _link_poses(z_builder, q)
            for name, pose in _link_poses(y_builder, q).items():
                _close(pose, expected[name], atol=1e-12)


def test_scaled_and_mirrored_transforms(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    w = StageWriter(tmp_path / "scaled.usda")
    w.body(
        "/World/scaled", translate=(1.0, 2.0, 3.0), orient=axis_angle((0, 0, 1), 30.0),
        scale=(2.0, 3.0, 4.0), articulation_root=True,
    )  # fmt: skip
    w.cube("/World/scaled/box", 1.0, translate=(0.5, 0.0, 0.0), scale=(1.0, 2.0, 1.0))
    w.sphere("/World/scaled/ball", 0.1)
    w.capsule("/World/scaled/pill", 0.1, 0.4, "Z")
    w.body("/World/even", translate=(1.0, 2.0, 5.0), scale=(2.0, 2.0, 5.0))
    w.capsule("/World/even/pill", 0.1, 0.4, "Z")
    w.joint(
        "Revolute", "/World/hinge", "/World/scaled", "/World/even", axis="X",
        pos0=(0.1, 0.2, 0.3), pos1=(0.0, 0.0, 0.0),
    )  # fmt: skip
    w.body("/World/mirror", translate=(5.0, 0.0, 0.0), scale=(1.0, 1.0, -1.0))
    w.mesh(
        "/World/mirror/tetra", TETRA, [3] * 4, TETRA_FACES, approximation="convexHull"
    )
    with caplog.at_level(logging.WARNING):
        parsed = _parse(w.save())
    builder = parsed["articulation_builders"][0]
    scaled = _link(builder, "scaled")
    box, ball, pill = scaled.collision_records
    assert isinstance(box, BoxCollisionRecord)
    np.testing.assert_allclose(box.half_size, [1.0, 3.0, 2.0], rtol=RTOL)
    np.testing.assert_allclose(box.pose.position, [1.0, 0.0, 0.0], rtol=RTOL, atol=ATOL)
    assert isinstance(ball, EllipsoidCollisionRecord)
    np.testing.assert_allclose(ball.radii, [0.2, 0.3, 0.4], rtol=RTOL)
    assert isinstance(pill, ConvexMeshCollisionRecord) and pill.mesh is not None
    extent = pill.mesh.vertices.max(axis=0)
    np.testing.assert_allclose(extent, [0.2, 0.3, 4.0 * 0.3], rtol=1e-9)
    assert "elliptic cross-section" in caplog.text
    even = _link(builder, "even")
    (capsule,) = even.collision_records
    assert isinstance(capsule, CapsuleCollisionRecord)
    assert capsule.radius == pytest.approx(0.2, rel=RTOL)
    assert capsule.half_length == pytest.approx(1.0, rel=RTOL)
    np.testing.assert_allclose(
        even.joint_record.pose_in_parent.position,
        # UsdPhysics scales the joint frame by the body's scale in single precision.
        (f32(0.1, 0.2, 0.3) * [2.0, 3.0, 4.0]).astype(np.float32).astype(np.float64),
        rtol=RTOL,
    )
    mirror = _actor(parsed, "mirror")
    (tetra,) = mirror.collision_records
    assert isinstance(tetra, ConvexMeshCollisionRecord) and tetra.mesh is not None
    np.testing.assert_allclose(
        tetra.mesh.vertices, f32(*np.ravel(TETRA)).reshape(-1, 3) * [1.0, 1.0, -1.0]
    )
    assert mirror.mass_properties is not None
    mirror_volume = float(np.prod(f32(0.3, 0.2, 0.1))) / 6.0
    assert mirror.mass_properties.mass == pytest.approx(
        1000.0 * mirror_volume, rel=MESH_RTOL
    )


# ---------------------------------------------------------------------------- #
# Entities, shapes, masses and materials
# ---------------------------------------------------------------------------- #
def test_rigid_body_kinds_and_static_groups(tmp_path: Path) -> None:
    w = StageWriter(tmp_path / "kinds.usda")
    w.body("/World/dyn")
    w.cube("/World/dyn/box", 0.1)
    w.body("/World/kin", kinematic=True)
    w.cube("/World/kin/box", 0.1)
    w.body("/World/off", enabled=False)
    w.cube("/World/off/box", 0.1)
    w.xform("/World/Table", translate=(0.0, 0.0, 0.5))
    w.cube("/World/Table/top", 1.0)
    w.cube("/World/Table/leg", 0.1, translate=(0.0, 0.0, -0.3))
    w.plane("/World/Floor", 10.0, 10.0)
    w.body("/World/outer")
    w.cube("/World/outer/box", 0.1)
    w.body("/World/outer/inner", translate=(0.0, 0.0, 1.0))
    w.sphere("/World/outer/inner/ball", 0.1)
    parsed = _parse(w.save())
    assert parsed["articulation_builders"] == []
    assert [b.name for b in parsed["actor_builders"]] == ["dyn", "outer", "inner"]
    assert [b.name for b in parsed["kinematic_actor_builders"]] == ["kin"]
    assert [b.name for b in parsed["static_actor_builders"]] == [
        "off",
        "Table",
        "Floor",
    ]
    table = _actor(parsed, "Table")
    assert [r.name for r in table.collision_records] == ["top", "leg"]
    _close(_frame(table.initial_pose), (np.array([0.0, 0.0, 0.5]), Rotation.identity()))
    np.testing.assert_allclose(table.collision_records[1].pose.position, [0, 0, -0.3])
    assert [r.name for r in _actor(parsed, "outer").collision_records] == ["box"]
    assert [r.name for r in _actor(parsed, "inner").collision_records] == ["ball"]
    assert isinstance(
        _actor(parsed, "Floor").collision_records[0], PlaneCollisionRecord
    )


def test_shapes_and_mesh_approximations(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    w = StageWriter(tmp_path / "shapes.usda")
    w.body("/World/b")
    w.cube("/World/b/cube", 0.2)
    w.sphere("/World/b/sphere", 0.1)
    for axis in "XYZ":
        w.capsule(f"/World/b/capsule{axis}", 0.05, 0.2, axis)
    w.cylinder("/World/b/cylinder", 0.05, 0.2, "Y")
    w.cone("/World/b/cone", 0.05, 0.2, "Z")
    w.tapered(UsdGeom.Capsule_1, "/World/b/tapered_capsule", 0.05, 0.03, 0.2)
    w.tapered(UsdGeom.Cylinder_1, "/World/b/even_cylinder", 0.04, 0.04, 0.2)
    low, high = (0.1, -0.2, 0.0), (0.3, 0.2, 0.1)
    for approximation in (
        "none", "convexHull", "convexDecomposition", "boundingCube", "boundingSphere",
        "meshSimplification",
    ):  # fmt: skip
        w.box_mesh(f"/World/b/{approximation}", low, high, approximation=approximation)
    w.plane("/World/ground", 4.0, 6.0, "Y")
    with caplog.at_level(logging.WARNING):
        parsed = _parse(w.save())
    records = {r.name: r for r in _actor(parsed, "b").collision_records}
    cube = records["cube"]
    assert isinstance(cube, BoxCollisionRecord)
    np.testing.assert_allclose(cube.half_size, [0.1] * 3, rtol=RTOL)
    assert isinstance(records["sphere"], SphereCollisionRecord)
    for axis, direction in zip("XYZ", np.eye(3)):
        capsule = records[f"capsule{axis}"]
        assert isinstance(capsule, CapsuleCollisionRecord)
        assert (capsule.radius, capsule.half_length) == pytest.approx((0.05, 0.1))
        np.testing.assert_allclose(
            Rotation.from_quat(capsule.pose.orientation).apply([1, 0, 0]),
            direction,
            atol=ATOL,
        )
    cylinder = records["cylinder"]
    assert isinstance(cylinder, CylinderCollisionRecord)
    np.testing.assert_allclose(
        Rotation.from_quat(cylinder.pose.orientation).apply([1, 0, 0]),
        [0, 1, 0],
        atol=ATOL,
    )
    cone = records["cone"]
    assert isinstance(cone, ConvexMeshCollisionRecord) and cone.mesh is not None
    vertices = cone.mesh.vertices
    assert len(vertices) == CONE_SEGMENTS + 1
    np.testing.assert_allclose(
        [vertices[:, 2].min(), vertices[:, 2].max()], [-0.1, 0.1]
    )
    np.testing.assert_allclose(np.hypot(vertices[:, 0], vertices[:, 1]).max(), 0.05)
    tapered = records["tapered_capsule"]
    assert isinstance(tapered, ConvexMeshCollisionRecord) and tapered.mesh is not None
    np.testing.assert_allclose(tapered.mesh.vertices[:, 2].min(), -0.15, rtol=1e-9)
    np.testing.assert_allclose(tapered.mesh.vertices[:, 2].max(), 0.13, rtol=1e-9)
    assert isinstance(records["even_cylinder"], CylinderCollisionRecord)
    assert isinstance(records["none"], NonconvexMeshCollisionRecord)
    assert isinstance(records["convexHull"], ConvexMeshCollisionRecord)
    assert isinstance(records["convexDecomposition"], ConvexMeshCollisionRecord)
    assert isinstance(records["meshSimplification"], NonconvexMeshCollisionRecord)
    bound_box = records["boundingCube"]
    assert isinstance(bound_box, BoxCollisionRecord)
    center = (np.asarray(low) + np.asarray(high)) / 2
    np.testing.assert_allclose(
        bound_box.half_size, (np.asarray(high) - low) / 2, rtol=1e-6
    )
    np.testing.assert_allclose(bound_box.pose.position, center, atol=1e-7)
    bound_ball = records["boundingSphere"]
    assert isinstance(bound_ball, SphereCollisionRecord)
    np.testing.assert_allclose(bound_ball.pose.position, center, atol=1e-7)
    assert bound_ball.radius == pytest.approx(
        np.linalg.norm(np.asarray(high) - center), 1e-6
    )
    assert (
        caplog.text.count("convexDecomposition colliders become one convex hull") == 1
    )
    assert caplog.text.count("meshSimplification colliders keep their full") == 1
    assert caplog.text.count("different end radii") == 1
    (plane,) = _actor(parsed, "ground").collision_records
    assert isinstance(plane, PlaneCollisionRecord)
    np.testing.assert_allclose(
        Rotation.from_quat(plane.pose.orientation).apply([0, 0, 1]),
        [0, 1, 0],
        atol=ATOL,
    )


def _box_inertia(mass: float, half: np.ndarray) -> np.ndarray:
    return (
        mass
        / 3.0
        * np.array(
            [
                half[1] ** 2 + half[2] ** 2,
                half[0] ** 2 + half[2] ** 2,
                half[0] ** 2 + half[1] ** 2,
            ]
        )
    )


def _tensor(record: Any) -> np.ndarray:
    rotation = Rotation.from_quat(record.cmass_local_pose.orientation).as_matrix()
    return rotation @ np.diag(record.inertia) @ rotation.T


def test_mass_rules(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    w = StageWriter(tmp_path / "mass.usda")
    half = np.array([0.1, 0.1, 0.1])
    volume = float(np.prod(2 * half))
    axes = Gf.Quatf(axis_angle((0, 0, 1), 20.0))
    w.body(
        "/World/full", mass=2.0, inertia=(0.1, 0.2, 0.3), axes=axes, com=(0.1, 0.0, 0.0)
    )
    w.cube("/World/full/box", 0.2)
    w.body("/World/mass_only", mass=2.0)
    w.cube("/World/mass_only/a", 0.2)
    w.cube("/World/mass_only/b", 0.2, translate=(0.4, 0.0, 0.0))
    w.body("/World/body_density", density=500.0)
    w.cube("/World/body_density/box", 0.2)
    w.body("/World/collider_mass")
    w.cube("/World/collider_mass/heavy", 0.2)
    w.mass(w.stage.GetPrimAtPath("/World/collider_mass/heavy"), mass=3.0)
    w.cube("/World/collider_mass/plain", 0.2, translate=(0.0, 0.4, 0.0))
    rubber = w.physics_material("/World/Looks/rubber", density=300.0)
    w.body("/World/material")
    w.bind_physics(w.cube("/World/material/box", 0.2), rubber)
    w.body("/World/default")
    w.cube("/World/default/box", 0.2)
    w.body("/World/scaled", scale=(2.0, 2.0, 2.0), mass=4.0, inertia=(1.0, 1.0, 1.0))
    w.cube("/World/scaled/box", 0.2)
    w.body("/World/no_axes", mass=2.0, inertia=(0.1, 0.2, 0.3))
    w.cube("/World/no_axes/a", 0.2)
    w.cube("/World/no_axes/b", 0.1, translate=(0.3, 0.1, 0.0))
    w.body("/World/com_only", com=(0.1, 0.0, 0.0))
    w.cube("/World/com_only/box", 0.2)
    w.body("/World/capsule")
    w.capsule("/World/capsule/pill", 0.05, 0.3, "X")
    w.body("/World/mesh")
    w.box_mesh("/World/mesh/box", -half, half, approximation="convexHull")
    with caplog.at_level(logging.WARNING):
        parsed = _parse(w.save())

    def props(name: str) -> Any:
        record = _actor(parsed, name).mass_properties
        assert record is not None
        return record

    full = props("full")
    assert full.mass == pytest.approx(2.0, rel=RTOL)
    np.testing.assert_allclose(
        full.inertia, np.asarray(Gf.Vec3f(0.1, 0.2, 0.3)), rtol=RTOL
    )
    np.testing.assert_allclose(
        full.cmass_local_pose.position, [0.1, 0.0, 0.0], rtol=1e-7
    )
    authored = Rotation.from_quat([*axes.GetImaginary(), axes.GetReal()])
    assert (authored.inv() * _frame(full.cmass_local_pose)[1]).magnitude() <= ATOL
    pair = props("mass_only")
    assert pair.mass == pytest.approx(2.0, rel=RTOL)
    np.testing.assert_allclose(
        pair.cmass_local_pose.position, [0.2, 0.0, 0.0], rtol=RTOL
    )
    own = _box_inertia(1.0, half)
    expected = 2 * np.diag(own) + 2 * 1.0 * np.diag([0.0, 0.04, 0.04])
    np.testing.assert_allclose(_tensor(pair), expected, rtol=RTOL, atol=1e-15)
    assert props("body_density").mass == pytest.approx(500.0 * volume, rel=RTOL)
    heavy = props("collider_mass")
    assert heavy.mass == pytest.approx(3.0 + 1000.0 * volume, rel=RTOL)
    assert props("material").mass == pytest.approx(300.0 * volume, rel=RTOL)
    default = props("default")
    assert default.mass == pytest.approx(1000.0 * volume, rel=RTOL)
    np.testing.assert_allclose(
        default.inertia, _box_inertia(1000.0 * volume, half), rtol=RTOL
    )
    # An authored inertia is used as written, also on a scaled body.
    scaled = props("scaled")
    assert scaled.mass == pytest.approx(4.0, rel=RTOL)
    np.testing.assert_allclose(scaled.inertia, [1.0, 1.0, 1.0], rtol=RTOL)
    # An inertia without principal axes is about the body's axes, as add_usd reads it,
    # not the colliders' principal axes (which here are turned about z).
    no_axes = props("no_axes")
    np.testing.assert_allclose(_tensor(no_axes), np.diag(f32(0.1, 0.2, 0.3)), rtol=RTOL)
    com_only = props("com_only")
    m = 1000.0 * volume
    np.testing.assert_allclose(
        com_only.cmass_local_pose.position, [0.1, 0.0, 0.0], rtol=1e-7
    )
    np.testing.assert_allclose(
        com_only.inertia,
        _box_inertia(m, half) + m * f32(0.1)[0] ** 2 * np.array([0, 1, 1]),
        rtol=RTOL,
    )
    capsule = props("capsule")
    spec = mujoco.MjSpec()
    geom = spec.worldbody.add_body().add_geom()
    geom.type = mujoco.mjtGeom.mjGEOM_CAPSULE
    geom.size = [0.05, 0.15, 0.0]
    model = spec.compile()
    assert capsule.mass == pytest.approx(model.body_mass[1], rel=RTOL)
    np.testing.assert_allclose(
        np.sort(capsule.inertia), np.sort(model.body_inertia[1]), rtol=RTOL
    )
    mesh = props("mesh")
    half32 = f32(*half)
    mesh_mass = 1000.0 * float(np.prod(2 * half32))
    assert mesh.mass == pytest.approx(mesh_mass, rel=MESH_RTOL)
    np.testing.assert_allclose(
        mesh.inertia, _box_inertia(mesh_mass, half32), rtol=MESH_RTOL
    )
    # Actors get their mass from the densities of their colliders.
    for name, expected_mass in (("mass_only", 2.0), ("collider_mass", 3.0 + m)):
        records = _actor(parsed, name).collision_records
        total = sum(r.density * volume for r in records)  # type: ignore[attr-defined]
        assert total == pytest.approx(expected_mass, rel=RTOL)


def test_mass_precedence_matches_usd_physics(tmp_path: Path) -> None:
    """Cross-check the precedence against UsdPhysics' own ComputeMassProperties."""
    w = StageWriter(tmp_path / "precedence.usda")
    rubber = w.physics_material("/World/Looks/rubber", density=300.0)
    cases = {
        "a": dict(body={"density": 2000.0}, material=True, collider={}),
        "b": dict(body={"density": 2000.0}, material=True, collider={"density": 700.0}),
        "c": dict(body={"mass": 5.0}, material=False, collider={}),
        "d": dict(
            body={"mass": 5.0, "com": (0.1, 0.05, 0.0)}, material=True, collider={}
        ),
        "e": dict(body={}, material=True, collider={"mass": 0.5}),
        # The principal axes are written: without them ComputeMassProperties pairs
        # the moments with the colliders' principal axes in its eigensolver's order
        # (and with no colliders returns uninitialized axes), where MS4, as add_usd,
        # takes the body's axes; see test_mass_rules.
        "f": dict(
            body={
                "mass": 5.0,
                "com": (0.1, 0.05, 0.0),
                "inertia": (0.1, 0.2, 0.3),
                "axes": Gf.Quatf(0.9238795, 0.0, 0.3826834, 0.0),
            },
            material=False,
            collider={},
            scale=(2.0, 3.0, 4.0),
        ),
    }
    for name, case in cases.items():
        w.body(f"/World/{name}", scale=case.get("scale"), **case["body"])
        first = w.cube(f"/World/{name}/first", 0.2)
        second = w.cube(f"/World/{name}/second", 0.1, translate=(0.3, 0.1, 0.0))
        if case["collider"]:
            w.mass(first, **case["collider"])
        if case["material"]:
            w.bind_physics(first, rubber)
            w.bind_physics(second, rubber)
    parsed = _parse(w.save())

    def callback(prim: Usd.Prim) -> Any:
        size = float(UsdGeom.Cube(prim).GetSizeAttr().Get())
        info = UsdPhysics.RigidBodyAPI.MassInformation()
        info.volume = size**3
        moment = size**5 / 6.0
        info.inertia = Gf.Matrix3f(moment, 0, 0, 0, moment, 0, 0, 0, moment)
        info.centerOfMass = Gf.Vec3f(0.0)
        info.localPos = Gf.Vec3f(
            UsdGeom.Xformable(prim).GetLocalTransformation().ExtractTranslation()
        )
        info.localRot = Gf.Quatf(1.0)
        return info

    for name in cases:
        prim = w.stage.GetPrimAtPath(f"/World/{name}")
        mass, inertia, com, axes = UsdPhysics.RigidBodyAPI(prim).ComputeMassProperties(
            callback
        )
        record = _actor(parsed, name).mass_properties
        assert record is not None
        assert record.mass == pytest.approx(mass, rel=1e-6), name
        np.testing.assert_allclose(
            record.cmass_local_pose.position, com, rtol=1e-6, atol=1e-7
        )
        expected = _gf(axes).as_matrix() @ np.diag(inertia) @ _gf(axes).as_matrix().T
        np.testing.assert_allclose(_tensor(record), expected, rtol=1e-6, atol=1e-9)


def test_physics_materials(tmp_path: Path) -> None:
    w = StageWriter(tmp_path / "materials.usda")
    rubber = w.physics_material(
        "/World/Looks/rubber",
        static_friction=0.9,
        dynamic_friction=0.8,
        restitution=0.1,
    )
    ice = w.physics_material(
        "/World/Looks/ice", static_friction=0.05, dynamic_friction=0.03
    )
    w.bind_physics(w.body("/World/inherits"), rubber)
    w.cube("/World/inherits/box", 0.1)
    w.body("/World/direct")
    w.bind_physics(w.cube("/World/direct/box", 0.1), ice)
    w.body("/World/none")
    w.cube("/World/none/box", 0.1)
    # MuJoCo's converter writes only the dynamic friction and MuJoCo's own frictions.
    mujoco = w.physics_material("/World/Looks/mujoco", static_friction=None,
                                dynamic_friction=0.7)  # fmt: skip
    w.attr(mujoco.GetPrim(), "mjc:torsionalfriction", 0.02, DOUBLE)
    w.attr(mujoco.GetPrim(), "mjc:rollingfriction", 0.003, DOUBLE)
    w.body("/World/converted")
    w.bind_physics(w.cube("/World/converted/box", 0.1), mujoco)
    parsed = _parse(w.save())
    converted = _actor(parsed, "converted").collision_records[0]
    assert converted.material == PhysicalMaterialRecord(
        static_friction=pytest.approx(0.7), dynamic_friction=pytest.approx(0.7),
        restitution=0.0,
    )  # fmt: skip
    assert converted.engine_params == {
        "mujoco:friction_torsional": pytest.approx(0.02),
        "mujoco:friction_rolling": pytest.approx(0.003),
    }
    material = _actor(parsed, "inherits").collision_records[0].material
    assert material == PhysicalMaterialRecord(
        static_friction=pytest.approx(0.9), dynamic_friction=pytest.approx(0.8),
        restitution=pytest.approx(0.1),
    )  # fmt: skip
    direct = _actor(parsed, "direct").collision_records[0].material
    assert isinstance(direct, PhysicalMaterialRecord)
    assert direct.static_friction == pytest.approx(0.05)
    assert _actor(parsed, "none").collision_records[0].material is None


# ---------------------------------------------------------------------------- #
# Collision filters
# ---------------------------------------------------------------------------- #
def test_collision_filters(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    w = StageWriter(tmp_path / "filters.usda")
    w.body("/World/root", articulation_root=True)
    w.cube("/World/root/box", 0.1)
    for index, name in enumerate("abcde"):
        w.body(f"/World/{name}", translate=(index + 1.0, 0.0, 0.0))
        w.cube(f"/World/{name}/one", 0.1)
        w.cube(f"/World/{name}/two", 0.1, translate=(0.0, 0.2, 0.0))
        w.joint(
            "Revolute", f"/World/j_{name}", "/World/root", f"/World/{name}", axis="Z",
            pos0=(index + 1.0, 0.0, 0.0),
        )  # fmt: skip
    pairs = UsdPhysics.FilteredPairsAPI.Apply(w.stage.GetPrimAtPath("/World/a"))
    pairs.CreateFilteredPairsRel().SetTargets([Sdf.Path("/World/b")])
    partial = UsdPhysics.FilteredPairsAPI.Apply(w.stage.GetPrimAtPath("/World/a/one"))
    partial.CreateFilteredPairsRel().SetTargets([Sdf.Path("/World/c/one")])

    def group(path: str, members: list[str]) -> UsdPhysics.CollisionGroup:
        collision_group = UsdPhysics.CollisionGroup.Define(w.stage, path)
        collision_group.GetCollidersCollectionAPI().CreateIncludesRel().SetTargets(
            [Sdf.Path(m) for m in members]
        )
        return collision_group

    c_group = group("/World/groups/c", ["/World/c"])
    d_group = group("/World/groups/d", ["/World/d"])
    c_group.CreateFilteredGroupsRel().SetTargets([d_group.GetPath()])
    b_group = group("/World/groups/b", ["/World/b"])
    merged = group("/World/groups/merged", [])
    for member in (b_group, merged):
        member.CreateMergeGroupNameAttr("m")
    e_group = group("/World/groups/e", ["/World/e"])
    merged.CreateFilteredGroupsRel().SetTargets([e_group.GetPath()])
    w.body("/World/ball")
    w.sphere("/World/ball/sphere", 0.1, translate=(0.0, 5.0, 0.0))
    cross = UsdPhysics.FilteredPairsAPI.Apply(w.stage.GetPrimAtPath("/World/ball"))
    cross.CreateFilteredPairsRel().SetTargets([Sdf.Path("/World/a")])
    with caplog.at_level(logging.WARNING):
        parsed = _parse(w.save())
    builder = parsed["articulation_builders"][0]
    assert sorted(tuple(sorted(p)) for p in builder.disabled_collision_pairs) == [
        ("a", "b"),
        ("b", "e"),
        ("c", "d"),
    ]
    assert "only some colliders of links 'a' and 'c' are filtered" in caplog.text
    assert caplog.text.count("between different articulations or actors") == 1


def test_links_are_in_depth_first_order(tmp_path: Path) -> None:
    """Depth first with siblings in the file's order, as the URDF and MJCF loaders
    order links, and as Newton's MuJoCo solver expects its joints."""
    w = StageWriter(tmp_path / "tree.usda")
    w.body("/World/base", articulation_root=True)
    w.cube("/World/base/box", 0.2)
    w.joint("Fixed", "/World/anchor", None, "/World/base")
    for name, y in (("a", 1.0), ("b", -1.0), ("a2", 2.0)):
        w.body(f"/World/{name}", translate=(0.0, y, 0.0))
        w.cube(f"/World/{name}/box", 0.1)
    for name, parent, y in (("a", "base", 1.0), ("b", "base", -1.0), ("a2", "a", 2.0)):
        w.joint("Revolute", f"/World/j_{name}", f"/World/{parent}", f"/World/{name}",
                axis="X", pos0=(0.0, y, 0.0) if parent == "base" else (0.0, 1.0, 0.0))  # fmt: skip
    builder = _parse(w.save())["articulation_builders"][0]
    assert [link.name for link in builder.link_builders] == ["base", "a", "a2", "b"]
    assert builder.movable_joint_names == ["j_a", "j_a2", "j_b"]


def test_d6_limits_need_their_limit_api(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Limit attributes of an axis whose LimitAPI is not applied leave it free, as
    UsdPhysics reads them (one of the Newton package's files does this); MS4 warns."""
    w = StageWriter(tmp_path / "unapplied.usda")
    w.body("/World/base", articulation_root=True)
    w.cube("/World/base/box", 0.2)
    w.joint("Fixed", "/World/anchor", None, "/World/base")
    w.body("/World/arm", translate=(0.0, 1.0, 0.0))
    w.cube("/World/arm/box", 0.1)
    joint = w.joint("", "/World/j_arm", "/World/base", "/World/arm", pos0=(0, 1, 0))
    for dof in ("transX", "transY", "transZ", "rotY"):
        w.limit(joint, dof, 1.0, -1.0)
    w.limit(joint, "rotX", -45.0, 45.0)
    for end in ("low", "high"):
        w.attr(joint, f"limit:rotZ:physics:{end}", 0.0, FLOAT)
    with caplog.at_level(logging.WARNING):
        builder = _parse(w.save())["articulation_builders"][0]
    record = _link(builder, "arm").joint_record
    assert isinstance(record, MultiAxisJointRecord)
    assert [a.name for a in record.axes] == ["j_arm_rotX", "j_arm_rotZ"]
    assert math.isinf(record.axes[1].limits[0]) and math.isinf(record.axes[1].limits[1])
    assert (
        "without applying their PhysicsLimitAPI, which leaves those axes free (e.g. "
        "/World/j_arm: rotZ)" in caplog.text
    )


def test_articulation_self_collisions(tmp_path: Path) -> None:
    """Newton's attribute first, then PhysX's; self collisions stay on by default."""
    cases: dict[str, list[tuple[str, bool]]] = {
        "default": [],
        "physx_off": [("physxArticulation:enabledSelfCollisions", False)],
        "newton_on": [
            ("newton:selfCollisionEnabled", True),
            ("physxArticulation:enabledSelfCollisions", False),
        ],
        "newton_off": [("newton:selfCollisionEnabled", False)],
    }
    for name, attributes in cases.items():
        w = StageWriter(tmp_path / f"{name}.usda")
        _chain(w, ["arm"])
        for attribute, value in attributes:
            w.attr(w.stage.GetPrimAtPath("/World/base"), attribute, value, BOOL)
        builder = _parse(w.save())["articulation_builders"][0]
        assert builder.disable_self_collisions == name.endswith("off"), name


# ---------------------------------------------------------------------------- #
# Joints and articulation roots
# ---------------------------------------------------------------------------- #
def test_joint_types_and_combined_joints(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    w = StageWriter(tmp_path / "joints.usda")
    w.body("/World/base", articulation_root=True)
    w.cube("/World/base/box", 0.2)
    w.joint("Fixed", "/World/anchor", None, "/World/base")
    children = [
        "limited", "free_spin", "slide", "welded", "d6_one", "d6_two", "d6_three",
        "d6_none", "pair_same", "pair_apart",
    ]  # fmt: skip
    for index, name in enumerate(children):
        w.body(f"/World/{name}", translate=(0.0, index + 1.0, 0.0))
        w.cube(f"/World/{name}/box", 0.1)

    def at(name: str) -> tuple[float, float, float]:
        return (0.0, children.index(name) + 1.0, 0.0)

    w.joint("Revolute", "/World/j_limited", "/World/base", "/World/limited", axis="Y",
            pos0=at("limited"), lower=-30.0, upper=60.0)  # fmt: skip
    w.joint("Revolute", "/World/j_free_spin", "/World/base", "/World/free_spin", axis="X",
            pos0=at("free_spin"))  # fmt: skip
    w.joint("Prismatic", "/World/j_slide", "/World/base", "/World/slide", axis="Z",
            pos0=at("slide"), lower=-0.1, upper=0.2)  # fmt: skip
    w.joint(
        "Fixed", "/World/j_welded", "/World/base", "/World/welded", pos0=at("welded")
    )
    free_sets = {
        "d6_one": ["rotX"],
        "d6_two": ["transX", "rotZ"],
        "d6_three": ["rotX", "rotY", "rotZ"],
        "d6_none": [],
    }
    for name, free in free_sets.items():
        joint = w.joint(
            "", f"/World/j_{name}", "/World/base", f"/World/{name}", pos0=at(name)
        )
        for dof in ("transX", "transY", "transZ", "rotX", "rotY", "rotZ"):
            if dof not in free:
                # Equal limits lock an axis too, as PhysX and Newton read them.
                if name == "d6_two":
                    w.limit(joint, dof, 0.0, 0.0)
                else:
                    w.limit(joint, dof, 1.0, -1.0)
        if name == "d6_one":
            w.limit(joint, "rotX", -45.0, 45.0)
    for suffix, axis in (("a", "X"), ("b", "Y")):
        w.joint("Revolute", f"/World/j_same_{suffix}", "/World/base", "/World/pair_same",
                axis=axis, pos0=at("pair_same"))  # fmt: skip
    w.joint("Revolute", "/World/j_apart_a", "/World/base", "/World/pair_apart", axis="X",
            pos0=at("pair_apart"))  # fmt: skip
    w.joint("Revolute", "/World/j_apart_b", "/World/base", "/World/pair_apart", axis="Y",
            pos0=(0.0, at("pair_apart")[1], 0.1), pos1=(0.0, 0.0, 0.1))  # fmt: skip
    with caplog.at_level(logging.WARNING):
        parsed = _parse(w.save())
    builder = parsed["articulation_builders"][0]
    base = _link(builder, "base")
    assert isinstance(base.joint_record, FixedJointRecord)
    assert base.joint_record.name == "anchor"
    limited = _link(builder, "limited").joint_record
    assert isinstance(limited, RevoluteJointRecord)
    np.testing.assert_allclose(limited.limits, np.radians([-30.0, 60.0]), rtol=RTOL)
    np.testing.assert_allclose(
        Rotation.from_quat(limited.pose_in_parent.orientation).apply([1, 0, 0]), [0, 1, 0],
        atol=ATOL,
    )  # fmt: skip
    assert isinstance(_link(builder, "free_spin").joint_record, ContinuousJointRecord)
    slide = _link(builder, "slide").joint_record
    assert isinstance(slide, PrismaticJointRecord)
    np.testing.assert_allclose(slide.limits, np.float32([-0.1, 0.2]), rtol=RTOL)
    assert isinstance(_link(builder, "welded").joint_record, FixedJointRecord)
    one = _link(builder, "d6_one").joint_record
    assert isinstance(one, RevoluteJointRecord) and one.name == "j_d6_one"
    np.testing.assert_allclose(one.limits, np.radians([-45.0, 45.0]), rtol=RTOL)
    two = _link(builder, "d6_two").joint_record
    assert isinstance(two, MultiAxisJointRecord)
    assert [(a.name, a.kind, a.axis) for a in two.axes] == [
        ("j_d6_two_transX", "prismatic", (1.0, 0.0, 0.0)),
        ("j_d6_two_rotZ", "revolute", (0.0, 0.0, 1.0)),
    ]
    three = _link(builder, "d6_three").joint_record
    assert isinstance(three, MultiAxisJointRecord) and len(three.axes) == 3
    assert "rotates about several axes" in caplog.text
    assert isinstance(_link(builder, "d6_none").joint_record, FixedJointRecord)
    same = _link(builder, "pair_same").joint_record
    assert isinstance(same, MultiAxisJointRecord)
    assert [a.name for a in same.axes] == ["j_same_a", "j_same_b"]
    np.testing.assert_allclose(
        [a.axis for a in same.axes], [[1, 0, 0], [0, 1, 0]], atol=ATOL
    )
    intermediate = _link(builder, "pair_apart__j_apart_a")
    apart = _link(builder, "pair_apart")
    assert apart.parent is intermediate
    # The two bodies are not parent and child links any more, and still never collide.
    assert ("base", "pair_apart") in builder.disabled_collision_pairs
    assert isinstance(intermediate.joint_record, ContinuousJointRecord)
    assert isinstance(apart.joint_record, ContinuousJointRecord)
    assert (
        intermediate.mass_properties is not None and apart.mass_properties is not None
    )
    assert intermediate.mass_properties.mass == pytest.approx(
        apart.mass_properties.mass
        / (1.0 - INTERMEDIATE_MASS_FRACTION)
        * INTERMEDIATE_MASS_FRACTION
    )
    assert builder.movable_joint_names == [
        "j_limited", "j_free_spin", "j_slide", "j_d6_one", "j_d6_two_transX",
        "j_d6_two_rotZ", "j_d6_three_rotX", "j_d6_three_rotY", "j_d6_three_rotZ",
        "j_same_a", "j_same_b", "j_apart_a", "j_apart_b",
    ]  # fmt: skip
    # The chain reproduces the two joints applied in order about their own anchors.
    q = {"j_apart_a": 0.4, "j_apart_b": -0.7}
    pose = _link_poses(builder, q)["pair_apart"]
    expected = _mul(
        (np.array(at("pair_apart")), Rotation.from_rotvec([0.4, 0, 0])),
        _mul(
            (np.array([0, 0, 0.1]), Rotation.from_rotvec([0, -0.7, 0])),
            (np.array([0, 0, -0.1]), Rotation.identity()),
        ),
    )
    _close(pose, expected, atol=1e-7)


def test_articulation_roots(tmp_path: Path) -> None:
    def robot(name: str, anchor: str | None) -> str:
        w = StageWriter(tmp_path / f"{name}.usda")
        w.body("/World/base", translate=(0.0, 0.0, 1.0), articulation_root=True)
        w.cube("/World/base/box", 0.2)
        w.body("/World/arm", translate=(0.0, 0.0, 1.5))
        w.cube("/World/arm/box", 0.1)
        w.joint("Revolute", "/World/elbow", "/World/base", "/World/arm", axis="Y",
                pos0=(0.0, 0.0, 0.5))  # fmt: skip
        if anchor is not None:
            axis = "Z" if anchor == "Revolute" else None
            w.joint(
                anchor,
                "/World/mount",
                None,
                "/World/base",
                axis=axis,
                pos0=(0.0, 0.0, 1.0),
            )
        return w.save()

    fixed = _parse(robot("fixed", "Fixed"))["articulation_builders"][0]
    assert isinstance(fixed.link_builders[0].joint_record, FixedJointRecord)
    assert fixed.link_builders[0].joint_record.name == "mount"
    _close(_frame(fixed.initial_pose), (np.array([0.0, 0.0, 1.0]), Rotation.identity()))
    floating = _parse(robot("floating", None))["articulation_builders"][0]
    assert isinstance(floating.link_builders[0].joint_record, UndefinedJointRecord)
    _close(
        _frame(floating.initial_pose), (np.array([0.0, 0.0, 1.0]), Rotation.identity())
    )
    turning = _parse(robot("turning", "Revolute"))["articulation_builders"][0]
    assert [link.link_name for link in turning.link_builders] == [
        "world",
        "base",
        "arm",
    ]
    assert isinstance(turning.link_builders[0].joint_record, FixedJointRecord)
    assert isinstance(turning.link_builders[1].joint_record, ContinuousJointRecord)
    assert turning.movable_joint_names == ["mount", "elbow"]


def test_joints_outside_articulations_become_one(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    w = StageWriter(tmp_path / "loose.usda")
    w.body("/World/door", translate=(1.0, 0.0, 1.0))
    w.cube("/World/door/panel", 0.5)
    w.joint(
        "Revolute", "/World/hinge", None, "/World/door", axis="Z", pos0=(1.0, 0.0, 1.0)
    )
    with caplog.at_level(logging.WARNING):
        parsed = _parse(w.save())
    (builder,) = parsed["articulation_builders"]
    assert [link.link_name for link in builder.link_builders] == ["world", "door"]
    assert "no ArticulationRootAPI" in caplog.text


def test_kinematic_root_is_fixed(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    w = StageWriter(tmp_path / "kinematic.usda")
    w.body("/World/base", kinematic=True, articulation_root=True)
    w.cube("/World/base/box", 0.2)
    w.body("/World/arm", translate=(0.0, 0.0, 0.5))
    w.cube("/World/arm/box", 0.1)
    w.joint(
        "Revolute",
        "/World/elbow",
        "/World/base",
        "/World/arm",
        axis="Y",
        pos0=(0, 0, 0.5),
    )
    with caplog.at_level(logging.WARNING):
        parsed = _parse(w.save())
    (builder,) = parsed["articulation_builders"]
    assert isinstance(builder.link_builders[0].joint_record, FixedJointRecord)
    assert parsed["kinematic_actor_builders"] == []
    assert "the root is fixed in place" in caplog.text


# ---------------------------------------------------------------------------- #
# Drives, engine attributes, mimic joints and MuJoCo actuators
# ---------------------------------------------------------------------------- #
def _chain(
    w: StageWriter, names: list[str], kind: str = "Revolute"
) -> dict[str, Usd.Prim]:
    """A fixed base and one child per name, each jointed to the base about x."""
    w.body("/World/base", articulation_root=True)
    w.cube("/World/base/box", 0.2)
    w.joint("Fixed", "/World/anchor", None, "/World/base")
    joints: dict[str, Usd.Prim] = {}
    for index, name in enumerate(names):
        w.body(f"/World/{name}", translate=(0.0, index + 1.0, 0.0))
        w.cube(f"/World/{name}/box", 0.1)
        joints[name] = w.joint(
            kind, f"/World/{name}_joint", "/World/base", f"/World/{name}", axis="X",
            pos0=(0.0, index + 1.0, 0.0),
        )  # fmt: skip
    return joints


def test_drives(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    w = StageWriter(tmp_path / "drives.usda")
    joints = _chain(w, ["position", "velocity", "effort", "acceleration"])
    w.drive(joints["position"], "angular", stiffness=10.0, damping=1.0, max_force=5.0)
    w.drive(joints["velocity"], "angular", damping=2.0)
    w.drive(joints["effort"], "angular")
    w.drive(joints["acceleration"], "angular", stiffness=3.0, kind="acceleration")
    w.body("/World/rail", translate=(0.0, 9.0, 0.0))
    w.cube("/World/rail/box", 0.1)
    slide = w.joint("Prismatic", "/World/rail_joint", "/World/base", "/World/rail", axis="X",
                    pos0=(0.0, 9.0, 0.0))  # fmt: skip
    w.drive(slide, "linear", stiffness=100.0, damping=20.0, max_force=50.0)
    w.body("/World/d6", translate=(0.0, 10.0, 0.0))
    w.cube("/World/d6/box", 0.1)
    d6 = w.joint(
        "", "/World/d6_joint", "/World/base", "/World/d6", pos0=(0.0, 10.0, 0.0)
    )
    for dof in ("transY", "transZ", "rotY", "rotZ"):
        w.limit(d6, dof, 1.0, -1.0)
    w.drive(d6, "transX", stiffness=7.0)
    w.drive(d6, "rotX", damping=4.0)
    with caplog.at_level(logging.WARNING):
        parsed = _parse(w.save())
    builder = parsed["articulation_builders"][0]
    per_degree = 180.0 / math.pi

    def drive(name: str) -> Any:
        record = _link(builder, name).joint_record
        assert record.drive is not None
        return record.drive

    position = drive("position")
    assert position.mode == "position"
    assert position.stiffness == pytest.approx(10.0 * per_degree, rel=RTOL)
    assert position.damping == pytest.approx(per_degree, rel=RTOL)
    assert position.force_limit == pytest.approx(5.0, rel=RTOL)
    velocity = drive("velocity")
    assert (velocity.mode, velocity.damping) == (
        "velocity",
        pytest.approx(2.0 * per_degree),
    )
    assert drive("effort").mode == "effort"
    assert drive("acceleration").mode == "position"
    assert "acceleration drives are read as force drives" in caplog.text
    rail = drive("rail")
    assert (rail.mode, rail.stiffness, rail.damping, rail.force_limit) == (
        "position", pytest.approx(100.0), pytest.approx(20.0), pytest.approx(50.0),
    )  # fmt: skip
    d6_record = _link(builder, "d6").joint_record
    assert isinstance(d6_record, MultiAxisJointRecord)
    trans, rot = d6_record.axes
    assert trans.drive is not None and trans.drive.stiffness == pytest.approx(7.0)
    assert rot.drive is not None and rot.drive.mode == "velocity"
    assert rot.drive.damping == pytest.approx(4.0 * per_degree)


def test_physx_soft_limits_reach_each_axis_with_si_units(tmp_path: Path) -> None:
    mpu, kpu = 0.01, 0.002
    writer = StageWriter(
        tmp_path / "soft_limits.usda", meters_per_unit=mpu, kilograms_per_unit=kpu
    )
    writer.body("/World/base", articulation_root=True)
    writer.cube("/World/base/box", 2.0)
    writer.joint("Fixed", "/World/anchor", None, "/World/base")
    for index, name in enumerate(
        ("slide", "hinge", "mixed", "native", "hard"), start=1
    ):
        writer.body(
            f"/World/{name}",
            translate=(0, index * 100, 0),
            mass=3000,
            inertia=(500, 500, 500),
        )

    def joint(name: str, index: int, kind: str) -> Usd.Prim:
        options = dict(axis="X", lower=-8.0, upper=10.0) if kind else {}
        return writer.joint(
            kind, f"/World/j_{name}", "/World/base", f"/World/{name}",
            pos0=(0, index * 100, 0), **options,
        )  # fmt: skip

    slide = joint("slide", 1, "Prismatic")
    hinge = joint("hinge", 2, "Revolute")
    mixed = joint("mixed", 3, "")
    native = joint("native", 4, "Revolute")
    hard = joint("hard", 5, "Prismatic")
    for axis in ("transY", "transZ", "rotY", "rotZ"):
        writer.limit(mixed, axis, 1.0, -1.0)
    writer.limit(mixed, "transX", -8.0, 10.0)
    writer.limit(mixed, "rotX", -8.0, 10.0)
    writer.api(hinge, "MjcJointAPI")
    writer.api(native, "MjcJointAPI")
    writer.attr(
        native, "mjc:solreflimit", Gf.Vec2f(0.03, 1.5), Sdf.ValueTypeNames.Float2
    )
    authored = (
        (slide, "linear", 50_000, 700),
        (hinge, "angular", 30_000, 300),
        (mixed, "transX", 40_000, 0),
        (mixed, "rotX", 0, 400),
        (native, "angular", 20_000, 200),
        (hard, "linear", 0, 0),
    )
    for prim, axis, ke, kd in authored:
        writer.api(prim, f"PhysxLimitAPI:{axis}")
        writer.attr(prim, f"physxLimit:{axis}:stiffness", ke, FLOAT)
        writer.attr(prim, f"physxLimit:{axis}:damping", kd, FLOAT)

    src = writer.save()
    parsed = _parse(src)["articulation_builders"][0]
    sim = NewtonSim(
        num_envs=2,
        cfg=NewtonSimConfig(sim_freq=240, control_freq=240),
        physics_device="cpu",
    )
    scene = ManiSkillScene(physics_sim=sim, render_sim=sim)
    ordered = []
    for link in parsed.link_builders[1:]:
        record = link.joint_record
        assert from_json(to_json(record)) == record
        ordered += (
            list(record.axes) if isinstance(record, MultiAxisJointRecord) else [record]
        )
    physical = {}
    angular_scale = kpu * mpu**2 * 180.0 / math.pi
    for prim, axis, ke, kd in authored:
        name = prim.GetName()
        scale = kpu if axis in ("linear", "transX") else angular_scale
        physical[name + "_" + axis if prim == mixed else name] = (
            ke * scale,
            kd * scale,
        )
    expected = [physical[record.name] for record in ordered]
    for record, (ke, kd) in zip(ordered, expected, strict=True):
        assert isinstance(record.limit_response, JointLimitResponse)
        assert record.limit_response.stiffness == pytest.approx(ke)
        assert record.limit_response.damping == pytest.approx(kd)

    try:
        robot = scene.create_usd_loader().load(src)
        sim.compile_physical_scene()
        model: Any = sim.model
        solver: Any = sim._solver  # pyright: ignore[reportPrivateUsage]
        ke, kd = zip(*expected, strict=True)
        np.testing.assert_allclose(model.joint_limit_ke.numpy(), np.tile(ke, 2))
        np.testing.assert_allclose(model.joint_limit_kd.numpy(), np.tile(kd, 2))
        compiled = solver.mjw_model
        addresses = compiled.jnt_dofadr.numpy()
        for world, dofs in enumerate(solver.mjc_jnt_to_newton_dof.numpy()):
            for joint_index, dof in enumerate(dofs):
                record = ordered[dof % len(ordered)]
                stiffness, damping = physical[record.name]
                if record.name == "j_native":
                    ref = (0.03, 1.5)
                elif stiffness == 0 or damping == 0:
                    # Newton's conversion requires both positive gains. Retain
                    # the authored values in the model, which was checked above.
                    ref = (0.02, 1.0)
                else:
                    weight = compiled.dof_invweight0.numpy()[
                        world, addresses[joint_index]
                    ]
                    dmax = compiled.jnt_solimp.numpy()[world, joint_index, 1]
                    k, b = weight * (1 - dmax) * np.array([stiffness, damping])
                    ref = (2 / b, b / (2 * math.sqrt(k)))
                np.testing.assert_allclose(
                    compiled.jnt_solref.numpy()[world, joint_index], ref, rtol=3e-6
                )
        # The scalar slide uses both authored gains. At this penetration the
        # impedance is dmax; pinned Newton scales the limit force by (1-dmax).
        slide_dof = next(
            i for i, record in enumerate(ordered) if record.name == "j_slide"
        )
        slide_joint = int(
            np.flatnonzero(solver.mjc_jnt_to_newton_dof.numpy()[0] == slide_dof)[0]
        )
        pos = np.zeros((2, len(ordered)), dtype=np.float32)
        vel = np.zeros_like(pos)
        pos[:, slide_dof] = 10.0 * mpu + 0.003
        vel[:, slide_dof] = 0.05
        robot.set_qpos(pos)
        robot.set_qvel(vel)
        sim.control_step()
        stiffness, damping = physical["j_slide"]
        dmax = float(compiled.jnt_solimp.numpy()[0, slide_joint, 1])
        force = -(1 - dmax) * (stiffness * 0.003 + damping * 0.05)
        np.testing.assert_allclose(
            solver.mjw_data.qfrc_constraint.numpy()[:, addresses[slide_joint]],
            force,
            rtol=5e-5,
        )
    finally:
        sim.close()


def test_engine_attributes_follow_the_namespace_order(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    w = StageWriter(tmp_path / "attributes.usda")
    joints = _chain(w, ["newton", "physx", "mjc"])
    slide = _chain_slide(w)
    values = {
        "newton": {"newton:armature": 0.1, "physxJoint:armature": 0.2, "mjc:armature": 0.3,
                   "newton:damping": 0.5, "mjc:damping": 0.6,
                   "newton:friction": 0.7, "mjc:frictionloss": 0.8,
                   "newton:velocityLimit": 90.0, "physxJoint:maxJointVelocity": 180.0},
        "physx": {"physxJoint:armature": 0.2, "mjc:armature": 0.3, "mjc:damping": 0.6,
                  "mjc:frictionloss": 0.8, "physxJoint:maxJointVelocity": 180.0,
                  "mjc:stiffness": 4.0, "mjc:springref": 30.0, "mjc:margin": 0.01},
        "mjc": {"mjc:armature": 0.3},
    }  # fmt: skip
    for name, attributes in values.items():
        for attribute, value in attributes.items():
            w.attr(joints[name], attribute, value, DOUBLE)
    w.attr(joints["physx"], "mjc:solreflimit", [0.03, 1.1], DOUBLES)
    w.attr(joints["physx"], "mjc:solimplimit", [0.8, 0.9, 0.01, 0.5, 2.0], DOUBLES)
    w.attr(joints["mjc"], "physxJoint:jointFriction", 0.1, FLOAT)
    w.attr(slide, "newton:damping", 3.0, DOUBLE)
    w.attr(slide, "mjc:springref", 0.25, DOUBLE)
    w.attr(slide, "newton:velocityLimit", 2.0, DOUBLE)
    box = w.stage.GetPrimAtPath("/World/newton/box")
    w.attr(box, "mjc:condim", 4, INT)
    w.attr(box, "mjc:solref", [0.01, 0.9], DOUBLES)
    w.attr(box, "mjc:solimp", [0.8, 0.9, 0.002, 0.5, 2.0], DOUBLES)
    w.attr(box, "newton:contactMargin", 0.003, FLOAT)
    w.attr(box, "mjc:margin", 0.004, DOUBLE)
    w.attr(box, "mjc:gap", 0.001, DOUBLE)
    # -inf is Newton's "the engine's default": the next attribute counts, or none.
    w.attr(box, "newton:contactGap", -math.inf, FLOAT)
    w.attr(w.stage.GetPrimAtPath("/World/physx/box"), "newton:contactGap", -math.inf,
           FLOAT)  # fmt: skip
    rubber = w.physics_material(
        "/World/Looks/rubber", static_friction=1.0, dynamic_friction=1.0
    )
    w.attr(rubber.GetPrim(), "newton:torsionalFriction", 0.02, FLOAT)
    w.attr(rubber.GetPrim(), "newton:rollingFriction", 0.003, FLOAT)
    w.bind_physics(box, rubber)
    w.attr(
        w.stage.GetPrimAtPath("/World/physx"),
        "newton:gravityEnabled",
        False,
        Sdf.ValueTypeNames.Bool,
    )
    w.attr(
        w.stage.GetPrimAtPath("/World/mjc"),
        "physxRigidBody:disableGravity",
        True,
        Sdf.ValueTypeNames.Bool,
    )
    ignored = {
        "physxRigidBody:linearDamping": w.stage.GetPrimAtPath("/World/newton"),
        "physxCollision:contactOffset": box,
        "newton:contactStiffness": rubber.GetPrim(),
        "urdf:limit:effort": joints["mjc"],
    }
    for attribute, prim in ignored.items():
        w.attr(prim, attribute, 1.0, FLOAT)
    with caplog.at_level(logging.WARNING):
        parsed = _parse(w.save())
    builder = parsed["articulation_builders"][0]
    per_degree = 180.0 / math.pi
    newton = _link(builder, "newton").joint_record
    assert (newton.armature, newton.friction) == (
        pytest.approx(0.1),
        pytest.approx(0.7),
    )
    assert newton.damping == pytest.approx(0.5 * per_degree, rel=RTOL)
    assert newton.velocity_limit == pytest.approx(math.radians(90.0), rel=RTOL)
    physx = _link(builder, "physx").joint_record
    assert (physx.armature, physx.damping, physx.friction) == (
        pytest.approx(0.2), pytest.approx(0.6), pytest.approx(0.8),
    )  # fmt: skip
    assert physx.velocity_limit == pytest.approx(math.pi, rel=RTOL)
    assert physx.spring_stiffness == pytest.approx(4.0)
    assert physx.spring_rest == pytest.approx(math.radians(30.0), rel=RTOL)
    assert physx.engine_params == {
        "mujoco:solreflimit": (0.03, 1.1),
        "mujoco:solimplimit": (0.8, 0.9, 0.01, 0.5, 2.0),
        "mujoco:limit_margin": 0.01,
    }
    assert _link(builder, "mjc").joint_record.armature == pytest.approx(0.3)
    rail = _link(builder, "rail").joint_record
    assert rail.damping == pytest.approx(3.0)
    assert rail.spring_rest == pytest.approx(0.25)
    assert rail.velocity_limit == pytest.approx(2.0)
    params = _link(builder, "newton").collision_records[0].engine_params
    assert params == {
        "mujoco:condim": 4,
        "mujoco:solref": (0.01, 0.9),
        "mujoco:solimp": (0.8, 0.9, 0.002, 0.5, 2.0),
        "mujoco:margin": pytest.approx(0.003),
        "mujoco:gap": pytest.approx(0.001),
        "mujoco:friction_torsional": pytest.approx(0.02),
        "mujoco:friction_rolling": pytest.approx(0.003),
    }
    assert _link(builder, "physx").collision_records[0].engine_params == {}
    assert _link(builder, "physx").disable_gravity
    assert _link(builder, "mjc").disable_gravity
    assert not _link(builder, "newton").disable_gravity
    for what in (
        "PhysX rigid body damping values", "PhysX contact offsets",
        "newton:contactStiffness and contactDamping values", "urdf: attributes",
        "PhysX joint friction coefficients",
    ):  # fmt: skip
        assert caplog.text.count(f"{what} are not imported") == 1, what


def _chain_slide(w: StageWriter) -> Usd.Prim:
    w.body("/World/rail", translate=(0.0, 8.0, 0.0))
    w.cube("/World/rail/box", 0.1)
    return w.joint("Prismatic", "/World/rail_joint", "/World/base", "/World/rail",
                   axis="X", pos0=(0.0, 8.0, 0.0))  # fmt: skip


def test_mjc_apis_give_mujocos_defaults(tmp_path: Path) -> None:
    """An applied MjcJointAPI or MjcCollisionAPI means MuJoCo's solver settings where
    it writes none, as mujoco-usd-converter leaves MuJoCo's defaults out."""
    w = StageWriter(tmp_path / "mjc.usda")
    joints = _chain(w, ["mjc", "plain"])
    w.api(joints["mjc"], "MjcJointAPI")
    w.attr(joints["mjc"], "mjc:solimplimit", [0.0, 0.99, 0.01, 0.5, 2.0], DOUBLES)
    box = w.stage.GetPrimAtPath("/World/mjc/box")
    w.api(box, "MjcCollisionAPI")
    w.attr(box, "mjc:solref", [0.015, 1.0], DOUBLES)
    builder = _parse(w.save())["articulation_builders"][0]
    mjc = _link(builder, "mjc")
    assert mjc.joint_record.engine_params == {
        "mujoco:solreflimit": (0.02, 1.0),
        "mujoco:solimplimit": (0.0, 0.99, 0.01, 0.5, 2.0),
        "mujoco:limit_margin": 0.0,
    }
    assert mjc.collision_records[0].engine_params == {
        "mujoco:condim": 3,
        "mujoco:solref": (0.015, 1.0),
        "mujoco:solimp": (0.9, 0.95, 0.001, 0.5, 2.0),
        "mujoco:margin": 0.0,
        "mujoco:gap": 0.0,
    }
    plain = _link(builder, "plain")
    assert plain.joint_record.engine_params == {}
    assert plain.collision_records[0].engine_params == {}


def test_spring_reference_in_radians(tmp_path: Path) -> None:
    w = StageWriter(tmp_path / "radians.usda")
    joints = _chain(w, ["arm"])
    w.attr(
        w.stage.GetPrimAtPath("/physicsScene"), "mjc:compiler:angle", "radian", TOKEN
    )
    w.attr(joints["arm"], "mjc:springref", 0.5, DOUBLE)
    builder = _parse(w.save())["articulation_builders"][0]
    assert _link(builder, "arm").joint_record.spring_rest == pytest.approx(0.5)


def test_mimic_joints(tmp_path: Path) -> None:
    w = StageWriter(tmp_path / "mimic.usda")
    joints = _chain(w, ["leader", "follower", "gear"])
    slides = {}
    for index, name in enumerate(("slide_leader", "slide_follower")):
        w.body(f"/World/{name}", translate=(0.0, 5.0 + index, 0.0))
        w.cube(f"/World/{name}/box", 0.1)
        slides[name] = w.joint(
            "Prismatic", f"/World/{name}_joint", "/World/base", f"/World/{name}",
            axis="X", pos0=(0.0, 5.0 + index, 0.0),
        )  # fmt: skip
    follower = joints["follower"]
    w.api(follower, "NewtonMimicAPI")
    w.rel(follower, "newton:mimicJoint", "/World/leader_joint")
    w.attr(follower, "newton:mimicCoef0", 10.0, FLOAT)
    w.attr(follower, "newton:mimicCoef1", 2.0, FLOAT)
    slide = slides["slide_follower"]
    w.api(slide, "NewtonMimicAPI")
    w.rel(slide, "newton:mimicJoint", "/World/slide_leader_joint")
    w.attr(slide, "newton:mimicCoef0", 0.1, FLOAT)
    w.attr(slide, "newton:mimicCoef1", -1.0, FLOAT)
    gear = joints["gear"]
    w.api(gear, "PhysxMimicJointAPI:rotX")
    w.rel(gear, "physxMimicJoint:rotX:referenceJoint", "/World/leader_joint")
    w.attr(gear, "physxMimicJoint:rotX:gearing", 3.0, FLOAT)
    w.attr(gear, "physxMimicJoint:rotX:offset", 0.2, FLOAT)
    builder = _parse(w.save())["articulation_builders"][0]
    records = {(r.joint, r.mimic): r for r in builder.mimic_joint_records}
    first = records[("follower_joint", "leader_joint")]
    assert (first.multiplier, first.offset) == (
        2.0,
        pytest.approx(math.radians(10.0), rel=RTOL),
    )
    second = records[("slide_follower_joint", "slide_leader_joint")]
    assert (second.multiplier, second.offset) == (-1.0, pytest.approx(0.1, rel=1e-7))
    third = records[("gear_joint", "leader_joint")]
    assert (third.multiplier, third.offset) == (-3.0, pytest.approx(-0.2, rel=1e-7))


def _actuator(w: StageWriter, name: str, joint: str, **attributes: Any) -> None:
    prim = w.stage.DefinePrim(f"/World/Physics/{name}", "MjcActuator")
    w.rel(prim, "mjc:target", joint)
    for attribute, (value, kind) in attributes.items():
        w.attr(prim, attribute.replace("__", ":"), value, kind)


def test_mjc_actuators(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    w = StageWriter(tmp_path / "actuators.usda")
    joints = _chain(w, ["motor", "servo", "spinner", "muscle", "both"])
    _actuator(w, "motor", "/World/motor_joint", mjc__gear=([2.0, 0, 0, 0, 0, 0], DOUBLES),
              mjc__ctrlLimited=("true", TOKEN), mjc__ctrlRange__min=(-1.0, DOUBLE),
              mjc__ctrlRange__max=(1.0, DOUBLE))  # fmt: skip
    _actuator(w, "servo", "/World/servo_joint", mjc__gear=([2.0, 0, 0, 0, 0, 0], DOUBLES),
              mjc__gainPrm=([50.0] + [0.0] * 9, DOUBLES),
              mjc__biasPrm=([0.0, -50.0, -5.0] + [0.0] * 7, DOUBLES),
              mjc__biasType=("affine", TOKEN), mjc__forceLimited=("true", TOKEN),
              mjc__forceRange__min=(-30.0, DOUBLE),
              mjc__forceRange__max=(30.0, DOUBLE))  # fmt: skip
    _actuator(w, "spinner", "/World/spinner_joint", mjc__gainPrm=([8.0] + [0.0] * 9, DOUBLES),
              mjc__biasPrm=([0.0, 0.0, -8.0] + [0.0] * 7, DOUBLES),
              mjc__biasType=("affine", TOKEN))  # fmt: skip
    _actuator(w, "muscle", "/World/muscle_joint", mjc__dynType=("muscle", TOKEN))
    _actuator(w, "both", "/World/both_joint")
    w.drive(joints["both"], "angular", stiffness=1.0)
    with caplog.at_level(logging.WARNING):
        parsed = _parse(w.save())
    builder = parsed["articulation_builders"][0]
    motor = _link(builder, "motor").joint_record.drive
    assert motor is not None
    assert (motor.mode, motor.force_limit) == ("effort", pytest.approx(2.0))
    servo = _link(builder, "servo").joint_record.drive
    assert servo is not None
    assert (servo.mode, servo.stiffness, servo.damping, servo.force_limit) == (
        "position", pytest.approx(200.0), pytest.approx(20.0), pytest.approx(60.0),
    )  # fmt: skip
    spinner = _link(builder, "spinner").joint_record.drive
    assert spinner is not None and (spinner.mode, spinner.damping) == ("velocity", 8.0)
    assert _link(builder, "muscle").joint_record.drive is None
    assert "actuator 'muscle' has activation dynamics" in caplog.text
    both = _link(builder, "both").joint_record.drive
    assert both is not None and both.stiffness == pytest.approx(180.0 / math.pi)
    assert "has a DriveAPI and an MjcActuator" in caplog.text
    assert [a.name for a in parsed["actuators"]] == [
        "motor",
        "servo",
        "spinner",
        "both",
    ]
    assert parsed["actuators"][0].ctrl_range == (-1.0, 1.0)


# ---------------------------------------------------------------------------- #
# Visuals, composition and initial state
# ---------------------------------------------------------------------------- #
def test_visuals(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    w = StageWriter(tmp_path / "visuals.usda")
    w.body("/World/b")
    w.cube("/World/b/collider", 0.2)
    guide = w.cube("/World/b/guide", 0.2, collider=False)
    UsdGeom.Imageable(guide).CreatePurposeAttr("guide")
    hidden = w.cube("/World/b/hidden", 0.2, collider=False)
    UsdGeom.Imageable(hidden).MakeInvisible()
    painted = w.sphere("/World/b/painted", 0.1, collider=False)
    UsdGeom.Gprim(painted).CreateDisplayColorAttr([Gf.Vec3f(0.1, 0.2, 0.3)])
    shaded = w.box_mesh("/World/b/shaded", (0, 0, 0), (0.1, 0.1, 0.1), collider=False)
    material = UsdShade.Material.Define(w.stage, "/World/Looks/blue")
    shader = UsdShade.Shader.Define(w.stage, "/World/Looks/blue/preview")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
        Gf.Vec3f(0.4, 0.5, 0.6)
    )
    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(0.5)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    mdl = UsdShade.Shader.Define(w.stage, "/World/Looks/blue/mdl")
    mdl.SetSourceAsset(Sdf.AssetPath("OmniPBR.mdl"), "mdl")
    material.CreateSurfaceOutput("mdl").ConnectToSource(mdl.ConnectableAPI(), "out")
    UsdShade.MaterialBindingAPI.Apply(shaded).Bind(material)
    only_mdl = UsdShade.Material.Define(w.stage, "/World/Looks/mdl_only")
    other = UsdShade.Shader.Define(w.stage, "/World/Looks/mdl_only/mdl")
    other.SetSourceAsset(Sdf.AssetPath("OmniPBR.mdl"), "mdl")
    only_mdl.CreateSurfaceOutput("mdl").ConnectToSource(other.ConnectableAPI(), "out")
    fallback = w.cube("/World/b/fallback", 0.1, collider=False)
    UsdGeom.Gprim(fallback).CreateDisplayColorAttr([Gf.Vec3f(0.7, 0.8, 0.9)])
    UsdShade.MaterialBindingAPI.Apply(fallback).Bind(only_mdl)
    with caplog.at_level(logging.WARNING):
        parsed = _parse(w.save())
    visuals = {r.name: r for r in _actor(parsed, "b").visual_records}
    assert sorted(visuals) == ["collider", "fallback", "painted", "shaded"]
    assert isinstance(visuals["collider"], BoxVisualRecord)
    assert visuals["collider"].material is None
    painted_record = visuals["painted"]
    assert isinstance(painted_record, SphereVisualRecord)
    np.testing.assert_allclose(
        painted_record.material.base_color,
        [*np.float32([0.1, 0.2, 0.3]), 1.0],  # type: ignore[union-attr]
    )
    shaded_record = visuals["shaded"]
    assert isinstance(shaded_record, MeshVisualRecord)
    np.testing.assert_allclose(
        shaded_record.material.base_color,
        [*np.float32([0.4, 0.5, 0.6]), 0.5],  # type: ignore[union-attr]
    )
    np.testing.assert_allclose(
        visuals["fallback"].material.base_color,
        [*np.float32([0.7, 0.8, 0.9]), 1.0],  # type: ignore[union-attr]
    )
    assert caplog.text.count("other than UsdPreviewSurface") == 1


def _records(parsed: ParsedUSDData) -> list[Any]:
    """Everything the builders of a parse hold, for comparing two parses."""
    out: list[Any] = []
    for key in ("actor_builders", "static_actor_builders", "kinematic_actor_builders"):
        for builder in parsed[key]:  # type: ignore[literal-required]
            out.append((builder.name, builder.initial_pose, builder.mass_properties))
            out.extend(
                _comparable(r)
                for r in builder.collision_records + builder.visual_records
            )
    for builder in parsed["articulation_builders"]:
        out.append((builder.name, builder.initial_pose))
        for link in builder.link_builders:
            out.append((link.link_name, link.joint_record, link.mass_properties))
            out.extend(
                _comparable(r) for r in link.collision_records + link.visual_records
            )
    return out


def _comparable(record: Any) -> Any:
    mesh = getattr(record, "mesh", None)
    if mesh is None:
        return record
    return (
        type(record),
        record.name,
        record.pose,
        mesh.vertices.tolist(),
        mesh.faces.tolist(),
    )


def test_composition_matches_the_flattened_stage(tmp_path: Path) -> None:
    part = StageWriter(tmp_path / "part.usda")
    part.body("/World/body", translate=(0.0, 0.0, 0.1))
    part.cube("/World/body/box", 0.1)
    part.save()
    floor = StageWriter(tmp_path / "floor.usda")
    floor.plane("/World/floor", 5.0, 5.0)
    floor.save()
    w = StageWriter(tmp_path / "scene.usda")
    w.stage.GetRootLayer().subLayerPaths.append("floor.usda")
    for name, kind, x in (("ref", "reference", 0.0), ("load", "payload", 1.0)):
        prim = w.xform(f"/World/{name}", translate=(x, 0.0, 0.0))
        if kind == "reference":
            prim.GetReferences().AddReference("part.usda", "/World/body")
        else:
            prim.GetPayloads().AddPayload("part.usda", "/World/body")
    for index in range(2):
        prim = w.xform(f"/World/instance{index}", translate=(2.0 + index, 0.0, 0.0))
        prim.GetReferences().AddReference("part.usda", "/World/body")
        prim.SetInstanceable(True)
    path = w.save()
    flat = tmp_path / "flat.usda"
    Usd.Stage.Open(path).Export(str(flat))
    composed = _parse(path)
    assert [b.name for b in composed["actor_builders"]] == [
        "ref", "load", "instance0", "instance1",
    ]  # fmt: skip
    assert _records(composed) == _records(_parse(str(flat)))


def test_initial_state_and_consistency_check(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    def robot(name: str, offset: float) -> str:
        w = StageWriter(tmp_path / f"{name}.usda")
        w.body("/World/base", articulation_root=True)
        w.cube("/World/base/box", 0.2)
        w.joint("Fixed", "/World/anchor", None, "/World/base")
        angle = 30.0
        w.body(
            "/World/arm",
            translate=(0.0, offset, 0.5),
            orient=axis_angle((0, 1, 0), angle),
        )
        w.cube("/World/arm/box", 0.1)
        hinge = w.joint("Revolute", "/World/hinge", "/World/base", "/World/arm", axis="Y",
                        pos0=(0.0, 0.0, 0.5))  # fmt: skip
        w.attr(hinge, "state:angular:physics:position", angle, FLOAT)
        w.body(
            "/World/finger",
            translate=(0.0, offset, 0.5),
            orient=axis_angle((0, 1, 0), angle),
        )
        w.cube("/World/finger/box", 0.05)
        slide = w.joint("Prismatic", "/World/slide", "/World/arm", "/World/finger", axis="X",
                        pos0=(0.0, 0.0, 0.0))  # fmt: skip
        w.attr(slide, "state:linear:physics:position", 0.0, FLOAT)
        return w.save()

    with caplog.at_level(logging.WARNING):
        good = _parse(robot("good", 0.0))
    assert good["initial_joint_positions"] == {
        "base": {"hinge": pytest.approx(math.radians(30.0), rel=RTOL), "slide": 0.0}
    }
    assert "place its bodies" not in caplog.text
    with caplog.at_level(logging.WARNING):
        _parse(robot("off", 0.01))
    assert "up to 0.01 m" in caplog.text


def test_load_applies_nonzero_joint_and_drive_state_in_each_world(
    tmp_path: Path,
) -> None:
    w = StageWriter(tmp_path / "state.usda", meters_per_unit=0.01)
    w.body("/World/base", articulation_root=True)
    w.cube("/World/base/box", 2.0)
    w.joint("Fixed", "/World/anchor", None, "/World/base")
    w.body("/World/arm", orient=axis_angle((0, 0, 1), 30.0))
    w.cube("/World/arm/box", 1.0)
    hinge = w.joint("Revolute", "/World/yaw", "/World/base", "/World/arm", axis="Z")
    w.attr(hinge, "state:angular:physics:position", 30.0, FLOAT)
    w.attr(hinge, "state:angular:physics:velocity", 15.0, FLOAT)
    w.drive(hinge, "angular", stiffness=2.0, damping=3.0)
    drive = UsdPhysics.DriveAPI(hinge, "angular")
    drive.CreateTargetPositionAttr(45.0)
    drive.CreateTargetVelocityAttr(-10.0)
    w.body("/World/carriage", translate=(0.0, 0.0, 20.0))
    w.cube("/World/carriage/box", 1.0)
    slide = w.joint(
        "Prismatic", "/World/slide", "/World/base", "/World/carriage", axis="Z"
    )
    w.attr(slide, "state:linear:physics:position", 20.0, FLOAT)
    w.attr(slide, "state:linear:physics:velocity", -2.0, FLOAT)
    w.drive(slide, "linear", stiffness=2.0, damping=3.0)
    drive = UsdPhysics.DriveAPI(slide, "linear")
    drive.CreateTargetPositionAttr(30.0)
    drive.CreateTargetVelocityAttr(5.0)

    sim = NewtonSim(num_envs=2, physics_device="cpu")
    scene = ManiSkillScene(physics_sim=sim, render_sim=sim)
    art = scene.create_usd_loader().load(w.save())
    sim.compile_physical_scene()
    try:
        for name, q, qd, target, velocity in (
            ("slide", 0.20, -0.02, 0.30, 0.05),
            (
                "yaw",
                math.radians(30),
                math.radians(15),
                math.radians(45),
                math.radians(-10),
            ),
        ):
            col = art.active_joints_map[name].active_index
            assert art.active_joints_map[name].drive_mode == "position_velocity"
            np.testing.assert_allclose(art.get_qpos().numpy()[:, col], q)
            np.testing.assert_allclose(art.get_qvel().numpy()[:, col], qd)
            np.testing.assert_allclose(art.get_drive_targets([name]).numpy(), target)
            np.testing.assert_allclose(
                art.get_drive_velocities([name]).numpy(), velocity
            )
    finally:
        sim.close()
