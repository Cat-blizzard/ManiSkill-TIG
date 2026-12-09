# Oracle 1 of the MJCF import (design section 5): the records the loader writes must
# reproduce the MjModel that MuJoCo compiles from the same file, in float64. Covers the
# structure, forward kinematics at random joint positions, masses, joint settings,
# drives, geoms and meshes, collision masks and filters, couplings and keyframes.

import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from mani_skill.sim.core.builders.articulation import ArticulationBuilder, LinkBuilder
from mani_skill.sim.core.builders.records import (
    BoxCollisionRecord,
    CapsuleCollisionRecord,
    ConvexMeshCollisionRecord,
    CylinderCollisionRecord,
    EllipsoidCollisionRecord,
    FixedJointRecord,
    MeshVisualRecord,
    MultiAxisJointRecord,
    PoseRecord,
    PrismaticJointRecord,
    RevoluteJointRecord,
    SphereCollisionRecord,
)
from mani_skill.sim.core.loaders.mjcf import (
    INTERMEDIATE_MASS_FRACTION,
    MJCFLoader,
    ParsedMJCFData,
)

ASSETS = Path(__file__).parents[3] / "assets" / "mjcf"
FEATURES = ASSETS / "features.xml"

RTOL = 1e-12
"""Relative tolerance of numbers copied from the MjModel (design 5, oracle 1)."""
ATOL = 1e-10
"""Absolute tolerance [m, rad] of poses composed in float64 (design 5, oracle 1)."""
MESH_ATOL = 1e-7
"""Absolute tolerance [m] of mesh vertices: the MjModel stores them in float32, whose
rounding at the test meshes' 0.2 m is 1.5e-8 per coordinate."""

Frame = tuple[np.ndarray, Rotation]


def _frame(record: PoseRecord) -> Frame:
    return np.asarray(record.position, dtype=np.float64), Rotation.from_quat(
        record.orientation
    )


def _mul(a: Frame, b: Frame) -> Frame:
    return a[0] + a[1].apply(b[0]), a[1] * b[1]


def _inv(a: Frame) -> Frame:
    rotation = a[1].inv()
    return -rotation.apply(a[0]), rotation


def _motion(link: LinkBuilder, q: dict[str, float]) -> Frame:
    """Motion of a link's joint frame for the joint positions ``q``."""
    record = link.joint_record
    if isinstance(record, MultiAxisJointRecord):
        translation = np.zeros(3)
        rotation = Rotation.identity()
        for axis in record.axes:
            value = q[axis.name]
            if axis.kind == "prismatic":
                translation += np.asarray(axis.axis) * value
            else:
                rotation = rotation * Rotation.from_rotvec(
                    np.asarray(axis.axis) * value
                )
        return translation, rotation
    if isinstance(record, PrismaticJointRecord):
        return np.array([q[record.name], 0.0, 0.0]), Rotation.identity()
    if isinstance(record, FixedJointRecord) or record.name not in q:
        return np.zeros(3), Rotation.identity()
    return np.zeros(3), Rotation.from_rotvec([q[record.name], 0.0, 0.0])


def _link_poses(builder: ArticulationBuilder, q: dict[str, float]) -> dict[str, Frame]:
    """World pose of every link from the records, in float64."""
    poses: dict[str, Frame] = {}
    for link in builder.link_builders:
        if link.parent is None:
            poses[link.link_name] = _frame(builder.initial_pose)
            continue
        record = link.joint_record
        pose = _mul(
            _mul(poses[link.parent.link_name], _frame(record.pose_in_parent)),
            _motion(link, q),
        )
        poses[link.link_name] = _mul(pose, _inv(_frame(record.pose_in_child)))
    return poses


@pytest.fixture(scope="module")
def features() -> tuple[ParsedMJCFData, mujoco.MjModel]:
    return MJCFLoader().parse(str(FEATURES)), mujoco.MjModel.from_xml_path(
        str(FEATURES)
    )


def _articulation(parsed: ParsedMJCFData, name: str) -> ArticulationBuilder:
    return next(b for b in parsed["articulation_builders"] if b.name == name)


def _link(builder: ArticulationBuilder, name: str) -> LinkBuilder:
    return next(link for link in builder.link_builders if link.link_name == name)


def test_structure(features: tuple[ParsedMJCFData, mujoco.MjModel]) -> None:
    parsed, _ = features
    assert [b.name for b in parsed["articulation_builders"]] == ["base", "pendulum"]
    assert [b.name for b in parsed["actor_builders"]] == ["ball"]
    assert [b.name for b in parsed["kinematic_actor_builders"]] == ["target"]
    assert [b.name for b in parsed["static_actor_builders"]] == ["shelf", "world"]
    base = _articulation(parsed, "base")
    assert [link.link_name for link in base.link_builders] == [
        "base",
        "upper",
        "lower",
        "slider",
        "finger_a",
        "finger_b",
        "hip",
        "knee_body__knee_a",
        "knee_body",
        "sled",
    ]
    assert base.movable_joint_names == [
        "shoulder",
        "elbow",
        "slide",
        "finger_a",
        "finger_b",
        "hip_x",
        "hip_z",
        "hip_y",
        "knee_a",
        "knee_b",
        "sled_x",
        "sled_y",
        "sled_rot",
    ]
    hip = _link(base, "hip").joint_record
    assert isinstance(hip, MultiAxisJointRecord)
    assert [axis.kind for axis in hip.axes] == ["revolute"] * 3
    sled = _link(base, "sled").joint_record
    assert isinstance(sled, MultiAxisJointRecord)
    assert [axis.kind for axis in sled.axes] == ["prismatic", "prismatic", "revolute"]
    assert isinstance(_link(base, "knee_body").joint_record, RevoluteJointRecord)
    pendulum = _articulation(parsed, "pendulum")
    assert [link.link_name for link in pendulum.link_builders] == ["world", "pendulum"]
    assert isinstance(pendulum.link_builders[0].joint_record, FixedJointRecord)


def test_forward_kinematics_matches_mujoco(
    features: tuple[ParsedMJCFData, mujoco.MjModel],
) -> None:
    parsed, model = features
    data = mujoco.MjData(model)
    rng = np.random.default_rng(0)
    for _ in range(32):
        qpos = model.qpos0.copy()
        q: dict[str, float] = {}
        for joint in range(model.njnt):
            if model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_FREE:
                continue
            low, high = (
                model.jnt_range[joint] if model.jnt_limited[joint] else (-3.0, 3.0)
            )
            value = float(rng.uniform(low, high))
            qpos[model.jnt_qposadr[joint]] = value
            q[model.joint(joint).name] = value
        data.qpos[:] = qpos
        mujoco.mj_kinematics(model, data)
        for builder in parsed["articulation_builders"]:
            poses = _link_poses(builder, q)
            for name, (position, rotation) in poses.items():
                if name == "world" or "__" in name:
                    continue
                body = model.body(name).id
                np.testing.assert_allclose(
                    position, data.xpos[body], rtol=0.0, atol=ATOL
                )
                expected = Rotation.from_quat(np.roll(data.xquat[body], -1))
                assert (rotation.inv() * expected).magnitude() < ATOL, name


def test_masses_match_mujoco(features: tuple[ParsedMJCFData, mujoco.MjModel]) -> None:
    parsed, model = features
    base = _articulation(parsed, "base")
    for link in base.link_builders:
        if "__" in link.link_name:
            continue
        body = model.body(link.link_name).id
        props = link.mass_properties
        assert props is not None
        share = (
            1.0 - INTERMEDIATE_MASS_FRACTION if link.link_name == "knee_body" else 1.0
        )
        assert props.mass == pytest.approx(share * model.body_mass[body], rel=RTOL)
        np.testing.assert_allclose(
            props.inertia, share * model.body_inertia[body], rtol=RTOL, atol=0.0
        )
        np.testing.assert_allclose(
            props.cmass_local_pose.position, model.body_ipos[body], rtol=0.0, atol=ATOL
        )
    knee = model.body("knee_body").id
    split = _link(base, "knee_body__knee_a").mass_properties
    assert split is not None
    assert split.mass == pytest.approx(
        INTERMEDIATE_MASS_FRACTION * model.body_mass[knee], rel=RTOL
    )
    assert _link(base, "hip").disable_gravity


def _joint_settings(base: ArticulationBuilder) -> dict[str, Any]:
    settings: dict[str, Any] = {}
    for link in base.link_builders:
        record = link.joint_record
        if isinstance(record, MultiAxisJointRecord):
            for axis in record.axes:
                settings[axis.name] = axis
        elif not isinstance(record, FixedJointRecord):
            settings[record.name] = record
    return settings


def test_joint_settings_match_mujoco(
    features: tuple[ParsedMJCFData, mujoco.MjModel],
) -> None:
    parsed, model = features
    settings = _joint_settings(_articulation(parsed, "base"))
    for name, record in settings.items():
        joint = model.joint(name).id
        dof = model.jnt_dofadr[joint]
        assert record.damping == pytest.approx(model.dof_damping[dof], rel=RTOL)
        assert record.armature == pytest.approx(model.dof_armature[dof], rel=RTOL)
        assert record.friction == pytest.approx(model.dof_frictionloss[dof], rel=RTOL)
        assert record.spring_stiffness == pytest.approx(
            model.jnt_stiffness[joint], rel=RTOL
        )
        assert record.spring_rest == pytest.approx(
            model.qpos_spring[model.jnt_qposadr[joint]], rel=RTOL, abs=ATOL
        )
        assert record.limits == pytest.approx(tuple(model.jnt_range[joint]), rel=RTOL)
        assert record.engine_params["mujoco:solreflimit"] == pytest.approx(
            tuple(model.jnt_solref[joint]), rel=RTOL
        )
        assert record.engine_params["mujoco:limit_margin"] == pytest.approx(
            model.jnt_margin[joint], rel=RTOL
        )
    assert settings["elbow"].spring_rest == pytest.approx(math.radians(20.0), rel=RTOL)
    assert settings["elbow"].engine_params["mujoco:solreflimit"] == (0.05, 0.8)


def test_drives_follow_the_actuators(
    features: tuple[ParsedMJCFData, mujoco.MjModel],
) -> None:
    parsed, _ = features
    settings = _joint_settings(_articulation(parsed, "base"))
    shoulder = settings["shoulder"].drive
    assert (shoulder.mode, shoulder.stiffness, shoulder.damping) == (
        "position",
        100.0,
        5.0,
    )
    assert shoulder.force_limit == 30.0
    elbow = settings["elbow"].drive
    assert (elbow.mode, elbow.stiffness, elbow.damping) == ("velocity", 0.0, 10.0)
    slide = settings["slide"].drive
    assert (slide.mode, slide.force_limit) == ("effort", 10.0)
    finger = settings["finger_a"].drive
    assert finger.mode == "position"
    assert finger.stiffness == pytest.approx(0.25 * 200.0, rel=RTOL)
    assert finger.damping == pytest.approx(0.25 * 10.0, rel=RTOL)
    assert settings["hip_x"].drive.stiffness == 50.0
    assert settings["hip_z"].drive is None
    assert [a.name for a in parsed["actuators"]] == [
        "shoulder_pos",
        "elbow_vel",
        "slide_motor",
        "finger_general",
        "hip_x_pos",
    ]


def _geom_frame(model: mujoco.MjModel, geom: int) -> Frame:
    return np.asarray(model.geom_pos[geom]), Rotation.from_quat(
        np.roll(model.geom_quat[geom], -1)
    )


def test_geoms_match_mujoco(features: tuple[ParsedMJCFData, mujoco.MjModel]) -> None:
    parsed, model = features
    base = _articulation(parsed, "base")
    capsule = _link(base, "upper").collision_records[0]
    assert isinstance(capsule, CapsuleCollisionRecord)
    geom = model.geom("upper_geom").id
    assert (capsule.radius, capsule.half_length) == pytest.approx(
        tuple(model.geom_size[geom][:2]), rel=RTOL
    )
    # The record's x-axis is MuJoCo's z-axis of the capsule.
    position, rotation = _frame(capsule.pose)
    expected_position, expected_rotation = _geom_frame(model, geom)
    np.testing.assert_allclose(position, expected_position, rtol=0.0, atol=ATOL)
    np.testing.assert_allclose(
        rotation.apply([1.0, 0.0, 0.0]),
        expected_rotation.apply([0.0, 0.0, 1.0]),
        rtol=0.0,
        atol=ATOL,
    )
    assert isinstance(
        _link(base, "lower").collision_records[0], CylinderCollisionRecord
    )
    assert isinstance(_link(base, "finger_a").collision_records[0], BoxCollisionRecord)
    assert isinstance(_link(base, "hip").collision_records[0], SphereCollisionRecord)

    ellipsoid = _link(base, "slider").collision_records[0]
    assert isinstance(ellipsoid, EllipsoidCollisionRecord)
    assert ellipsoid.radii == tuple(model.geom_size[model.geom("slider_geom").id])
    # An ellipsoid is drawn as an icosphere on the ellipsoid; mesh collisions carry the
    # compiled vertices in the geom frame.
    drawn = _link(base, "slider").visual_records[0]
    assert isinstance(drawn, MeshVisualRecord) and drawn.mesh is not None
    np.testing.assert_allclose(
        ((drawn.mesh.vertices / ellipsoid.radii) ** 2).sum(axis=1), 1.0, rtol=1e-9
    )
    for link_name, geom_name in (
        ("finger_b", "finger_b_geom"),
        ("knee_body", "knee_geom"),
    ):
        record = _link(base, link_name).collision_records[0]
        assert isinstance(record, ConvexMeshCollisionRecord) and record.mesh is not None
        mesh = model.geom_dataid[model.geom(geom_name).id]
        start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        np.testing.assert_array_equal(
            record.mesh.vertices, model.mesh_vert[start : start + count]
        )

    # A mesh file keeps its file and scale; the visual pose undoes MuJoCo's recentring.
    visual = next(
        v
        for v in _link(base, "knee_body").visual_records
        if isinstance(v, MeshVisualRecord)
    )
    assert visual.filename.endswith("prism.obj")
    file_vertices = np.loadtxt(ASSETS / "prism.obj", usecols=(1, 2, 3), max_rows=6)
    placed = _mul(_frame(visual.pose), (np.zeros(3), Rotation.identity()))
    in_link = placed[1].apply(file_vertices * np.asarray(visual.scale)) + placed[0]
    geom = model.geom("knee_geom").id
    mesh = model.geom_dataid[geom]
    start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
    compiled = model.mesh_vert[start : start + count]
    frame = _geom_frame(model, geom)
    expected = frame[1].apply(compiled) + frame[0]
    # MuJoCo keeps the file's vertex order for a mesh without duplicate vertices.
    np.testing.assert_allclose(in_link, expected, rtol=0.0, atol=MESH_ATOL)

    # Group 3 is not shown; a geom with both masks zero has no collision.
    pendulum = _link(_articulation(parsed, "pendulum"), "pendulum")
    assert len(pendulum.collision_records) == 2
    assert len(pendulum.visual_records) == 1
    target = parsed["kinematic_actor_builders"][0]
    assert target.collision_records == [] and len(target.visual_records) == 1


def test_collision_masks_and_contact_parameters(
    features: tuple[ParsedMJCFData, mujoco.MjModel],
) -> None:
    parsed, model = features
    world = next(b for b in parsed["static_actor_builders"] if b.name == "world")
    wall = next(r for r in world.collision_records if r.name == "wall")
    assert (wall.collision_type, wall.collision_affinity) == (2, 2)
    base = _articulation(parsed, "base")
    slider = _link(base, "slider").collision_records[0]
    assert (slider.collision_type, slider.collision_affinity) == (1, 3)
    ball = parsed["actor_builders"][0].collision_records[0]
    geom = model.geom("ball_geom").id
    params = ball.engine_params
    assert params["mujoco:solref"] == pytest.approx(
        tuple(model.geom_solref[geom]), rel=RTOL
    )
    assert params["mujoco:solimp"] == pytest.approx(
        tuple(model.geom_solimp[geom]), rel=RTOL
    )
    assert params["mujoco:margin"] == pytest.approx(0.002, rel=RTOL)
    assert params["mujoco:gap"] == pytest.approx(0.001, rel=RTOL)
    assert params["mujoco:condim"] == 3
    assert params["mujoco:friction_torsional"] == pytest.approx(0.01, rel=RTOL)
    assert params["mujoco:friction_rolling"] == pytest.approx(0.001, rel=RTOL)
    assert ball.material.static_friction == pytest.approx(0.8, rel=RTOL)


def test_collision_filters_follow_mujoco(
    features: tuple[ParsedMJCFData, mujoco.MjModel],
) -> None:
    parsed, _ = features
    pairs = {
        frozenset(pair)
        for pair in _articulation(parsed, "base").disabled_collision_pairs
    }
    # MuJoCo filters a body against its parent's weld group unless that group is the
    # world's: base is welded to the world, so base and its children may touch. The
    # intermediate link of knee_body has no geoms; its body still filters against hip.
    # The <exclude> adds base and hip.
    assert pairs == {
        frozenset(("base", "hip")),
        frozenset(("upper", "lower")),
        frozenset(("lower", "slider")),
        frozenset(("slider", "finger_a")),
        frozenset(("slider", "finger_b")),
        frozenset(("hip", "knee_body")),
    }


def test_mimic_and_keyframe(features: tuple[ParsedMJCFData, mujoco.MjModel]) -> None:
    parsed, model = features
    base = _articulation(parsed, "base")
    (mimic,) = base.mimic_joint_records
    assert (mimic.joint, mimic.mimic, mimic.multiplier, mimic.offset) == (
        "finger_b",
        "finger_a",
        1.0,
        0.0,
    )
    key = parsed["keyframes"]["home"]
    qpos = model.key_qpos[model.key("home").id]
    expected = [
        qpos[model.jnt_qposadr[model.joint(name).id]]
        for name in base.movable_joint_names
    ]
    np.testing.assert_array_equal(key.qpos["base"], expected)
    np.testing.assert_array_equal(key.qpos["pendulum"], [0.5])
    ball = key.root_poses["ball"]
    assert ball.position == (-1.0, 0.0, 0.4)
    assert ball.orientation == (0.0, 0.0, 0.0, 1.0)


def test_visual_colours_follow_mujoco(tmp_path: Path) -> None:
    path = tmp_path / "colours.xml"
    path.write_text(
        '<mujoco><asset><material name="red" rgba="1 0 0 1"/></asset><worldbody>'
        '<geom name="plain" type="sphere" size="0.1"/>'
        '<geom name="own" type="sphere" size="0.1" pos="1 0 0" rgba="0 1 0 1"/>'
        '<geom name="painted" type="sphere" size="0.1" pos="2 0 0" material="red"/>'
        '<geom name="both" type="sphere" size="0.1" pos="3 0 0" material="red" '
        'rgba="0 0 1 0.5"/>'
        "</worldbody></mujoco>"
    )
    (world,) = MJCFLoader().parse(str(path))["static_actor_builders"]
    colours = {
        record.name: getattr(record.material, "base_color", None)
        for record in world.visual_records
    }
    # A geom's own rgba wins over its material's unless it is MuJoCo's default.
    assert colours == {
        "plain": (0.5, 0.5, 0.5, 1.0),
        "own": (0.0, 1.0, 0.0, 1.0),
        "painted": (1.0, 0.0, 0.0, 1.0),
        "both": (0.0, 0.0, 1.0, 0.5),
    }
