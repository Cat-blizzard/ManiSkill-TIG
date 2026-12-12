# Verifies that the backend-agnostic URDF loader produces the expected link and joint records.

import hashlib
import math
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

import mani_skill
from mani_skill.sim.core.builders.articulation import ArticulationBuilder
from mani_skill.sim.core.builders.pose_math import quat_rotate, quat_to_matrix
from mani_skill.sim.core.builders.records import (
    BoxCollisionRecord,
    ConvexMeshCollisionRecord,
    CylinderCollisionRecord,
    FixedJointRecord,
    MeshVisualRecord,
    MimicJointRecord,
    MultipleConvexMeshCollisionRecord,
    PrismaticJointRecord,
    RevoluteJointRecord,
    UndefinedJointRecord,
)
from mani_skill.sim.core.loaders.urdf import URDFLoader

PANDA_URDF = (
    Path(mani_skill.__file__).parent / "assets" / "robots" / "panda" / "panda_v2.urdf"
)
PANDA_LINKS = [
    "panda_link0",
    "panda_link1",
    "panda_link2",
    "panda_link3",
    "panda_link4",
    "panda_link5",
    "panda_link6",
    "panda_link7",
    "panda_link8",
    "panda_hand",
    "panda_hand_tcp",
    "panda_leftfinger",
    "panda_leftfinger_pad",
    "panda_rightfinger",
    "panda_rightfinger_pad",
]
PANDA_ACTIVE_JOINTS = [f"panda_joint{i}" for i in range(1, 8)] + [
    "panda_finger_joint1",
    "panda_finger_joint2",
]


def _panda() -> ArticulationBuilder:
    return URDFLoader().load_file_as_articulation_builder(str(PANDA_URDF))


def _write(tmp_path: Path, body: str, name: str = "robot.urdf") -> str:
    path = tmp_path / name
    path.write_text(f'<?xml version="1.0"?>\n<robot name="test">\n{body}\n</robot>\n')
    return str(path)


_INERTIAL = (
    '<inertial><mass value="1"/>'
    '<inertia ixx="1" ixy="0" ixz="0" iyy="1" iyz="0" izz="1"/></inertial>'
)


def test_panda_links_and_joints_follow_depth_first_order() -> None:
    builder = _panda()

    assert builder.name == "panda"
    assert [link.link_name for link in builder.link_builders] == PANDA_LINKS
    active = [
        link.joint_name
        for link in builder.link_builders
        if isinstance(link.joint_record, (RevoluteJointRecord, PrismaticJointRecord))
    ]
    assert active == PANDA_ACTIVE_JOINTS
    root = builder.link_builders[0]
    assert root.parent is None
    assert isinstance(root.joint_record, FixedJointRecord)
    for link in builder.link_builders[1:]:
        assert link.parent is not None
        assert link.parent.index < link.index
    builder.validate()


def test_panda_mimic_srdf_and_drives() -> None:
    builder = _panda()

    assert builder.mimic_joint_records == [
        MimicJointRecord(
            joint="panda_finger_joint2",
            mimic="panda_finger_joint1",
            multiplier=1.0,
            offset=0.0,
        )
    ]
    pairs = {frozenset(pair) for pair in builder.disabled_collision_pairs}
    assert frozenset(("panda_hand", "panda_link7")) in pairs
    assert frozenset(("panda_leftfinger", "panda_rightfinger")) in pairs
    assert len(builder.disabled_collision_pairs) == 38

    joint1 = builder.link_builders[1].joint_record
    assert isinstance(joint1, RevoluteJointRecord)
    assert joint1.limits == pytest.approx((-2.8973, 2.8973))
    assert joint1.drive is not None
    assert joint1.drive.mode == "position"
    assert joint1.drive.force_limit == pytest.approx(87.0)
    assert joint1.velocity_limit == pytest.approx(2.175)
    assert joint1.damping == pytest.approx(0.003)
    finger = builder.link_builders[PANDA_LINKS.index("panda_rightfinger")].joint_record
    assert isinstance(finger, PrismaticJointRecord)
    assert finger.limits == pytest.approx((0.0, 0.04))


def test_panda_joint_frames_map_x_onto_the_urdf_axis() -> None:
    builder = _panda()
    by_name = {link.joint_name: link.joint_record for link in builder.link_builders}

    # panda_joint2: origin rpy (-pi/2, 0, 0), axis z.
    joint2 = by_name["panda_joint2"]
    x_in_child = quat_rotate(joint2.pose_in_child.orientation, (1.0, 0.0, 0.0))
    assert x_in_child == pytest.approx((0.0, 0.0, 1.0), abs=1e-12)
    x_in_parent = quat_rotate(joint2.pose_in_parent.orientation, (1.0, 0.0, 0.0))
    assert x_in_parent == pytest.approx((0.0, 1.0, 0.0), abs=1e-12)

    # panda_finger_joint2: axis (0, -1, 0), origin z = 0.0584.
    finger = by_name["panda_finger_joint2"]
    x_in_child = quat_rotate(finger.pose_in_child.orientation, (1.0, 0.0, 0.0))
    assert x_in_child == pytest.approx((0.0, -1.0, 0.0), abs=1e-12)
    assert finger.pose_in_parent.position == pytest.approx((0.0, 0.0, 0.0584))


def test_panda_mass_properties_reproduce_the_urdf_inertia() -> None:
    builder = _panda()
    link0 = builder.link_builders[0]
    properties = link0.mass_properties
    assert properties is not None
    assert properties.mass == pytest.approx(0.629769)
    assert properties.cmass_local_pose.position == pytest.approx(
        (-0.041018, -0.00014, 0.049974)
    )
    rotation = quat_to_matrix(properties.cmass_local_pose.orientation)
    tensor = rotation @ np.diag(properties.inertia) @ rotation.T
    expected = np.array(
        [
            [0.00315, 8.2904e-07, 0.00015],
            [8.2904e-07, 0.00388, 8.2299e-06],
            [0.00015, 8.2299e-06, 0.004285],
        ]
    )
    np.testing.assert_allclose(tensor, expected, rtol=0, atol=1e-12)

    # Massless fixed links keep no mass properties and no shapes.
    link8 = builder.link_builders[PANDA_LINKS.index("panda_link8")]
    assert link8.mass_properties is None
    assert link8.collision_records == []


def test_panda_shapes_resolve_mesh_paths() -> None:
    builder = _panda()
    link1 = builder.link_builders[1]
    assert len(link1.collision_records) == 1
    collision = link1.collision_records[0]
    assert isinstance(collision, ConvexMeshCollisionRecord)
    assert Path(collision.filename).is_file()
    assert collision.filename.endswith("meshes/collision/link1.stl")
    visual = link1.visual_records[0]
    assert isinstance(visual, MeshVisualRecord)
    assert Path(visual.filename).is_file()

    finger = builder.link_builders[PANDA_LINKS.index("panda_leftfinger")]
    assert len(finger.collision_records) == 4
    assert all(isinstance(r, BoxCollisionRecord) for r in finger.collision_records)
    first = cast(BoxCollisionRecord, finger.collision_records[0])
    assert first.half_size == pytest.approx((0.011, 0.0075, 0.01))


def test_multiple_convex_collisions_option() -> None:
    loader = URDFLoader()
    loader.load_multiple_collisions_from_file = True
    builder = loader.load_file_as_articulation_builder(str(PANDA_URDF))
    record = builder.link_builders[1].collision_records[0]
    assert isinstance(record, MultipleConvexMeshCollisionRecord)


def test_cylinder_is_rotated_from_z_to_the_record_x_axis(tmp_path: Path) -> None:
    urdf = _write(
        tmp_path,
        '<link name="base">' + _INERTIAL + "<collision>"
        '<origin xyz="1 2 3" rpy="0 0 0"/>'
        '<geometry><cylinder radius="0.1" length="0.4"/></geometry>'
        "</collision></link>",
    )
    parsed = URDFLoader().parse(urdf)
    assert parsed["articulation_builders"] == []
    (actor,) = parsed["actor_builders"]
    assert actor.name == "test-actor-0"
    (record,) = actor.collision_records
    assert isinstance(record, CylinderCollisionRecord)
    assert record.half_length == pytest.approx(0.2)
    assert record.pose.position == pytest.approx((1.0, 2.0, 3.0))
    record_x = quat_rotate(record.pose.orientation, (1.0, 0.0, 0.0))
    assert record_x == pytest.approx((0.0, 0.0, 1.0), abs=1e-12)


def test_floating_root_scale_and_package_paths(tmp_path: Path) -> None:
    (tmp_path / "pkg").mkdir()
    urdf = _write(
        tmp_path,
        '<link name="a">' + _INERTIAL + "<visual>"
        '<geometry><mesh filename="package://pkg/a.obj" scale="1 2 3"/></geometry>'
        "</visual></link>"
        '<link name="b">' + _INERTIAL + "</link>"
        '<joint name="slide" type="prismatic"><parent link="a"/><child link="b"/>'
        '<origin xyz="1 0 0"/><axis xyz="-1 0 0"/>'
        '<limit lower="-1" upper="2" effort="5" velocity="1"/></joint>',
    )
    loader = URDFLoader()
    loader.fix_root_link = False
    loader.scale = 2.0
    builder = loader.load_file_as_articulation_builder(urdf)

    root, child = builder.link_builders
    assert isinstance(root.joint_record, UndefinedJointRecord)
    visual = root.visual_records[0]
    assert isinstance(visual, MeshVisualRecord)
    assert visual.filename == str(tmp_path / "pkg" / "a.obj")
    assert visual.scale == pytest.approx((2.0, 4.0, 6.0))
    joint = child.joint_record
    assert isinstance(joint, PrismaticJointRecord)
    assert joint.limits == pytest.approx((-2.0, 4.0))
    assert joint.pose_in_parent.position == pytest.approx((2.0, 0.0, 0.0))
    # The axis -x is reached by a half turn about z.
    assert quat_rotate(joint.pose_in_child.orientation, (1.0, 0.0, 0.0)) == (
        pytest.approx((-1.0, 0.0, 0.0), abs=1e-12)
    )
    assert child.mass_properties is not None
    assert child.mass_properties.inertia == pytest.approx((4.0, 4.0, 4.0))


@pytest.mark.parametrize(
    "source,follower,expected_multiplier,expected_offset",
    [
        ("prismatic", "prismatic", 3.0, 0.04),
        ("continuous", "prismatic", 6.0, 0.04),
        ("prismatic", "continuous", 1.5, 0.02),
        ("continuous", "continuous", 3.0, 0.02),
    ],
)
def test_scaled_mimic_uses_each_joint_coordinate_unit(
    tmp_path: Path,
    source: str,
    follower: str,
    expected_multiplier: float,
    expected_offset: float,
) -> None:
    urdf = _write(
        tmp_path,
        "".join(f'<link name="{name}">{_INERTIAL}</link>' for name in "abc")
        + f'<joint name="a" type="{source}"><parent link="a"/><child link="b"/></joint>'
        + f'<joint name="b" type="{follower}"><parent link="b"/><child link="c"/>'
        + '<mimic joint="a" multiplier="3" offset="0.02"/></joint>',
    )
    loader = URDFLoader()
    loader.scale = 2.0
    (mimic,) = loader.load_file_as_articulation_builder(urdf).mimic_joint_records
    assert mimic.multiplier == pytest.approx(expected_multiplier)
    assert mimic.offset == pytest.approx(expected_offset)


def test_several_trees_become_several_articulations(tmp_path: Path) -> None:
    links = "".join(f'<link name="{name}">{_INERTIAL}</link>' for name in "abcd")
    joints = (
        '<joint name="j1" type="continuous"><parent link="a"/><child link="b"/></joint>'
        '<joint name="j2" type="fixed"><parent link="c"/><child link="d"/></joint>'
    )
    parsed = URDFLoader().parse(_write(tmp_path, links + joints))
    names = [builder.name for builder in parsed["articulation_builders"]]
    assert names == ["test-articulation-0", "test-articulation-1"]
    first = parsed["articulation_builders"][0]
    assert first.link_builders[1].joint_record.name == "j1"
    assert parsed["actor_builders"] == []


@pytest.mark.parametrize(
    ("body", "error"),
    [
        (
            '<link name="a"/><link name="b"/>'
            '<joint name="p" type="planar"><parent link="a"/><child link="b"/></joint>',
            NotImplementedError,
        ),
        (
            '<link name="a"/>'
            '<joint name="j" type="fixed"><parent link="a"/><child link="missing"/></joint>',
            ValueError,
        ),
        (
            '<link name="a"/><link name="b"/>'
            '<joint name="j1" type="fixed"><parent link="a"/><child link="b"/></joint>'
            '<joint name="j2" type="fixed"><parent link="b"/><child link="a"/></joint>',
            ValueError,
        ),
    ],
)
def test_invalid_urdf_is_rejected(tmp_path: Path, body: str, error: Any) -> None:
    with pytest.raises(error):
        URDFLoader().parse(_write(tmp_path, body))


def test_srdf_defaults_to_the_urdf_stem(tmp_path: Path) -> None:
    links = "".join(f'<link name="{name}">{_INERTIAL}</link>' for name in "abc")
    joints = (
        '<joint name="j1" type="continuous"><parent link="a"/><child link="b"/></joint>'
        '<joint name="j2" type="continuous"><parent link="b"/><child link="c"/></joint>'
    )
    urdf = _write(tmp_path, links + joints)
    (tmp_path / "robot.srdf").write_text(
        '<robot name="test"><disable_collisions link1="a" link2="c" reason="Never"/>'
        "</robot>"
    )
    builder = URDFLoader().load_file_as_articulation_builder(urdf)
    assert builder.disabled_collision_pairs == [("a", "c")]
    assert math.isinf(
        cast(Any, builder.link_builders[1].joint_record).drive.force_limit
    )


def test_hashes_follow_only_the_parsed_description_bytes(tmp_path: Path):
    src = tmp_path / "robot.urdf"
    srdf = src.with_suffix(".srdf")
    first = b'<robot name="sample"><link name="base"/></robot>\r\n'
    extra = b'<robot name="sample"/>'
    src.write_bytes(first)
    srdf.write_bytes(extra)
    loader = URDFLoader()
    loader.parse(str(src))
    src.write_bytes(first + b" ")
    srdf.unlink()
    assert loader.source_sha256 == {
        "urdf": hashlib.sha256(first).hexdigest(),
        "srdf": hashlib.sha256(extra).hexdigest(),
    }
    loader.parse(str(src))
    assert loader.source_sha256 == {
        "urdf": hashlib.sha256(src.read_bytes()).hexdigest()
    }
