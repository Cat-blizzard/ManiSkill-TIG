# Verifies ArticulationBuilder bookkeeping and the validation run before any backend compiles it.

import pytest

from mani_skill.sim.core.builders.articulation import ArticulationBuilder, LinkBuilder
from mani_skill.sim.core.builders.records import (
    DriveRecord,
    FixedJointRecord,
    JointAxisRecord,
    MassPropertiesRecord,
    MultiAxisJointRecord,
    PoseRecord,
    PrismaticJointRecord,
    RevoluteJointRecord,
)
from mani_skill.sim.core.pose import Pose


def _chain(names: list[str]) -> tuple[ArticulationBuilder, list[LinkBuilder]]:
    """Build a root and a chain of massive revolute links."""
    builder = ArticulationBuilder()
    links: list[LinkBuilder] = []
    parent: LinkBuilder | None = None
    for index, name in enumerate(names):
        link = builder.create_link_builder(parent)
        link.set_name(name)
        link.set_mass_and_inertia(1.0, inertia=(0.1, 0.1, 0.1))
        if parent is not None:
            link.set_joint_properties(
                RevoluteJointRecord(name=f"j{index}", limits=(-1.0, 1.0))
            )
        links.append(link)
        parent = link
    return builder, links


def test_set_mass_and_inertia_records_principal_properties() -> None:
    builder, (root,) = _chain(["base"])
    root.set_mass_and_inertia(
        2.0, cmass_local_pose=Pose([1, 2, 3], [0, 0, 1, 0]), inertia=(1, 2, 3)
    )
    assert root.mass_properties == MassPropertiesRecord(
        mass=2.0,
        cmass_local_pose=PoseRecord(
            position=(1.0, 2.0, 3.0), orientation=(0.0, 0.0, 1.0, 0.0)
        ),
        inertia=(1.0, 2.0, 3.0),
    )
    with pytest.raises(ValueError):
        root.set_mass_and_inertia(-1.0)
    with pytest.raises(ValueError):
        root.set_mass_and_inertia(1.0, cmass_local_pose=Pose([[0, 0, 0], [1, 1, 1]]))
    builder.validate()


def test_root_choice_follows_the_root_record() -> None:
    builder, (root, _) = _chain(["base", "arm"])
    assert builder.resolve_fix_root_link(None) is False
    root.set_joint_properties(FixedJointRecord())
    assert builder.resolve_fix_root_link(None) is True
    assert builder.resolve_fix_root_link(False) is False


def test_validate_rejects_duplicate_names() -> None:
    builder, _ = _chain(["base", "base"])
    with pytest.raises(ValueError, match="duplicate link names"):
        builder.validate()


def test_validate_rejects_movable_links_without_mass() -> None:
    builder, (_, arm) = _chain(["base", "arm"])
    arm.mass_properties = None
    with pytest.raises(ValueError, match="no mass"):
        builder.validate(fix_root_link=True)

    # A massless link welded to a massive child is fine.
    tip = builder.create_link_builder(arm)
    tip.set_name("tip").set_joint_properties(FixedJointRecord(name="weld"))
    tip.set_mass_and_inertia(1.0, inertia=(0.1, 0.1, 0.1))
    builder.validate(fix_root_link=True)

    # A floating root must carry mass too.
    builder.link_builders[0].mass_properties = None
    with pytest.raises(ValueError, match="no mass"):
        builder.validate(fix_root_link=False)
    builder.validate(fix_root_link=True)


def test_validate_checks_mimic_records() -> None:
    builder, _ = _chain(["base", "a", "b", "c"])
    builder.add_mimic_joint("j2", "j1")
    builder.validate()

    builder.add_mimic_joint("j3", "j2")
    with pytest.raises(ValueError, match="cannot be mimicked"):
        builder.validate()

    builder.mimic_joint_records = []
    builder.add_mimic_joint("j2", "missing")
    with pytest.raises(ValueError, match="one degree of freedom"):
        builder.validate()

    builder.mimic_joint_records = []
    builder.add_mimic_joint("j2", "j1").add_mimic_joint("j2", "j3")
    with pytest.raises(ValueError, match="only one"):
        builder.validate()


def test_validate_checks_joint_records() -> None:
    builder, (_, arm) = _chain(["base", "arm"])
    arm.set_joint_properties(PrismaticJointRecord(name="slide", limits=(1.0, -1.0)))
    with pytest.raises(ValueError, match="invalid limits"):
        builder.validate()

    arm.set_joint_properties(
        FixedJointRecord(name="weld", drive=DriveRecord(mode="position"))
    )
    with pytest.raises(ValueError, match="no degree of freedom"):
        builder.validate()

    builder.link_builders[0].set_joint_properties(RevoluteJointRecord(name="bad_root"))
    with pytest.raises(ValueError, match="root link joint"):
        builder.validate()


def test_validate_checks_disabled_collision_pairs() -> None:
    builder, _ = _chain(["base", "arm"])
    builder.disable_collision_between("base", "arm")
    builder.validate()
    builder.disable_collision_between("base", "missing")
    with pytest.raises(ValueError, match="unknown link"):
        builder.validate()


def test_create_link_builder_requires_a_registered_parent() -> None:
    builder, _ = _chain(["base"])
    with pytest.raises(ValueError):
        builder.create_link_builder()
    other, (other_root,) = _chain(["other"])
    with pytest.raises(ValueError):
        builder.create_link_builder(other_root)
    assert other.link_builders == [other_root]


def test_build_needs_a_name() -> None:
    builder, _ = _chain(["base", "arm"])
    with pytest.raises(ValueError, match="name"):
        builder.build()


# ---------------------------------------------------------------------------- #
# Multi-axis joints
# ---------------------------------------------------------------------------- #
def _axis(name: str, kind: str, axis: tuple[float, float, float]) -> JointAxisRecord:
    return JointAxisRecord(name=name, kind=kind, axis=axis)  # pyright: ignore[reportArgumentType]


def _multi_axis(*axes: JointAxisRecord) -> ArticulationBuilder:
    builder, (_, link) = _chain(["base", "body"])
    link.set_joint_properties(MultiAxisJointRecord(name="d6", axes=axes))
    return builder


def test_multi_axis_joint_names_and_drives() -> None:
    builder = _multi_axis(
        _axis("x", "prismatic", (1.0, 0.0, 0.0)),
        _axis("z", "prismatic", (0.0, 0.0, 1.0)),
        _axis("ry", "revolute", (0.0, 1.0, 0.0)),
    )
    builder.validate()
    assert builder.movable_joint_names == ["x", "z", "ry"]
    assert builder.link_builders[1].joint_names == ["x", "z", "ry"]
    drive = DriveRecord(mode="position", stiffness=5.0)
    builder.set_joint_drive("z", drive)
    record = builder.link_builders[1].joint_record
    assert isinstance(record, MultiAxisJointRecord)
    assert [axis.drive for axis in record.axes] == [None, drive, None]
    with pytest.raises(KeyError):
        builder.set_joint_drive("d6", drive)


@pytest.mark.parametrize(
    ("axes", "match"),
    [
        ((), "has no axes"),
        (
            (
                _axis("r", "revolute", (0.0, 1.0, 0.0)),
                _axis("p", "prismatic", (1.0, 0.0, 0.0)),
            ),
            "prismatic axes before",
        ),
        (
            (
                _axis("a", "revolute", (1.0, 0.0, 0.0)),
                _axis("b", "revolute", (0.6, 0.8, 0.0)),
            ),
            "not orthogonal",
        ),
        ((_axis("a", "revolute", (1.0, 1.0, 0.0)),), "not a unit vector"),
        ((_axis("", "revolute", (1.0, 0.0, 0.0)),), "unnamed axis"),
        (
            (
                _axis("a", "revolute", (1.0, 0.0, 0.0)),
                _axis("a", "revolute", (0.0, 1.0, 0.0)),
            ),
            "duplicate joint names",
        ),
        (
            tuple(_axis(f"p{i}", "prismatic", (1.0, 0.0, 0.0)) for i in range(4)),
            "more than three",
        ),
    ],
)
def test_multi_axis_joint_validation(
    axes: tuple[JointAxisRecord, ...], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        _multi_axis(*axes).validate()


def test_multi_axis_joint_rejects_joint_level_properties_and_mimic() -> None:
    builder, (_, link) = _chain(["base", "body"])
    link.set_joint_properties(
        MultiAxisJointRecord(
            name="d6", damping=1.0, axes=(_axis("a", "revolute", (1.0, 0.0, 0.0)),)
        )
    )
    with pytest.raises(ValueError, match="sets damping; set it per axis"):
        builder.validate()

    builder, (_, link, tip) = _chain(["base", "body", "tip"])
    link.set_joint_properties(
        MultiAxisJointRecord(name="d6", axes=(_axis("a", "revolute", (1.0, 0.0, 0.0)),))
    )
    builder.add_mimic_joint("j2", "a")
    with pytest.raises(ValueError, match="not an axis of a multi-axis joint"):
        builder.validate()

    builder, (root, _) = _chain(["base", "body"])
    root.set_joint_properties(
        MultiAxisJointRecord(name="d6", axes=(_axis("a", "revolute", (1.0, 0.0, 0.0)),))
    )
    with pytest.raises(ValueError, match="root link joint"):
        builder.validate()


def test_joint_without_degree_of_freedom_rejects_a_spring() -> None:
    builder = ArticulationBuilder()
    root = builder.create_link_builder()
    root.set_name("root")
    child = builder.create_link_builder(root)
    child.set_name("child").set_joint_properties(
        FixedJointRecord(name="weld", spring_stiffness=1.0)
    )
    with pytest.raises(ValueError, match="no degree of freedom but has a spring"):
        builder.validate()
