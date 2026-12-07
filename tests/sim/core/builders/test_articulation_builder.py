# Verifies ArticulationBuilder bookkeeping and the validation run before any backend compiles it.

import pytest

from mani_skill.sim.core.builders.articulation import ArticulationBuilder, LinkBuilder
from mani_skill.sim.core.builders.records import (
    DriveRecord,
    FixedJointRecord,
    MassPropertiesRecord,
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
