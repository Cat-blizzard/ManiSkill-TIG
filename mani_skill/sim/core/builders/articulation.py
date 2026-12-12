# Defines backend-agnostic articulation and link construction APIs.

from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING, Self, cast

from mani_skill.sim.core.builders.actor import ActorBuilder
from mani_skill.sim.core.builders.records import (
    ContinuousJointRecord,
    DriveRecord,
    FixedJointRecord,
    JointAxisRecord,
    JointRecord,
    MimicJointRecord,
    MultiAxisJointRecord,
    PlaneCollisionRecord,
    PoseRecord,
    PrismaticJointRecord,
    RevoluteJointRecord,
    RevoluteUnwrappedJointRecord,
    UndefinedJointRecord,
)
from mani_skill.sim.core.builders.utils import pose_to_record, validate_pose
from mani_skill.sim.core.pose import Pose

if TYPE_CHECKING:
    from mani_skill.envs.scene import ManiSkillScene
    from mani_skill.sim.core.entities.articulation import Articulation

MOVABLE_JOINT_RECORDS = (
    RevoluteJointRecord,
    RevoluteUnwrappedJointRecord,
    ContinuousJointRecord,
    PrismaticJointRecord,
)
"""Joint record types with one degree of freedom."""

AXIS_TOLERANCE = 1e-9
"""Tolerance on the unit length and the orthogonality of multi-axis joint axes."""


class LinkBuilder(ActorBuilder):
    """A class for programmatically creating an articulation link. It's a light wrapper
    around ActorBuilder that adds joint-specific functionality.
    """

    def __init__(
        self,
        index: int,
        parent: LinkBuilder | None,
        scene: ManiSkillScene | None = None,
    ) -> None:
        """Initialize an empty articulation link description.

        Args:
            index: Stable index of this link within its articulation.
            parent: Parent link, or ``None`` for the root link.
            scene: Scene that will eventually coordinate backend compilation.
        """
        super().__init__(scene=scene)
        self.index = index
        self.parent = parent
        self.joint_record: JointRecord = UndefinedJointRecord()
        self.disable_gravity = False
        """Whether gravity is compensated for this link, as ManiSkill does for robots."""

    def set_joint_name(self, name: str) -> Self:
        """Set the current joint record's name.

        Args:
            name: Joint name to store.

        Returns:
            This builder.
        """
        self.joint_record = replace(self.joint_record, name=name)
        return self

    def set_joint_properties(self, joint_record: JointRecord) -> Self:
        """Replace this link's joint description with a typed record.

        Args:
            joint_record: Typed joint record connecting this link to its parent.

        Returns:
            This builder.
        """
        self.joint_record = joint_record
        return self

    def set_disable_gravity(self, disable_gravity: bool = True) -> Self:
        """Choose whether gravity acts on this link.

        Args:
            disable_gravity: True to compensate gravity for this link.

        Returns:
            This builder.
        """
        self.disable_gravity = disable_gravity
        return self

    @property
    def link_name(self) -> str:
        """The link name, or ``link_<index>`` when no name is set."""
        return self.name or f"link_{self.index}"

    @property
    def joint_name(self) -> str:
        """The incoming joint record name, or ``joint_<index>`` when no name is set.

        A multi-axis joint record is not a joint of the built articulation; its axes are.
        """
        return self.joint_record.name or f"joint_{self.index}"

    @property
    def joint_names(self) -> list[str]:
        """Names of the articulation joints into this link, in qpos order.

        One name for a single joint record, one per axis for a multi-axis record.
        """
        record = self.joint_record
        if isinstance(record, MultiAxisJointRecord):
            return [axis.name for axis in record.axes]
        return [self.joint_name]

    @property
    def movable_joint_names(self) -> list[str]:
        """Names of the joints into this link that have a degree of freedom."""
        record = self.joint_record
        if isinstance(record, MultiAxisJointRecord):
            return [axis.name for axis in record.axes]
        if isinstance(record, MOVABLE_JOINT_RECORDS):
            return [self.joint_name]
        return []

    def set_joint_drive(self, name: str, drive: DriveRecord | None) -> Self:
        """Replace the drive of one movable joint into this link.

        Args:
            name: Joint name, or axis name of a multi-axis joint.
            drive: New drive, or None for no drive.

        Returns:
            This builder.

        Raises:
            KeyError: If no movable joint into this link has that name.
        """
        record = self.joint_record
        if isinstance(record, MultiAxisJointRecord):
            if name not in [axis.name for axis in record.axes]:
                raise KeyError(name)
            axes = tuple(
                replace(axis, drive=drive) if axis.name == name else axis
                for axis in record.axes
            )
            self.joint_record = replace(record, axes=axes)
        elif isinstance(record, MOVABLE_JOINT_RECORDS) and name == self.joint_name:
            self.joint_record = replace(record, drive=drive)
        else:
            raise KeyError(name)
        return self

    @property
    def has_mass(self) -> bool:
        """Whether this link has mass of its own, explicit or from dense collisions."""
        if self.mass_properties is not None:
            return self.mass_properties.mass > 0.0
        return any(
            getattr(record, "density", 0.0) > 0.0
            for record in self.collision_records
            if not isinstance(record, PlaneCollisionRecord)
        )

    def validate(self) -> None:
        """Validate whether the joint record is valid for this link position.

        Raises:
            ValueError: If a root has a movable joint, a child has an undefined joint, a
                joint without a degree of freedom has a drive, or limits are reversed.
        """
        record = self.joint_record
        if self.parent is None:
            if not isinstance(record, (UndefinedJointRecord, FixedJointRecord)):
                raise ValueError("the root link joint must be undefined or fixed")
        elif isinstance(record, UndefinedJointRecord):
            raise ValueError("a non-root link must define its joint type")
        if isinstance(record, MultiAxisJointRecord):
            self._validate_axes(record)
        elif not isinstance(record, MOVABLE_JOINT_RECORDS):
            if record.drive is not None and record.drive.mode != "none":
                raise ValueError(
                    f"joint {self.joint_name!r} has no degree of freedom but has a drive"
                )
            if record.spring_stiffness != 0.0 or record.spring_rest != 0.0:
                raise ValueError(
                    f"joint {self.joint_name!r} has no degree of freedom but has a spring"
                )
            if record.limit_response is not None:
                raise ValueError(
                    f"joint {self.joint_name!r} has no degree of freedom but has a limit response"
                )
            if record.engine_params:
                raise ValueError(
                    f"joint {self.joint_name!r} has no degree of freedom but has engine "
                    "parameters"
                )
        elif isinstance(
            record,
            (RevoluteJointRecord, RevoluteUnwrappedJointRecord, PrismaticJointRecord),
        ):
            lower, upper = record.limits
            if math.isnan(lower) or math.isnan(upper) or lower > upper:
                raise ValueError(
                    f"joint {self.joint_name!r} has invalid limits {record.limits}"
                )

    def _validate_axes(self, record: MultiAxisJointRecord) -> None:
        """Check that a multi-axis joint is one every backend represents exactly.

        Raises:
            ValueError: If the axes are missing, out of order, not unit length, not
                orthogonal (revolute), unnamed, have invalid limits, or if joint-level
                properties are set.
        """
        if not record.axes:
            raise ValueError(f"multi-axis joint {self.joint_name!r} has no axes")
        default = MultiAxisJointRecord()
        for field in (
            "friction",
            "damping",
            "armature",
            "velocity_limit",
            "spring_stiffness",
            "spring_rest",
            "limit_response",
            "drive",
            "engine_params",
        ):
            if getattr(record, field) != getattr(default, field):
                raise ValueError(
                    f"multi-axis joint {self.joint_name!r} sets {field}; set it per axis"
                )
        kinds = [axis.kind for axis in record.axes]
        prismatic = kinds.count("prismatic")
        if kinds != ["prismatic"] * prismatic + ["revolute"] * (len(kinds) - prismatic):
            raise ValueError(
                f"multi-axis joint {self.joint_name!r} must list its prismatic axes "
                f"before its revolute axes: {kinds}"
            )
        if prismatic > 3 or len(kinds) - prismatic > 3:
            raise ValueError(
                f"multi-axis joint {self.joint_name!r} has more than three axes of a kind"
            )
        revolute: list[JointAxisRecord] = []
        for axis in record.axes:
            if not axis.name:
                raise ValueError(
                    f"multi-axis joint {self.joint_name!r} has an unnamed axis"
                )
            norm = math.sqrt(sum(value * value for value in axis.axis))
            if not abs(norm - 1.0) <= AXIS_TOLERANCE:
                raise ValueError(
                    f"axis {axis.name!r} has direction {axis.axis}, not a unit vector"
                )
            lower, upper = axis.limits
            if math.isnan(lower) or math.isnan(upper) or lower > upper:
                raise ValueError(f"axis {axis.name!r} has invalid limits {axis.limits}")
            if axis.kind == "revolute":
                for other in revolute:
                    dot = sum(a * b for a, b in zip(axis.axis, other.axis))
                    if abs(dot) > AXIS_TOLERANCE:
                        raise ValueError(
                            f"revolute axes {other.name!r} and {axis.name!r} are not "
                            "orthogonal"
                        )
                revolute.append(axis)


class ArticulationBuilder:
    """A class for programmatically creating an Articulation."""

    def __init__(self, scene: ManiSkillScene | None = None) -> None:
        """Initialize an empty articulation description.
        Args:
            scene: ManiSkillScene this articulation will be built in and managed by.
        """
        self.scene = scene
        """The ManiSkillScene this articulation will be built in and managed by."""
        self.initial_pose = PoseRecord()
        """The initial world pose of the articulation."""
        self.initial_joint_positions: dict[str, float] = {}
        """Initial coordinates of named active joints, in metres or radians."""
        self.initial_joint_velocities: dict[str, float] = {}
        """Initial speeds of named active joints, in metres/s or radians/s."""
        self.link_builders: list[LinkBuilder] = []
        """The link builders of the articulation."""
        self.mimic_joint_records: list[MimicJointRecord] = []
        """The mimic joint records of the articulation."""
        self.name = ""
        """The name of the articulation once built."""
        self.scene_idxs: list[int] | None = None
        """The scene indices of the articulation. If None, it is built in every parallel
        environment."""
        self.disable_self_collisions = False
        """Whether links of this articulation never collide with each other."""
        self.disabled_collision_pairs: list[tuple[str, str]] = []
        """Pairs of link names that never collide with each other (e.g. from an SRDF)."""

    def set_name(self, name: str) -> Self:
        """Set the name of the articulation once built.

        Args:
            name: Articulation name.

        Returns:
            This builder.
        """
        self.name = name
        return self

    def set_scene_idxs(self, scene_idxs: list[int] | None) -> Self:
        """Restrict this articulation to selected parallel scene indices.

        Args:
            scene_idxs: Parallel scene IDs, or None for every environment.

        Returns:
            This builder.
        """
        self.scene_idxs = None if scene_idxs is None else list(scene_idxs)
        return self

    @validate_pose
    def set_initial_pose(self, pose: Pose) -> Self:
        """Set the articulation's initial world pose.

        Args:
            pose: Initial world pose.

        Raises:
            TypeError: If pose is not a Pose object.
            ValueError: If pose has a batch size other than 1.

        Returns:
            This builder.
        """
        self.initial_pose = pose_to_record(pose)
        return self

    def create_link_builder(self, parent: LinkBuilder | None = None) -> LinkBuilder:
        """Create and register a link builder.

        Args:
            parent: Existing parent link, or ``None`` when creating the root.

        Returns:
            The new link builder.

        Raises:
            ValueError: If the root already exists or the parent is not registered.
        """
        if self.link_builders and parent is None:
            raise ValueError("only the first articulation link can omit its parent")
        if parent is not None and parent not in self.link_builders:
            raise ValueError("the parent link must belong to this articulation builder")

        link_builder = LinkBuilder(
            index=len(self.link_builders),
            parent=parent,
            scene=self.scene,
        )
        self.link_builders.append(link_builder)
        return link_builder

    def add_mimic_joint(
        self,
        joint: str,
        mimic: str,
        *,
        multiplier: float = 1.0,
        offset: float = 0.0,
    ) -> Self:
        """Record a linear mimic relationship between two joints.

        Args:
            joint: Name of the joint that follows another joint.
            mimic: Name of the joint being followed.
            multiplier: Scale applied to the source joint position.
            offset: Offset added after scaling.

        Returns:
            This builder.
        """
        self.mimic_joint_records.append(
            MimicJointRecord(
                joint=joint,
                mimic=mimic,
                multiplier=multiplier,
                offset=offset,
            )
        )
        return self

    def disable_collision_between(self, link1: str, link2: str) -> Self:
        """Never collide two links of this articulation with each other.

        Args:
            link1: Name of the first link.
            link2: Name of the second link.

        Returns:
            This builder.
        """
        self.disabled_collision_pairs.append((link1, link2))
        return self

    @property
    def movable_joint_names(self) -> list[str]:
        """Names of the joints with a degree of freedom, in qpos order."""
        return [
            name for link in self.link_builders for name in link.movable_joint_names
        ]

    def set_joint_drive(self, name: str, drive: DriveRecord | None) -> Self:
        """Replace the drive of a movable joint (or axis of a multi-axis joint).

        Args:
            name: Joint name.
            drive: New drive, or None for no drive.

        Returns:
            This builder.

        Raises:
            KeyError: If no movable joint has that name.
        """
        for link in self.link_builders:
            if name in link.movable_joint_names:
                link.set_joint_drive(name, drive)
                return self
        raise KeyError(name)

    def resolve_fix_root_link(self, fix_root_link: bool | None) -> bool:
        """Decide whether the root link is fixed to the world.

        Args:
            fix_root_link: Explicit choice, or None to follow the root joint record.

        Returns:
            True if the root is fixed.
        """
        if fix_root_link is not None:
            return fix_root_link
        return isinstance(self.link_builders[0].joint_record, FixedJointRecord)

    def validate(self, fix_root_link: bool | None = None) -> None:
        """Check that the description can be compiled by every backend.

        Args:
            fix_root_link: Root choice that will be used to build, or None to follow the
                root joint record.

        Raises:
            ValueError: If the description is inconsistent.
        """
        if not self.link_builders:
            raise ValueError("an articulation needs at least one link")
        for link_builder in self.link_builders:
            link_builder.validate()

        link_names = [link.link_name for link in self.link_builders]
        joint_names = [name for link in self.link_builders for name in link.joint_names]
        for kind, names in (("link", link_names), ("joint", joint_names)):
            duplicates = sorted({name for name in names if names.count(name) > 1})
            if duplicates:
                raise ValueError(f"duplicate {kind} names: {duplicates}")

        links_by_joint = {link.joint_name: link for link in self.link_builders}
        followers = {record.joint for record in self.mimic_joint_records}
        for record in self.mimic_joint_records:
            for name in (record.joint, record.mimic):
                link = links_by_joint.get(name)
                if link is None or not isinstance(
                    link.joint_record, MOVABLE_JOINT_RECORDS
                ):
                    raise ValueError(
                        f"mimic joint {name!r} must name a single joint with one degree "
                        "of freedom, not an axis of a multi-axis joint"
                    )
            if record.joint == record.mimic:
                raise ValueError(f"joint {record.joint!r} cannot mimic itself")
            if record.mimic in followers:
                raise ValueError(
                    f"joint {record.mimic!r} follows another joint and cannot be mimicked"
                )
        if len(followers) != len(self.mimic_joint_records):
            raise ValueError("a joint can follow only one other joint")

        for link1, link2 in self.disabled_collision_pairs:
            for name in (link1, link2):
                if name not in link_names:
                    raise ValueError(
                        f"unknown link {name!r} in a disabled collision pair"
                    )

        self._validate_masses(self.resolve_fix_root_link(fix_root_link))

    def _validate_masses(self, fix_root_link: bool) -> None:
        """Require mass on every body that can move.

        A body can move if its incoming joint has a degree of freedom, or if it is a
        floating root. Links attached through fixed joints move with their parent, so the
        mass of a whole fixed-joint group counts.

        Args:
            fix_root_link: Whether the root is fixed to the world.

        Raises:
            ValueError: If a movable group has no mass.
        """
        children: dict[int, list[LinkBuilder]] = {}
        for link in self.link_builders:
            if link.parent is not None:
                children.setdefault(link.parent.index, []).append(link)

        def group_has_mass(link: LinkBuilder) -> bool:
            if link.has_mass:
                return True
            return any(
                group_has_mass(child)
                for child in children.get(link.index, [])
                if isinstance(child.joint_record, FixedJointRecord)
            )

        for link in self.link_builders:
            movable = isinstance(
                link.joint_record, (*MOVABLE_JOINT_RECORDS, MultiAxisJointRecord)
            ) or (link.parent is None and not fix_root_link)
            if movable and not group_has_mass(link):
                raise ValueError(
                    f"link {link.link_name!r} can move but has no mass; set its mass "
                    "properties or give it a collision shape with a positive density"
                )

    def build(
        self,
        name: str = "",
        *,
        fix_root_link: bool | None = None,
        build_mimic_joints: bool = True,
    ) -> Articulation:
        """Compile the articulation in the scene's simulation backends.

        Args:
            name: Unique articulation name. Defaults to the name set with set_name.
            fix_root_link: Whether to fix the root link to the world. None follows the
                root joint record: fixed for a fixed record, floating for an undefined one.
            build_mimic_joints: Whether to compile recorded mimic relationships.

        Returns:
            The backend-neutral articulation spanning the scene's backends.

        Raises:
            ValueError: If the articulation has no name or its description is invalid.
        """
        from mani_skill.sim.core.entities.articulation import Articulation

        if name:
            self.name = name
        if not self.name:
            raise ValueError("an articulation needs a name")
        self.validate(fix_root_link)
        fixed_root = self.resolve_fix_root_link(fix_root_link)

        scene = cast("ManiSkillScene", self.scene)
        physics_sim = scene.physics_sim
        render_sim = scene.render_sim
        shared_sim = physics_sim is render_sim

        physics_articulation = physics_sim.add_articulation_builder(
            self,
            fix_root_link=fixed_root,
            build_mimic_joints=build_mimic_joints,
            build_physics=True,
            build_render=shared_sim,
        )
        render_articulation = physics_articulation
        if not shared_sim:
            render_articulation = render_sim.add_articulation_builder(
                self,
                fix_root_link=fixed_root,
                build_mimic_joints=build_mimic_joints,
                build_physics=False,
                build_render=True,
            )

        articulation = Articulation(
            name=self.name,
            physics_sim=physics_sim,
            render_sim=render_sim,
            physics_articulation=physics_articulation,
            render_articulation=render_articulation,
        )
        articulation.scene_idxs = (
            range(physics_sim.num_envs)
            if self.scene_idxs is None
            else list(self.scene_idxs)
        )
        return articulation
