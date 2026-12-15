# Compiles backend-neutral articulation descriptions into Newton model builders.

from __future__ import annotations

import copy
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import newton
import warp as wp

from mani_skill.sim.core.builders.pose_math import (
    compose_poses,
    invert_pose,
    quat_x_to_axis,
)
from mani_skill.sim.core.builders.records import (
    ContinuousJointRecord,
    DriveMode,
    DriveRecord,
    FixedJointRecord,
    JointAxisRecord,
    JointRecord,
    MultiAxisJointRecord,
    PoseRecord,
    PrismaticJointRecord,
    RevoluteJointRecord,
    RevoluteUnwrappedJointRecord,
)
from mani_skill.sim.newton.builders.actor import (
    SOLREF_MODE_RAW,
    add_collision_records,
    add_visual_records,
    body_mass_kwargs,
    engine_param_number,
    engine_param_vector,
    pose_record_to_transform,
)
from mani_skill.sim.newton.builders.mujoco_attributes import register_mujoco_attributes
from mani_skill.utils.logging import logger

if TYPE_CHECKING:
    from mani_skill.sim.core.builders.articulation import (
        ArticulationBuilder,
        LinkBuilder,
    )

GRAVCOMP_ATTRIBUTE = "mujoco:gravcomp"
"""Newton custom body attribute through which SolverMuJoCo compensates gravity."""

_TARGET_MODES: dict[DriveMode, newton.JointTargetMode] = {
    "none": newton.JointTargetMode.NONE,
    "position": newton.JointTargetMode.POSITION,
    "velocity": newton.JointTargetMode.VELOCITY,
    "position_velocity": newton.JointTargetMode.POSITION_VELOCITY,
    "effort": newton.JointTargetMode.EFFORT,
}


@dataclass
class CompiledJoint:
    """Template-local layout of one articulation joint.

    Every axis of a multi-axis joint record is a joint of its own; the axes of one record
    share one Newton D6 joint and differ in their coordinate and DOF.
    """

    name: str
    joint: int
    """Newton joint index in the articulation's Newton model builder."""
    label: str
    """Label of the Newton joint."""
    type: str
    link: int
    """Index of the child link in the articulation."""
    parent_link: int
    """Index of the parent link in the articulation, or -1 for the world."""
    active_index: int | None
    """Column in the articulation's qpos, or None for a joint without a DOF in qpos."""
    coord: int
    """First coordinate of this joint in the articulation's Newton model builder."""
    dof: int
    """First DOF of this joint in the articulation's Newton model builder."""
    drive_mode: DriveMode
    pose_in_parent: PoseRecord
    pose_in_child: PoseRecord


@dataclass
class CompiledArticulation:
    """An articulation compiled into its own Newton model builder."""

    model_builder: newton.ModelBuilder | None
    """The scene-owned template, released on close independently of the link layout."""
    link_names: list[str]
    link_parents: list[int]
    link_bodies: list[int]
    """Body index of every link in ``model_builder``."""
    joints: list[CompiledJoint]
    """Every joint, in link order and, within a link, in axis order. A link with a
    multi-axis joint record has one joint per axis; every other link has one joint."""
    fixed_root_link: bool
    active_joints: list[int] = field(default_factory=lambda: list[int]())
    """Index in ``joints`` of every active joint, in qpos order."""
    collision_bits: dict[int, tuple[int, int]] = field(
        default_factory=lambda: dict[int, tuple[int, int]]()
    )
    """Collision type and affinity of every shape with non-default masks, by shape
    index in ``model_builder``."""


def _drive_kwargs(drive: DriveRecord | None) -> dict[str, Any]:
    """Return the Newton joint arguments of a drive."""
    if drive is None:
        drive = DriveRecord(mode="none")
    if drive.mode in ("none", "effort") and (drive.stiffness or drive.damping):
        raise ValueError(
            f"mode {drive.mode!r} cannot apply nonzero drive gains. "
            "Choose a position or velocity drive at build time."
        )
    kwargs: dict[str, Any] = {
        "actuator_mode": _TARGET_MODES[drive.mode],
        "target_ke": drive.stiffness,
        "target_kd": drive.damping,
        "target_q": drive.target_position,
        "target_qd": drive.target_velocity,
    }
    if math.isfinite(drive.force_limit):
        kwargs["effort_limit"] = drive.force_limit
    return kwargs


SOLREF_MODE_MJCF_DEFAULT = 2
"""Newton retains MuJoCo's implicit limit response until the user edits the gains."""

SOLREF_MODE_FORCE_SPACE = 0
"""Newton converts force-space limit stiffness and damping into MuJoCo coefficients."""


JOINT_ATTRIBUTE_PARAMS = {
    "mujoco:solreflimit": 2,
    "mujoco:solimplimit": 5,
    "mujoco:limit_margin": 0,
}
"""MuJoCo joint settings passed as SolverMuJoCo custom attributes, with their sizes (0
for a single non-negative number)."""


def _joint_engine_params(
    label: str, axes: Sequence[JointRecord | JointAxisRecord]
) -> dict[str, Any] | None:
    """Return the SolverMuJoCo custom attributes of a joint's ``mujoco:`` parameters.

    Undriven axes use MuJoCo's mass-normalized limit response for stable impacts.
    Driven axes keep the response used to calibrate their controllers. An explicitly
    authored limit response takes precedence on either kind of axis.

    Raises:
        ValueError: On an unknown ``mujoco:`` key or a malformed value.
    """
    attributes: dict[str, dict[int, Any]] = {}
    for dof, axis in enumerate(axes):
        drive = axis.drive
        response = axis.limit_response
        if response is not None and (response.stiffness > 0 or response.damping > 0):
            attributes.setdefault("mujoco:solreflimit_mode", {})[dof] = (
                SOLREF_MODE_FORCE_SPACE
            )
        elif (
            response is not None
            or drive is None
            or drive.mode in ("none", "effort")
            or (drive.stiffness == 0 and drive.damping == 0)
        ):
            attributes.setdefault("mujoco:solreflimit_mode", {})[dof] = (
                SOLREF_MODE_MJCF_DEFAULT
            )
        for key, value in axis.engine_params.items():
            if not key.startswith("mujoco:"):
                continue
            size = JOINT_ATTRIBUTE_PARAMS.get(key)
            if size is None:
                raise ValueError(
                    f"joint {label!r} has unknown MuJoCo parameter {key!r}; supported: "
                    f"{sorted(JOINT_ATTRIBUTE_PARAMS)}"
                )
            attributes.setdefault(key, {})[dof] = (
                engine_param_number(key, value)
                if size == 0
                else engine_param_vector(key, value, size)
            )
            if key == "mujoco:solreflimit":
                attributes.setdefault("mujoco:solreflimit_mode", {})[dof] = (
                    SOLREF_MODE_RAW
                )
    return attributes or None


def _spring_kwargs(record: JointRecord) -> dict[str, Any]:
    """Return the Newton joint arguments of a passive spring, none when it is absent.

    Leaving them out keeps joints without a spring exactly as before springs existed.
    """
    kwargs: dict[str, Any] = {}
    if record.spring_stiffness != 0.0:
        kwargs["stiffness"] = record.spring_stiffness
    if record.spring_rest != 0.0:
        kwargs["rest_q"] = record.spring_rest
    return kwargs


def _axis_config(
    mb: newton.ModelBuilder, axis: JointAxisRecord
) -> newton.ModelBuilder.JointDofConfig:
    """Return the Newton DOF settings of one axis of a multi-axis joint.

    Unset settings take the model builder defaults, as for single-axis joints.
    """
    config = copy.copy(mb.default_joint_cfg)
    config.axis = wp.vec3(*axis.axis)
    lower, upper = axis.limits
    if math.isfinite(lower):
        config.limit_lower = lower
    if math.isfinite(upper):
        config.limit_upper = upper
    if axis.limit_response is not None:
        config.limit_ke = axis.limit_response.stiffness
        config.limit_kd = axis.limit_response.damping
    config.damping = axis.damping
    config.friction = axis.friction
    config.armature = axis.armature
    config.stiffness = axis.spring_stiffness
    if axis.spring_rest != 0.0:
        config.rest_q = axis.spring_rest
    if math.isfinite(axis.velocity_limit):
        config.velocity_limit = axis.velocity_limit
    drive = _drive_kwargs(axis.drive)
    config.actuator_mode = drive["actuator_mode"]
    config.target_ke = drive["target_ke"]
    config.target_kd = drive["target_kd"]
    config.target_q = drive["target_q"]
    config.target_qd = drive["target_qd"]
    if "effort_limit" in drive:
        config.effort_limit = drive["effort_limit"]
    return config


def link_parent_index(link: LinkBuilder) -> int:
    """Return the index of a link's parent, or -1 for the root."""
    return -1 if link.parent is None else link.parent.index


def _axis_pose(pose: PoseRecord, direction: tuple[float, float, float]) -> PoseRecord:
    """Rotate a joint frame so that its x-axis points along an axis direction."""
    return compose_poses(pose, PoseRecord(orientation=quat_x_to_axis(direction)))


def compile_articulation(
    builder: ArticulationBuilder,
    *,
    fix_root_link: bool,
    build_mimic_joints: bool,
    build_physics: bool,
    build_render: bool,
    steel: bool = False,
) -> CompiledArticulation:
    """Compile an articulation description into a standalone Newton model builder.

    Links become Newton links in builder order and every link's incoming joint record
    becomes one Newton joint. Single-axis joints move along or about the x-axis of their
    joint frame, which matches the record convention. A multi-axis joint record becomes
    one Newton D6 joint whose axes are separate articulation joints.

    Args:
        builder: Validated backend-neutral articulation description.
        fix_root_link: Whether the root link is fixed to the world.
        build_mimic_joints: Whether to compile the recorded mimic relationships.
        build_physics: Whether to compile collision and physical data.
        build_render: Whether to compile visual data.
        steel: Use Steel's constraint rows and external gravity compensation.

    Returns:
        The Newton model builder and the template-local layout of the articulation.
    """
    mb = newton.ModelBuilder()
    if not steel:
        register_mujoco_attributes(mb)
    prefix = builder.name
    link_bodies: list[int] = []
    link_poses: list[PoseRecord] = []
    joints: list[CompiledJoint] = []
    joint_indices: list[int] = []
    active_joints: list[int] = []
    collision_bits: dict[int, tuple[int, int]] = {}
    warned_velocity_limit = steel

    for link in builder.link_builders:
        record = link.joint_record
        # Initial world pose with every joint at zero; FK recomputes it after compile.
        if link.parent is None:
            world_pose = builder.initial_pose
        else:
            world_pose = compose_poses(
                compose_poses(link_poses[link.parent.index], record.pose_in_parent),
                invert_pose(record.pose_in_child),
            )
        link_poses.append(world_pose)

        body = mb.add_link(
            xform=pose_record_to_transform(world_pose),
            label=f"{prefix}/{link.link_name}",
            custom_attributes=(
                {GRAVCOMP_ATTRIBUTE: 1.0}
                if link.disable_gravity and not steel
                else None
            ),
            **body_mass_kwargs(link.mass_properties if build_physics else None),
        )
        link_bodies.append(body)
        if build_physics:
            collision_bits.update(add_collision_records(mb, body, link))
        if build_render:
            add_visual_records(mb, body, link)

        joint_label = f"{prefix}/{link.joint_name}"
        parent_body = -1 if link.parent is None else link_bodies[link.parent.index]
        coord = mb.joint_coord_count
        dof = mb.joint_dof_count
        active_index: int | None = None
        joint_type: str
        if link.parent is None:
            if fix_root_link:
                joint_type = "fixed"
                joint = mb.add_joint_fixed(
                    -1,
                    body,
                    parent_xform=pose_record_to_transform(builder.initial_pose),
                    label=joint_label,
                )
            else:
                joint_type = "free"
                joint = mb.add_joint_free(body, label=joint_label)
                initial = builder.initial_pose
                mb.joint_q[coord : coord + 7] = [
                    *initial.position,
                    *initial.orientation,
                ]
        elif isinstance(record, FixedJointRecord):
            joint_type = "fixed"
            joint = mb.add_joint_fixed(
                parent_body,
                body,
                parent_xform=pose_record_to_transform(record.pose_in_parent),
                child_xform=pose_record_to_transform(record.pose_in_child),
                label=joint_label,
            )
        elif isinstance(record, MultiAxisJointRecord):
            joint_label = f"{prefix}/" + "+".join(axis.name for axis in record.axes)
            configs = [_axis_config(mb, axis) for axis in record.axes]
            linear = sum(axis.kind == "prismatic" for axis in record.axes)
            if not warned_velocity_limit and any(
                math.isfinite(axis.velocity_limit) for axis in record.axes
            ):
                logger.warning(
                    "Articulation %r sets joint velocity limits; the Newton MuJoCo "
                    "solver ignores them.",
                    prefix,
                )
                warned_velocity_limit = True
            joint = mb.add_joint_d6(  # pyright: ignore[reportUnknownMemberType]
                parent_body,
                body,
                linear_axes=configs[:linear],
                angular_axes=configs[linear:],
                parent_xform=pose_record_to_transform(record.pose_in_parent),
                child_xform=pose_record_to_transform(record.pose_in_child),
                label=joint_label,
                custom_attributes=None
                if steel
                else _joint_engine_params(joint_label, record.axes),
            )
            for offset, axis in enumerate(record.axes):
                active_joints.append(len(joints))
                joints.append(
                    CompiledJoint(
                        name=axis.name,
                        joint=joint,
                        label=joint_label,
                        type=axis.kind,
                        link=link.index,
                        parent_link=link_parent_index(link),
                        active_index=len(active_joints) - 1,
                        coord=coord + offset,
                        dof=dof + offset,
                        drive_mode="none" if axis.drive is None else axis.drive.mode,
                        pose_in_parent=_axis_pose(record.pose_in_parent, axis.axis),
                        pose_in_child=_axis_pose(record.pose_in_child, axis.axis),
                    )
                )
            joint_indices.append(joint)
            continue
        else:
            common: dict[str, Any] = {
                "parent_xform": pose_record_to_transform(record.pose_in_parent),
                "child_xform": pose_record_to_transform(record.pose_in_child),
                "axis": (1.0, 0.0, 0.0),
                "damping": record.damping,
                "friction": record.friction,
                "armature": record.armature,
                "label": joint_label,
                **_drive_kwargs(record.drive),
                **_spring_kwargs(record),
            }
            # The passive-axis fallback also synthesizes MuJoCo attributes,
            # even when no engine parameter was provided.
            custom_attributes = (
                None if steel else _joint_engine_params(joint_label, [record])
            )
            if custom_attributes is not None:
                common["custom_attributes"] = custom_attributes
            if record.limit_response is not None:
                common["limit_ke"] = record.limit_response.stiffness
                common["limit_kd"] = record.limit_response.damping
            if math.isfinite(record.velocity_limit):
                common["velocity_limit"] = record.velocity_limit
                if not warned_velocity_limit:
                    logger.warning(
                        "Articulation %r sets joint velocity limits; the Newton MuJoCo "
                        "solver ignores them.",
                        prefix,
                    )
                    warned_velocity_limit = True
            if isinstance(record, (RevoluteJointRecord, RevoluteUnwrappedJointRecord)):
                joint_type = (
                    "revolute"
                    if isinstance(record, RevoluteJointRecord)
                    else "revolute_unwrapped"
                )
                joint = mb.add_joint_revolute(  # pyright: ignore[reportUnknownMemberType]
                    parent_body,
                    body,
                    limit_lower=record.limits[0],
                    limit_upper=record.limits[1],
                    **common,
                )
            elif isinstance(record, ContinuousJointRecord):
                joint_type = "continuous"
                joint = mb.add_joint_revolute(  # pyright: ignore[reportUnknownMemberType]
                    parent_body, body, **common
                )
            elif isinstance(record, PrismaticJointRecord):
                joint_type = "prismatic"
                joint = mb.add_joint_prismatic(
                    parent_body,
                    body,
                    limit_lower=record.limits[0],
                    limit_upper=record.limits[1],
                    **common,
                )
            else:
                raise ValueError(
                    f"link {link.link_name!r} has an undefined joint to its parent"
                )
            active_index = len(active_joints)
            active_joints.append(len(joints))

        drive = record.drive
        joints.append(
            CompiledJoint(
                name=link.joint_name,
                joint=joint,
                label=joint_label,
                type=joint_type,
                link=link.index,
                parent_link=link_parent_index(link),
                active_index=active_index,
                coord=coord,
                dof=dof,
                drive_mode=(
                    "none" if active_index is None or drive is None else drive.mode
                ),
                pose_in_parent=(
                    builder.initial_pose
                    if link.parent is None
                    else record.pose_in_parent
                ),
                pose_in_child=PoseRecord()
                if link.parent is None
                else record.pose_in_child,
            )
        )
        joint_indices.append(joint)

    by_name = {joints[i].name: joints[i] for i in active_joints}
    for name in (
        builder.initial_joint_positions.keys() | builder.initial_joint_velocities.keys()
    ):
        if name not in by_name:
            raise ValueError(
                f"initial state specified for unknown active joint {name!r}"
            )
    for name, position in builder.initial_joint_positions.items():
        mb.joint_q[by_name[name].coord] = position
    for name, velocity in builder.initial_joint_velocities.items():
        mb.joint_qd[by_name[name].dof] = velocity
    mb.add_articulation(joint_indices, label=prefix)

    if build_mimic_joints:
        by_name = {joint.name: joint for joint in joints}
        for mimic in builder.mimic_joint_records:
            mb.set_joint_mimic(
                by_name[mimic.joint].joint,
                by_name[mimic.mimic].joint,
                coeffs=(mimic.offset, mimic.multiplier),
            )

    if build_physics:
        _filter_self_collisions(mb, builder, link_bodies)

    return CompiledArticulation(
        model_builder=mb,
        link_names=[link.link_name for link in builder.link_builders],
        link_parents=[
            -1 if link.parent is None else link.parent.index
            for link in builder.link_builders
        ],
        link_bodies=link_bodies,
        joints=joints,
        fixed_root_link=fix_root_link,
        active_joints=active_joints,
        collision_bits=collision_bits,
    )


def _filter_self_collisions(
    mb: newton.ModelBuilder,
    builder: ArticulationBuilder,
    link_bodies: list[int],
) -> None:
    """Disable collisions between links that must not collide with each other.

    Args:
        mb: Newton model builder of the articulation.
        builder: Articulation description with the self-collision settings.
        link_bodies: Body index of every link.
    """
    colliding = int(newton.ShapeFlags.COLLIDE_SHAPES)
    shapes_by_link: list[list[int]] = [
        [
            shape
            for shape in mb.body_shapes.get(body, [])
            if mb.shape_flags[shape] & colliding
        ]
        for body in link_bodies
    ]
    pairs: set[tuple[int, int]] = set()
    if builder.disable_self_collisions:
        for first in range(len(link_bodies)):
            for second in range(first + 1, len(link_bodies)):
                pairs.add((first, second))
    link_index = {link.link_name: link.index for link in builder.link_builders}
    for link1, link2 in builder.disabled_collision_pairs:
        first, second = sorted((link_index[link1], link_index[link2]))
        if first != second:
            pairs.add((first, second))
    for first, second in sorted(pairs):
        for shape_a in shapes_by_link[first]:
            for shape_b in shapes_by_link[second]:
                mb.add_shape_collision_filter_pair(shape_a, shape_b)
