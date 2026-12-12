# Parses URDF (and SRDF) files into backend-agnostic articulation and actor builders.

from __future__ import annotations

import hashlib
import math
import os
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, TypedDict

import numpy as np

from mani_skill.sim.core.builders.actor import ActorBuilder
from mani_skill.sim.core.builders.articulation import ArticulationBuilder, LinkBuilder
from mani_skill.sim.core.builders.pose_math import (
    compose_poses,
    quat_from_axis_angle,
    quat_from_matrix,
    quat_from_rpy,
    quat_to_matrix,
    quat_x_to_axis,
)
from mani_skill.sim.core.builders.records import (
    BoxCollisionRecord,
    BoxVisualRecord,
    CapsuleCollisionRecord,
    CapsuleVisualRecord,
    CollisionRecord,
    ContinuousJointRecord,
    ConvexMeshCollisionRecord,
    CylinderCollisionRecord,
    CylinderVisualRecord,
    DriveRecord,
    FixedJointRecord,
    JointRecord,
    MassPropertiesRecord,
    MeshVisualRecord,
    MultipleConvexMeshCollisionRecord,
    PoseRecord,
    PrismaticJointRecord,
    Quaternion,
    RevoluteJointRecord,
    SphereCollisionRecord,
    SphereVisualRecord,
    UndefinedJointRecord,
    Vector3,
    VisualRecord,
)

if TYPE_CHECKING:
    from mani_skill.envs.scene import ManiSkillScene
    from mani_skill.sim.core.entities.articulation import Articulation


class ParsedURDFData(TypedDict):
    """Builders created from one URDF file."""

    articulation_builders: list[ArticulationBuilder]
    """One builder per tree of links connected by joints."""
    actor_builders: list[ActorBuilder]
    """One builder per link that no joint connects to another link."""
    cameras: list[Any]
    """Camera descriptions. Not parsed yet; always empty."""


# Records describe cylinders and capsules along their local x-axis; URDF uses z.
_Z_TO_X: Quaternion = quat_from_axis_angle((0.0, 1.0, 0.0), -0.5 * math.pi)


# ---------------------------------------------------------------------------- #
# XML helpers
# ---------------------------------------------------------------------------- #
def _floats(text: str | None, count: int, default: float) -> tuple[float, ...]:
    """Parse whitespace-separated floats, padding missing values with a default."""
    if text is None or not text.strip():
        return (default,) * count
    values = tuple(float(value) for value in text.split())
    if len(values) != count:
        raise ValueError(f"expected {count} numbers, got {text!r}")
    return values


def _vector3(text: str | None, default: float = 0.0) -> Vector3:
    """Parse three floats."""
    x, y, z = _floats(text, 3, default)
    return (x, y, z)


def _float_attribute(element: ET.Element | None, name: str, default: float) -> float:
    """Return a float attribute of an optional element."""
    if element is None:
        return default
    value = element.get(name)
    return default if value is None else float(value)


@dataclass
class _URDFJoint:
    """One parsed URDF joint."""

    name: str
    type: str
    parent: str
    child: str
    element: ET.Element


@dataclass
class _URDFTree:
    """One tree of links connected by joints."""

    root: str
    links: list[str] = field(default_factory=lambda: list[str]())
    """Link names in depth-first order."""


class URDFLoader:
    """Load URDF files into backend-agnostic builders, in the spirit of ManiSkill 3's loader.

    Each tree of links connected by joints becomes an :class:`ArticulationBuilder` and each
    unconnected link an :class:`ActorBuilder`. Links are created in depth-first order from
    the root, visiting children in the order their joints appear in the file; this order
    is the order of the articulation's qpos.

    Conventions:

    - A movable joint's frame is rotated so that its x-axis is the URDF axis:
      ``pose_in_parent = origin * R`` and ``pose_in_child = R`` with ``R * x = axis``.
    - Inertia tensors are diagonalized into a principal frame.
    - Cylinders (and the capsule extension) are rotated from the URDF z-axis to the
      records' x-axis.
    - Every movable joint gets a position drive with zero gains and the URDF effort as
      force limit; controllers set the gains.
    - SRDF ``disable_collisions`` pairs become disabled collision pairs.
    """

    def __init__(self, scene: ManiSkillScene | None = None) -> None:
        """Create a loader.

        Args:
            scene: Scene in which loaded builders are built.
        """
        self.scene = scene
        self.source_sha256: dict[str, str] = {}
        """Hashes of the XML bytes consumed in the last parse, excluding mesh files."""
        self.name = ""
        """Name of the loaded articulation. Defaults to the URDF robot name."""
        self.fix_root_link = True
        """Whether the root link of each articulation is fixed to the world."""
        self.disable_self_collisions = False
        """Whether links of the same articulation never collide with each other."""
        self.load_multiple_collisions_from_file = False
        """Whether each mesh collision becomes several convex pieces instead of one hull."""
        self.multiple_collisions_decomposition: Literal["none", "coacd"] = "none"
        """Decomposition used when load_multiple_collisions_from_file is True."""
        self.collision_density = 1000.0
        """Density of collision shapes, used for links without an <inertial> element."""
        self.scale = 1.0
        """Uniform scale applied to lengths, positions and inertias."""
        self.package_dir: str | None = None
        """Directory used to resolve ``package://`` paths. Defaults to the URDF directory."""

    # ------------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------------ #
    def parse(
        self,
        urdf_file: str,
        srdf_file: str | None = None,
        package_dir: str | None = None,
    ) -> ParsedURDFData:
        """Parse a URDF file into builders without building them.

        Args:
            urdf_file: Path of the URDF file.
            srdf_file: Path of an SRDF file. Defaults to the URDF path with an ``.srdf``
                suffix when that file exists.
            package_dir: Directory used to resolve ``package://`` paths.

        Returns:
            The articulation builders, actor builders and cameras of the file.

        Raises:
            ValueError: If the file is not a valid URDF.
            NotImplementedError: If it uses an unsupported joint type.
        """
        if not math.isfinite(self.scale) or self.scale <= 0.0:
            raise ValueError(
                f"URDF scale must be positive and finite, got {self.scale!r}"
            )
        urdf_dir = os.path.dirname(os.path.abspath(urdf_file))
        package_root = package_dir or self.package_dir or urdf_dir
        self.source_sha256 = {}
        robot = self._read_xml("urdf", urdf_file)
        if robot.tag != "robot":
            raise ValueError(
                f"{urdf_file} is not a URDF file: root tag is {robot.tag!r}"
            )
        robot_name = self.name or robot.get("name") or "robot"

        link_elements: dict[str, ET.Element] = {}
        for element in robot.findall("link"):
            name = element.get("name")
            if not name:
                raise ValueError("a URDF link has no name")
            if name in link_elements:
                raise ValueError(f"duplicate URDF link {name!r}")
            link_elements[name] = element

        joints = self._parse_joints(robot, link_elements)
        coordinate_scales = {
            joint.name: self.scale if joint.type == "prismatic" else 1.0
            for joint in joints
        }
        trees = self._trees(link_elements, joints)
        incoming = {joint.child: joint for joint in joints}

        disabled_pairs = self._parse_srdf(urdf_file, srdf_file)

        articulation_trees = [tree for tree in trees if len(tree.links) > 1]
        actor_trees = [tree for tree in trees if len(tree.links) == 1]

        articulation_builders: list[ArticulationBuilder] = []
        for index, tree in enumerate(articulation_trees):
            builder = ArticulationBuilder(scene=self.scene)
            builder.set_name(
                robot_name
                if len(articulation_trees) == 1
                else f"{robot_name}-articulation-{index}"
            )
            builder.disable_self_collisions = self.disable_self_collisions
            link_builders: dict[str, LinkBuilder] = {}
            for link_name in tree.links:
                joint = incoming.get(link_name)
                parent = None if joint is None else link_builders[joint.parent]
                link_builder = builder.create_link_builder(parent)
                link_builder.set_name(link_name)
                self._add_link_contents(
                    link_builder, link_elements[link_name], package_root
                )
                if joint is not None:
                    link_builder.set_joint_properties(self._joint_record(joint))
                elif self.fix_root_link:
                    link_builder.set_joint_properties(
                        FixedJointRecord(name=f"{link_name}_root_joint")
                    )
                else:
                    link_builder.set_joint_properties(
                        UndefinedJointRecord(name=f"{link_name}_root_joint")
                    )
                link_builders[link_name] = link_builder
            for joint in joints:
                if joint.child in link_builders:
                    mimic = joint.element.find("mimic")
                    if mimic is not None:
                        source = mimic.get("joint") or ""
                        if source not in coordinate_scales:
                            raise ValueError(
                                f"mimic joint {joint.name!r} references unknown joint {source!r}"
                            )
                        child_scale = coordinate_scales[joint.name]
                        builder.add_mimic_joint(
                            joint.name,
                            source,
                            multiplier=_float_attribute(mimic, "multiplier", 1.0)
                            * child_scale
                            / coordinate_scales[source],
                            offset=_float_attribute(mimic, "offset", 0.0) * child_scale,
                        )
            for link1, link2 in disabled_pairs:
                if link1 in link_builders and link2 in link_builders:
                    builder.disable_collision_between(link1, link2)
            articulation_builders.append(builder)

        actor_builders: list[ActorBuilder] = []
        for index, tree in enumerate(actor_trees):
            actor_builder = ActorBuilder(scene=self.scene)
            actor_builder.set_name(f"{robot_name}-actor-{index}")
            self._add_link_contents(
                actor_builder, link_elements[tree.root], package_root
            )
            actor_builders.append(actor_builder)

        return ParsedURDFData(
            articulation_builders=articulation_builders,
            actor_builders=actor_builders,
            cameras=[],
        )

    def load_file_as_articulation_builder(
        self,
        urdf_file: str,
        srdf_file: str | None = None,
        package_dir: str | None = None,
    ) -> ArticulationBuilder:
        """Parse a URDF file that holds exactly one articulation.

        Args:
            urdf_file: Path of the URDF file.
            srdf_file: Optional SRDF path; see :meth:`parse`.
            package_dir: Directory used to resolve ``package://`` paths.

        Returns:
            The articulation builder.

        Raises:
            ValueError: If the file does not hold exactly one articulation.
        """
        parsed = self.parse(urdf_file, srdf_file, package_dir)
        builders = parsed["articulation_builders"]
        if len(builders) != 1:
            raise ValueError(
                f"{urdf_file} holds {len(builders)} articulations; expected exactly one"
            )
        return builders[0]

    def load(
        self,
        urdf_file: str,
        srdf_file: str | None = None,
        package_dir: str | None = None,
        name: str | None = None,
        scene_idxs: Sequence[int] | None = None,
    ) -> Articulation:
        """Parse a URDF file holding one articulation and build it in the scene.

        Args:
            urdf_file: Path of the URDF file.
            srdf_file: Optional SRDF path; see :meth:`parse`.
            package_dir: Directory used to resolve ``package://`` paths.
            name: Articulation name. Defaults to the loader name or the robot name.
            scene_idxs: Parallel scene indices. Defaults to every environment.

        Returns:
            The built articulation.
        """
        if name is not None:
            self.name = name
        builder = self.load_file_as_articulation_builder(
            urdf_file, srdf_file, package_dir
        )
        if scene_idxs is not None:
            builder.set_scene_idxs(list(scene_idxs))
        return builder.build(fix_root_link=self.fix_root_link)

    # ------------------------------------------------------------------------ #
    # Structure
    # ------------------------------------------------------------------------ #
    @staticmethod
    def _parse_joints(
        robot: ET.Element, link_elements: dict[str, ET.Element]
    ) -> list[_URDFJoint]:
        """Parse every joint and check that the links form a forest."""
        joints: list[_URDFJoint] = []
        seen_names: set[str] = set()
        children: set[str] = set()
        for element in robot.findall("joint"):
            name = element.get("name") or ""
            joint_type = element.get("type") or ""
            parent_element = element.find("parent")
            child_element = element.find("child")
            parent = "" if parent_element is None else parent_element.get("link") or ""
            child = "" if child_element is None else child_element.get("link") or ""
            if not name or name in seen_names:
                raise ValueError(
                    f"URDF joint names must be unique and non-empty: {name!r}"
                )
            for link in (parent, child):
                if link not in link_elements:
                    raise ValueError(f"joint {name!r} references unknown link {link!r}")
            if child in children:
                raise ValueError(f"link {child!r} is the child of several joints")
            seen_names.add(name)
            children.add(child)
            joints.append(_URDFJoint(name, joint_type, parent, child, element))
        return joints

    @staticmethod
    def _trees(
        link_elements: dict[str, ET.Element], joints: list[_URDFJoint]
    ) -> list[_URDFTree]:
        """Split the links into trees, each listed in depth-first order."""
        children: dict[str, list[str]] = {}
        child_links: set[str] = set()
        for joint in joints:
            children.setdefault(joint.parent, []).append(joint.child)
            child_links.add(joint.child)
        trees: list[_URDFTree] = []
        visited: set[str] = set()
        for root in link_elements:
            if root in child_links:
                continue
            tree = _URDFTree(root=root)
            stack = [root]
            while stack:
                link = stack.pop()
                visited.add(link)
                tree.links.append(link)
                stack.extend(reversed(children.get(link, [])))
            trees.append(tree)
        if len(visited) != len(link_elements):
            raise ValueError("the URDF joints contain a cycle")
        return trees

    def _read_xml(self, kind: str, path: str) -> ET.Element:
        # Hash the very bytes parsed, even if files change before runtime export.
        with open(path, "rb") as file:
            data = file.read()
        root = ET.fromstring(data)
        self.source_sha256[kind] = hashlib.sha256(data).hexdigest()
        return root

    def _parse_srdf(
        self, urdf_file: str, srdf_file: str | None
    ) -> list[tuple[str, str]]:
        """Return the link pairs whose collisions an SRDF file disables."""
        if srdf_file is None:
            candidate = os.path.splitext(urdf_file)[0] + ".srdf"
            if not os.path.exists(candidate):
                return []
            srdf_file = candidate
        root = self._read_xml("srdf", srdf_file)
        pairs: list[tuple[str, str]] = []
        for element in root.findall("disable_collisions"):
            link1 = element.get("link1")
            link2 = element.get("link2")
            if link1 and link2:
                pairs.append((link1, link2))
        return pairs

    # ------------------------------------------------------------------------ #
    # Conversion
    # ------------------------------------------------------------------------ #
    def _origin(self, element: ET.Element | None) -> PoseRecord:
        """Convert an optional ``<origin xyz rpy>`` element into a scaled pose."""
        origin = None if element is None else element.find("origin")
        if origin is None:
            return PoseRecord()
        x, y, z = _vector3(origin.get("xyz"))
        roll, pitch, yaw = _vector3(origin.get("rpy"))
        return PoseRecord(
            position=(x * self.scale, y * self.scale, z * self.scale),
            orientation=quat_from_rpy(roll, pitch, yaw),
        )

    def _joint_record(self, joint: _URDFJoint) -> JointRecord:
        """Convert a URDF joint into a typed joint record."""
        element = joint.element
        origin = self._origin(element)
        if joint.type == "fixed":
            return FixedJointRecord(name=joint.name, pose_in_parent=origin)
        if joint.type not in ("revolute", "continuous", "prismatic"):
            raise NotImplementedError(
                f"joint {joint.name!r} has unsupported URDF type {joint.type!r}"
            )

        axis_element = element.find("axis")
        axis = _vector3(None if axis_element is None else axis_element.get("xyz"))
        if axis_element is None:
            axis = (1.0, 0.0, 0.0)
        norm = math.sqrt(sum(c * c for c in axis))
        if norm == 0.0:
            raise ValueError(f"joint {joint.name!r} has a zero axis")
        axis = (axis[0] / norm, axis[1] / norm, axis[2] / norm)
        rotation = PoseRecord(orientation=quat_x_to_axis(axis))

        limit = element.find("limit")
        dynamics = element.find("dynamics")
        effort = _float_attribute(limit, "effort", math.inf)
        velocity = _float_attribute(limit, "velocity", math.inf)
        linear_scale = self.scale if joint.type == "prismatic" else 1.0
        common: dict[str, Any] = {
            "name": joint.name,
            "pose_in_parent": compose_poses(origin, rotation),
            "pose_in_child": rotation,
            "damping": _float_attribute(dynamics, "damping", 0.0),
            "friction": _float_attribute(dynamics, "friction", 0.0),
            "velocity_limit": velocity * linear_scale,
            "drive": DriveRecord(mode="position", force_limit=effort),
        }
        if joint.type == "continuous":
            return ContinuousJointRecord(**common)
        limits = (
            _float_attribute(limit, "lower", 0.0) * linear_scale,
            _float_attribute(limit, "upper", 0.0) * linear_scale,
        )
        if joint.type == "prismatic":
            return PrismaticJointRecord(limits=limits, **common)
        return RevoluteJointRecord(limits=limits, **common)

    def _mass_properties(self, inertial: ET.Element) -> MassPropertiesRecord:
        """Convert an ``<inertial>`` element into principal mass properties."""
        origin = self._origin(inertial)
        mass = _float_attribute(inertial.find("mass"), "value", 0.0)
        inertia_element = inertial.find("inertia")

        def component(name: str) -> float:
            return _float_attribute(inertia_element, name, 0.0) * self.scale**2

        tensor = np.array(
            [
                [component("ixx"), component("ixy"), component("ixz")],
                [component("ixy"), component("iyy"), component("iyz")],
                [component("ixz"), component("iyz"), component("izz")],
            ],
            dtype=np.float64,
        )
        moments, axes = np.linalg.eigh(tensor)
        if np.linalg.det(axes) < 0.0:
            axes[:, 2] = -axes[:, 2]
        principal = quat_to_matrix(origin.orientation) @ axes
        return MassPropertiesRecord(
            mass=mass,
            cmass_local_pose=PoseRecord(
                position=origin.position,
                orientation=quat_from_matrix(principal),
            ),
            inertia=(
                max(float(moments[0]), 0.0),
                max(float(moments[1]), 0.0),
                max(float(moments[2]), 0.0),
            ),
        )

    def _resolve_filename(self, filename: str, package_root: str) -> str:
        """Resolve a mesh path relative to the package or URDF directory."""
        for prefix in ("package://", "file://"):
            if filename.startswith(prefix):
                filename = filename[len(prefix) :]
                break
        if os.path.isabs(filename):
            return filename
        return os.path.normpath(os.path.join(package_root, filename))

    def _mesh_scale(self, mesh: ET.Element) -> Vector3:
        """Return the scaled ``scale`` attribute of a mesh element."""
        sx, sy, sz = _vector3(mesh.get("scale"), 1.0)
        return (sx * self.scale, sy * self.scale, sz * self.scale)

    def _collision_record(
        self, element: ET.Element, package_root: str
    ) -> CollisionRecord | None:
        """Convert one ``<collision>`` element."""
        geometry = element.find("geometry")
        if geometry is None or len(geometry) == 0:
            return None
        shape = geometry[0]
        pose = self._origin(element)
        name = element.get("name") or ""
        density = self.collision_density
        if shape.tag == "box":
            size = _vector3(shape.get("size"))
            return BoxCollisionRecord(
                name=name,
                pose=pose,
                half_size=(
                    0.5 * size[0] * self.scale,
                    0.5 * size[1] * self.scale,
                    0.5 * size[2] * self.scale,
                ),
                density=density,
            )
        if shape.tag == "sphere":
            return SphereCollisionRecord(
                name=name,
                pose=pose,
                radius=_float_attribute(shape, "radius", 0.0) * self.scale,
                density=density,
            )
        if shape.tag in ("cylinder", "capsule"):
            axis_pose = compose_poses(pose, PoseRecord(orientation=_Z_TO_X))
            radius = _float_attribute(shape, "radius", 0.0) * self.scale
            half_length = 0.5 * _float_attribute(shape, "length", 0.0) * self.scale
            if shape.tag == "cylinder":
                return CylinderCollisionRecord(
                    name=name,
                    pose=axis_pose,
                    radius=radius,
                    half_length=half_length,
                    density=density,
                )
            return CapsuleCollisionRecord(
                name=name,
                pose=axis_pose,
                radius=radius,
                half_length=half_length,
                density=density,
            )
        if shape.tag == "mesh":
            filename = self._resolve_filename(shape.get("filename") or "", package_root)
            scale = self._mesh_scale(shape)
            if self.load_multiple_collisions_from_file:
                return MultipleConvexMeshCollisionRecord(
                    name=name,
                    pose=pose,
                    filename=filename,
                    scale=scale,
                    density=density,
                    decomposition=self.multiple_collisions_decomposition,
                )
            return ConvexMeshCollisionRecord(
                name=name, pose=pose, filename=filename, scale=scale, density=density
            )
        raise NotImplementedError(f"unsupported URDF collision geometry {shape.tag!r}")

    def _visual_record(
        self, element: ET.Element, package_root: str
    ) -> VisualRecord | None:
        """Convert one ``<visual>`` element."""
        geometry = element.find("geometry")
        if geometry is None or len(geometry) == 0:
            return None
        shape = geometry[0]
        pose = self._origin(element)
        name = element.get("name") or ""
        if shape.tag == "box":
            size = _vector3(shape.get("size"))
            return BoxVisualRecord(
                name=name,
                pose=pose,
                half_size=(
                    0.5 * size[0] * self.scale,
                    0.5 * size[1] * self.scale,
                    0.5 * size[2] * self.scale,
                ),
            )
        if shape.tag == "sphere":
            return SphereVisualRecord(
                name=name,
                pose=pose,
                radius=_float_attribute(shape, "radius", 0.0) * self.scale,
            )
        if shape.tag in ("cylinder", "capsule"):
            axis_pose = compose_poses(pose, PoseRecord(orientation=_Z_TO_X))
            radius = _float_attribute(shape, "radius", 0.0) * self.scale
            half_length = 0.5 * _float_attribute(shape, "length", 0.0) * self.scale
            if shape.tag == "cylinder":
                return CylinderVisualRecord(
                    name=name, pose=axis_pose, radius=radius, half_length=half_length
                )
            return CapsuleVisualRecord(
                name=name, pose=axis_pose, radius=radius, half_length=half_length
            )
        if shape.tag == "mesh":
            return MeshVisualRecord(
                name=name,
                pose=pose,
                filename=self._resolve_filename(
                    shape.get("filename") or "", package_root
                ),
                scale=self._mesh_scale(shape),
            )
        raise NotImplementedError(f"unsupported URDF visual geometry {shape.tag!r}")

    def _add_link_contents(
        self, builder: ActorBuilder, link: ET.Element, package_root: str
    ) -> None:
        """Add the shapes and mass properties of a URDF link to a builder."""
        for element in link.findall("collision"):
            record = self._collision_record(element, package_root)
            if record is not None:
                builder.collision_records.append(record)
        for element in link.findall("visual"):
            record = self._visual_record(element, package_root)
            if record is not None:
                builder.visual_records.append(record)
        inertial = link.find("inertial")
        if inertial is not None:
            builder.mass_properties = self._mass_properties(inertial)


__all__ = ["ParsedURDFData", "URDFLoader"]
