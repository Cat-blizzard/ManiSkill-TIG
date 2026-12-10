# Loads MJCF files through MuJoCo's own compiler into backend-agnostic builders.

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal, TypedDict

import numpy as np

from mani_skill.sim.core.builders.actor import ActorBuilder
from mani_skill.sim.core.builders.articulation import (
    AXIS_TOLERANCE,
    ArticulationBuilder,
    LinkBuilder,
)
from mani_skill.sim.core.builders.pose_math import (
    compose_poses,
    invert_pose,
    quat_from_axis_angle,
    quat_x_to_axis,
)
from mani_skill.sim.core.builders.records import (
    UNBOUNDED_LIMITS,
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
    EllipsoidCollisionRecord,
    FixedJointRecord,
    JointAxisRecord,
    JointRecord,
    MassPropertiesRecord,
    MeshData,
    MeshVisualRecord,
    MultiAxisJointRecord,
    PhysicalMaterialRecord,
    PlaneCollisionRecord,
    PlaneVisualRecord,
    PoseRecord,
    PrismaticJointRecord,
    Quaternion,
    RevoluteJointRecord,
    SphereCollisionRecord,
    SphereVisualRecord,
    UndefinedJointRecord,
    Vector3,
    VisualMaterialRecord,
    VisualRecord,
)
from mani_skill.utils.logging import logger

if TYPE_CHECKING:
    from mani_skill.envs.scene import ManiSkillScene
    from mani_skill.sim.core.entities.articulation import Articulation

Array = np.ndarray[Any, Any]

INTERMEDIATE_MASS_FRACTION = 1e-6
"""Share of a body's mass and inertia moved to each intermediate link that splits a
body whose joints one multi-axis joint cannot represent. MuJoCo rejects massless moving
bodies; the deviation from MuJoCo grows linearly with this share."""

ELLIPSOID_SUBDIVISIONS = 3
"""Subdivisions of the icosphere that draws an ellipsoid; there is no ellipsoid visual
record."""

TRIMESH_EXTENSIONS = (".obj", ".stl")
"""Mesh files that the backends load directly; other meshes are passed inline."""

DEFAULT_GEOM_RGBA = (0.5, 0.5, 0.5, 1.0)
"""MuJoCo's geom rgba; a geom whose rgba differs takes it over its material's."""

EQUALITY_SOLREF = (0.02, 1.0)
EQUALITY_SOLIMP = (0.9, 0.95, 0.001, 0.5, 2.0)
"""MuJoCo's default equality solver parameters, which Newton gives every mimic joint."""

_FREE, _BALL, _SLIDE, _HINGE = 0, 1, 2, 3
_PLANE, _HFIELD, _SPHERE, _CAPSULE, _ELLIPSOID, _CYLINDER, _BOX, _MESH, _SDF = range(9)
_EQ_CONNECT, _EQ_WELD, _EQ_JOINT = 0, 1, 2
_TRN_JOINT, _TRN_JOINTINPARENT = 0, 1
_DYN_NONE = 0
_GAIN_FIXED = 0
_BIAS_NONE, _BIAS_AFFINE = 0, 1
_Z_TO_X = quat_x_to_axis((0.0, 0.0, 1.0))
"""Turns a record's x-axis onto MuJoCo's z-axis of capsules and cylinders."""


def _xyzw(wxyz: Any) -> Quaternion:
    """Convert a MuJoCo (w, x, y, z) quaternion to the records' (x, y, z, w)."""
    return (float(wxyz[1]), float(wxyz[2]), float(wxyz[3]), float(wxyz[0]))


def _vector(values: Any) -> Vector3:
    return (float(values[0]), float(values[1]), float(values[2]))


def _pose(position: Any, wxyz: Any) -> PoseRecord:
    return PoseRecord(position=_vector(position), orientation=_xyzw(wxyz))


@dataclass(frozen=True)
class MJCFKeyframe:
    """A MuJoCo keyframe in MS4's layout."""

    qpos: dict[str, Array]
    """qpos of every articulation, by articulation name, in MS4 qpos order."""
    root_poses: dict[str, PoseRecord]
    """Root pose of every floating articulation and dynamic actor, by name."""


@dataclass(frozen=True)
class MJCFActuator:
    """An actuator of the file, kept for controllers that want MuJoCo's control space."""

    name: str
    joint: str
    kind: Literal["position", "velocity", "effort"]
    gear: float
    ctrl_range: tuple[float, float] | None


class ParsedMJCFData(TypedDict):
    """Builders and metadata of one MJCF file."""

    articulation_builders: list[ArticulationBuilder]
    actor_builders: list[ActorBuilder]
    static_actor_builders: list[ActorBuilder]
    kinematic_actor_builders: list[ActorBuilder]
    keyframes: dict[str, MJCFKeyframe]
    actuators: list[MJCFActuator]
    cameras: list[Any]


@dataclass
class _JointRef:
    """Where a MuJoCo joint ended up."""

    builder: ArticulationBuilder
    name: str
    single_axis: bool


@dataclass
class _ArticulationInfo:
    builder: ArticulationBuilder
    bodies: list[int]
    """Real MuJoCo bodies of the articulation, in link order."""
    link_of_body: dict[int, str] = field(default_factory=lambda: dict[int, str]())
    qpos_addresses: list[int] = field(default_factory=lambda: list[int]())
    """MuJoCo qpos address of every MS4 movable joint, in qpos order."""
    floating_root: int | None = None
    """qpos address of the free joint of a floating root."""


class MJCFLoader:
    """Load MJCF files into backend-agnostic builders through MuJoCo's compiler.

    The file is compiled by ``mujoco.MjSpec`` after its sensors are removed, and every
    number is read from the compiled ``MjModel``: frames, defaults, ``fromto``, angle
    units, geom-derived masses and mesh processing are MuJoCo's own.

    Structure:

    - Every top-level body with joints in its subtree becomes an articulation. A free
      joint makes the root floating; a top-level body with hinge or slide joints gets a
      fixed root link named ``world``; a top-level body without joints is a fixed root.
    - A free body without children becomes a dynamic actor, a mocap body a kinematic
      actor, and every other jointless body a static actor. The worldbody's own geoms
      become the static actor ``world``.
    - A body with one hinge or slide joint gets a single-axis joint record. A body with
      several joints gets one multi-axis record when it represents them exactly (slides
      first, hinges at one anchor with orthogonal axes, zero reference positions);
      otherwise the body is split into a chain of intermediate links named
      ``<body>__<joint>``, each holding ``INTERMEDIATE_MASS_FRACTION`` of its mass.
    - qpos values equal MuJoCo's, also for joints with a nonzero ``ref``.

    Elements that change degrees of freedom or couple joints (ball joints, connect and
    weld constraints, nonlinear joint couplings, tendons with limits or passive forces,
    height fields, SDF geoms, flexes, skins) raise ``ValueError`` when ``strict`` is
    True and are skipped with a warning otherwise. Elements that do not affect the
    mechanism (cameras, lights, textures, contact pairs, unsupported actuators, tendons
    used only by actuators) are skipped with one warning each.
    """

    def __init__(self, scene: ManiSkillScene | None = None) -> None:
        """Create a loader.

        Args:
            scene: Scene in which loaded builders are built.
        """
        self.scene = scene
        self.name = ""
        """Name of the loaded articulation when the file holds exactly one; defaults to
        the name of its top-level body."""
        self.strict = True
        """Whether elements that change the mechanism raise instead of being skipped."""
        self.visual_groups: tuple[int, ...] = (0, 1, 2)
        """Geom groups that get visual records, as MuJoCo's viewer shows by default."""

    def parse(self, mjcf_file: str) -> ParsedMJCFData:
        """Parse an MJCF file into builders without building them.

        Args:
            mjcf_file: Path of the MJCF file.

        Returns:
            The builders, keyframes and actuators of the file.

        Raises:
            ValueError: If MuJoCo cannot compile the file, or if ``strict`` and the file
                uses an element that changes the mechanism.
        """
        model = _compile(mjcf_file)
        return _Parser(self, model).run()

    def load_file_as_articulation_builder(self, mjcf_file: str) -> ArticulationBuilder:
        """Parse an MJCF file that holds exactly one articulation.

        The file's actors, such as a floor, are not loaded; a warning names them.

        Raises:
            ValueError: If the file does not hold exactly one articulation.
        """
        parsed = self.parse(mjcf_file)
        builders = parsed["articulation_builders"]
        if len(builders) != 1:
            raise ValueError(
                f"{mjcf_file} holds {len(builders)} articulations; expected exactly one"
            )
        actors = [
            builder.name
            for builder in parsed["actor_builders"]
            + parsed["static_actor_builders"]
            + parsed["kinematic_actor_builders"]
        ]
        if actors:
            logger.warning(
                "%s: only the articulation is loaded; the actors %s are not.",
                mjcf_file,
                ", ".join(repr(name) for name in actors),
            )
        return builders[0]

    def load(
        self,
        mjcf_file: str,
        name: str | None = None,
        scene_idxs: Sequence[int] | None = None,
    ) -> Articulation:
        """Parse an MJCF file holding one articulation and build it in the scene.

        Args:
            mjcf_file: Path of the MJCF file.
            name: Articulation name. Defaults to the loader name or the top-level body.
            scene_idxs: Parallel scene indices. Defaults to every environment.

        Returns:
            The built articulation.
        """
        if name is not None:
            self.name = name
        builder = self.load_file_as_articulation_builder(mjcf_file)
        if scene_idxs is not None:
            builder.set_scene_idxs(list(scene_idxs))
        return builder.build()


def _mujoco() -> Any:
    """Import MuJoCo, which ships without type stubs."""
    import mujoco  # pyright: ignore[reportMissingTypeStubs]

    return mujoco


def _compile(mjcf_file: str) -> Any:
    """Compile an MJCF file with MuJoCo after removing its sensors.

    Sensors are not used by ManiSkill, and removing them lets files whose sensors name
    missing elements compile.
    """
    mujoco = _mujoco()

    try:
        spec = mujoco.MjSpec.from_file(mjcf_file)
    except Exception as error:
        message = str(error)
        if "invalid keyword: 'fixed'" in message:
            raise ValueError(
                f'{mjcf_file} uses <joint type="fixed"/>, a ManiSkill 3 extension that '
                "is not MJCF. Delete that joint: a body without joints is welded to its "
                "parent."
            ) from error
        raise ValueError(f"MuJoCo cannot read {mjcf_file}: {message}") from error
    sensors = list(spec.sensors)
    for sensor in sensors:
        spec.delete(sensor)
    if sensors:
        logger.info(
            "Removed %d sensors from %s before compiling.", len(sensors), mjcf_file
        )
    try:
        return spec.compile()
    except Exception as error:
        raise ValueError(f"MuJoCo cannot compile {mjcf_file}: {error}") from error


class _Parser:
    """One parse of a compiled model."""

    def __init__(self, loader: MJCFLoader, model: Any) -> None:
        self.loader = loader
        self.m: Any = model
        """The compiled ``mujoco.MjModel``, whose arrays MuJoCo leaves untyped."""
        self.warned: set[str] = set()
        m = model
        self.children: list[list[int]] = [[] for _ in range(m.nbody)]
        for body in range(1, m.nbody):
            self.children[int(m.body_parentid[body])].append(body)
        self.geoms: list[list[int]] = [[] for _ in range(m.nbody)]
        for geom in range(m.ngeom):
            self.geoms[int(m.geom_bodyid[geom])].append(geom)
        self.joint_refs: dict[int, _JointRef] = {}
        self.articulations: list[_ArticulationInfo] = []
        self.dynamic_actors: dict[str, tuple[ActorBuilder, int]] = {}
        self.static_actors: list[ActorBuilder] = []
        self.kinematic_actors: list[ActorBuilder] = []
        self.body_builders: dict[int, ActorBuilder] = {}
        self.drives, self.actuators = self._actuators()
        self.used_names: set[str] = set()

    # ------------------------------------------------------------------------ #
    # Messages
    # ------------------------------------------------------------------------ #
    def structural(self, message: str) -> None:
        """Report an element that changes the mechanism."""
        if self.loader.strict:
            raise ValueError(f"{message} (set strict=False to skip it)")
        logger.warning("%s; skipped because strict is False.", message)

    def warn_once(self, key: str, message: str) -> None:
        if key not in self.warned:
            self.warned.add(key)
            logger.warning(message)

    # ------------------------------------------------------------------------ #
    # Names
    # ------------------------------------------------------------------------ #
    def body_name(self, body: int) -> str:
        return self.m.body(body).name or f"body_{body}"

    def joint_name(self, joint: int) -> str:
        m = self.m
        name = m.joint(joint).name
        if name:
            return name
        body = int(m.jnt_bodyid[joint])
        return f"{self.body_name(body)}_joint_{joint - int(m.body_jntadr[body])}"

    # ------------------------------------------------------------------------ #
    # Whole file
    # ------------------------------------------------------------------------ #
    def run(self) -> ParsedMJCFData:
        self._check_elements()
        for body in self.children[0]:
            self._top_level_body(body)
        if self.geoms[0]:
            world = ActorBuilder(scene=self.loader.scene)
            world.set_name("world")
            self._add_geoms(world, 0)
            self.static_actors.append(world)
        self._name_articulations()
        self._mimic_joints()
        self._collision_filters()
        self._log_options()
        return ParsedMJCFData(
            articulation_builders=[info.builder for info in self.articulations],
            actor_builders=[builder for builder, _ in self.dynamic_actors.values()],
            static_actor_builders=self.static_actors,
            kinematic_actor_builders=self.kinematic_actors,
            keyframes=self._keyframes(),
            actuators=self.actuators,
            cameras=[],
        )

    def _check_elements(self) -> None:
        m = self.m
        if m.nflex:
            self.structural("flex elements (deformables) are not supported")
        if m.nskin:
            self.warn_once("skin", "MJCF skins are not imported")
        tendon_equalities = {
            int(m.eq_obj1id[i]) for i in range(m.neq) if int(m.eq_type[i]) == 3
        } | {int(m.eq_obj2id[i]) for i in range(m.neq) if int(m.eq_type[i]) == 3}
        for tendon in range(m.ntendon):
            name = m.tendon(tendon).name or f"tendon_{tendon}"
            passive = (
                bool(m.tendon_limited[tendon])
                or float(m.tendon_stiffness[tendon]) != 0.0
                or float(m.tendon_damping[tendon]) != 0.0
                or float(m.tendon_frictionloss[tendon]) != 0.0
                or tendon in tendon_equalities
            )
            if passive:
                self.structural(
                    f"tendon {name!r} has limits, passive forces or an equality "
                    "constraint; tendons are not supported"
                )
            else:
                self.warn_once(
                    f"tendon {name}",
                    f"tendon {name!r} is not imported; actuators on it are skipped",
                )
        if m.npair:
            self.warn_once("pair", "MJCF contact pairs are not imported")
        if m.ncam:
            self.warn_once("camera", "MJCF cameras are not imported")
        if m.nlight:
            self.warn_once("light", "MJCF lights are not imported")
        if m.ntex:
            self.warn_once("texture", "MJCF textures are not imported")

    def _log_options(self) -> None:
        m = self.m
        logger.info(
            "MJCF <option> is not applied: timestep %g, gravity %s, integrator %d; the "
            "scene's simulation settings are used.",
            float(m.opt.timestep),
            [float(value) for value in m.opt.gravity],
            int(m.opt.integrator),
        )

    # ------------------------------------------------------------------------ #
    # Top-level bodies
    # ------------------------------------------------------------------------ #
    def _subtree(self, body: int) -> list[int]:
        bodies = [body]
        for child in self.children[body]:
            bodies.extend(self._subtree(child))
        return bodies

    def _joints(self, body: int) -> list[int]:
        m = self.m
        start = int(m.body_jntadr[body])
        return list(range(start, start + int(m.body_jntnum[body])))

    def _world_pose(self, body: int) -> PoseRecord:
        m = self.m
        pose = _pose(m.body_pos[body], m.body_quat[body])
        parent = int(m.body_parentid[body])
        return pose if parent == 0 else compose_poses(self._world_pose(parent), pose)

    def _top_level_body(self, body: int) -> None:
        m = self.m
        subtree = self._subtree(body)
        joints = self._joints(body)
        types = [int(m.jnt_type[joint]) for joint in joints]
        if int(m.body_mocapid[body]) >= 0:
            if len(subtree) > 1:
                self.structural(
                    f"mocap body {self.body_name(body)!r} has child bodies; only "
                    "childless mocap bodies are supported"
                )
            actor = self._actor(body)
            actor.mocap = True
            self.kinematic_actors.append(actor)
            return
        has_joints = any(self._joints(b) for b in subtree)
        if _FREE in types and len(subtree) == 1:
            self._check_free_joint(joints[0])
            gravcomp = float(m.body_gravcomp[body])
            if gravcomp != 0.0:
                self.warn_once(
                    f"gravcomp {body}",
                    f"body {self.body_name(body)!r} has gravity compensation "
                    f"{gravcomp}, which actors do not have; it is not imported",
                )
            actor = self._actor(body)
            self.dynamic_actors[actor.name] = (actor, int(m.jnt_qposadr[joints[0]]))
            return
        if not has_joints:
            for b in subtree:
                if self.geoms[b]:
                    self.static_actors.append(self._actor(b))
            return
        self._articulation(body, subtree)

    def _check_free_joint(self, joint: int) -> None:
        """Warn about the passive settings of a free joint, which are not imported."""
        m = self.m
        dofs = slice(int(m.jnt_dofadr[joint]), int(m.jnt_dofadr[joint]) + 6)
        settings = {
            "stiffness": float(m.jnt_stiffness[joint]),
            "damping": float(np.abs(m.dof_damping[dofs]).max()),
            "armature": float(np.abs(m.dof_armature[dofs]).max()),
            "friction loss": float(np.abs(m.dof_frictionloss[dofs]).max()),
        }
        found = [name for name, value in settings.items() if value != 0.0]
        if found:
            self.warn_once(
                "free joint settings",
                f"free joint {self.joint_name(joint)!r} has {', '.join(found)}, which "
                "MS4 does not import for free joints",
            )

    def _actor(self, body: int) -> ActorBuilder:
        builder = ActorBuilder(scene=self.loader.scene)
        builder.set_name(self.body_name(body))
        builder.initial_pose = self._world_pose(body)
        self._add_geoms(builder, body)
        self._set_mass(builder, body, 1.0)
        return builder

    def _articulation(self, top: int, subtree: list[int]) -> None:
        m = self.m
        builder = ArticulationBuilder(scene=self.loader.scene)
        info = _ArticulationInfo(builder=builder, bodies=subtree)
        self.articulations.append(info)
        joints = self._joints(top)
        free = [j for j in joints if int(m.jnt_type[j]) == _FREE]
        links: dict[int, LinkBuilder] = {}
        if free:
            self._check_free_joint(free[0])
            root = builder.create_link_builder()
            root.set_joint_properties(
                UndefinedJointRecord(name=self.joint_name(free[0]))
            )
            self._fill_link(root, top)
            builder.initial_pose = self._world_pose(top)
            info.floating_root = int(m.jnt_qposadr[free[0]])
            links[top] = root
        elif joints:
            world = builder.create_link_builder()
            world.set_name("world")
            world.set_joint_properties(FixedJointRecord(name="world_root"))
            links[top] = self._jointed_body(info, top, world)
        else:
            root = builder.create_link_builder()
            root.set_joint_properties(
                FixedJointRecord(name=f"{self.body_name(top)}_root")
            )
            self._fill_link(root, top)
            builder.initial_pose = self._world_pose(top)
            links[top] = root
        info.link_of_body[top] = links[top].link_name
        for body in subtree[1:]:
            parent = links[int(m.body_parentid[body])]
            links[body] = self._jointed_body(info, body, parent)
            info.link_of_body[body] = links[body].link_name

    def _fill_link(self, link: LinkBuilder, body: int, fraction: float = 1.0) -> None:
        link.set_name(self.body_name(body))
        self._add_geoms(link, body)
        self._set_mass(link, body, fraction)
        gravcomp = float(self.m.body_gravcomp[body])
        if gravcomp == 1.0:
            link.set_disable_gravity(True)
        elif gravcomp != 0.0:
            self.warn_once(
                f"gravcomp {body}",
                f"body {self.body_name(body)!r} has partial gravity compensation "
                f"{gravcomp}; it is not imported",
            )

    def _set_mass(self, builder: ActorBuilder, body: int, fraction: float) -> None:
        m = self.m
        builder.mass_properties = MassPropertiesRecord(
            mass=float(m.body_mass[body]) * fraction,
            cmass_local_pose=_pose(m.body_ipos[body], m.body_iquat[body]),
            inertia=_vector(np.asarray(m.body_inertia[body]) * fraction),
        )

    # ------------------------------------------------------------------------ #
    # Joints
    # ------------------------------------------------------------------------ #
    def _jointed_body(
        self, info: _ArticulationInfo, body: int, parent: LinkBuilder
    ) -> LinkBuilder:
        """Add a body below ``parent`` with its joints and return its link."""
        m = self.m
        builder = info.builder
        body_pose = _pose(m.body_pos[body], m.body_quat[body])
        joints: list[int] = []
        for joint in self._joints(body):
            kind = int(m.jnt_type[joint])
            if kind == _BALL:
                self.structural(
                    f"ball joint {self.joint_name(joint)!r} is not supported; it is "
                    "treated as fixed"
                )
                continue
            if kind == _FREE:
                raise ValueError(f"free joint {self.joint_name(joint)!r} below the top")
            joints.append(joint)

        if not joints:
            link = builder.create_link_builder(parent)
            link.set_joint_properties(
                FixedJointRecord(
                    name=f"{self.body_name(body)}_fixed",
                    pose_in_parent=body_pose,
                )
            )
            self._fill_link(link, body)
            return link

        if len(joints) == 1:
            link = builder.create_link_builder(parent)
            link.set_joint_properties(self._single_joint(joints[0], body_pose))
            self._fill_link(link, body)
            self._register_joint(info, joints[0], single_axis=True)
            return link

        if self._exact_multi_axis(joints):
            link = builder.create_link_builder(parent)
            link.set_joint_properties(self._multi_axis_joint(body, joints, body_pose))
            self._fill_link(link, body)
            for joint in joints:
                self._register_joint(info, joint, single_axis=False)
            return link

        # Split into a chain: joint k moves intermediate link k, the last joint the body.
        previous = parent
        for index, joint in enumerate(joints):
            link = builder.create_link_builder(previous)
            frame = body_pose if index == 0 else PoseRecord()
            link.set_joint_properties(self._single_joint(joint, frame))
            self._register_joint(info, joint, single_axis=True)
            if index < len(joints) - 1:
                link.set_name(f"{self.body_name(body)}__{self.joint_name(joint)}")
                self._set_mass(link, body, INTERMEDIATE_MASS_FRACTION)
            previous = link
        self._fill_link(
            previous, body, 1.0 - (len(joints) - 1) * INTERMEDIATE_MASS_FRACTION
        )
        return previous

    def _register_joint(
        self, info: _ArticulationInfo, joint: int, *, single_axis: bool
    ) -> None:
        self.joint_refs[joint] = _JointRef(
            builder=info.builder, name=self.joint_name(joint), single_axis=single_axis
        )
        info.qpos_addresses.append(int(self.m.jnt_qposadr[joint]))

    def _exact_multi_axis(self, joints: list[int]) -> bool:
        """Whether one multi-axis joint reproduces MuJoCo's motion of these joints."""
        m = self.m
        types = [int(m.jnt_type[joint]) for joint in joints]
        slides = types.count(_SLIDE)
        if types != [_SLIDE] * slides + [_HINGE] * (len(types) - slides):
            return False
        if slides > 3 or len(types) - slides > 3:
            return False
        hinges = [joint for joint in joints if int(m.jnt_type[joint]) == _HINGE]
        anchors = {tuple(float(x) for x in m.jnt_pos[joint]) for joint in hinges}
        if len(anchors) > 1:
            return False
        for i, first in enumerate(hinges):
            for second in hinges[i + 1 :]:
                dot = float(np.dot(m.jnt_axis[first], m.jnt_axis[second]))
                if abs(dot) > AXIS_TOLERANCE:
                    return False
        return all(float(m.qpos0[int(m.jnt_qposadr[j])]) == 0.0 for j in joints)

    def _joint_common(self, joint: int) -> dict[str, Any]:
        m = self.m
        dof = int(m.jnt_dofadr[joint])
        return {
            "damping": float(m.dof_damping[dof]),
            "friction": float(m.dof_frictionloss[dof]),
            "armature": float(m.dof_armature[dof]),
            "spring_stiffness": float(m.jnt_stiffness[joint]),
            "spring_rest": float(m.qpos_spring[int(m.jnt_qposadr[joint])]),
            "drive": self.drives.get(joint),
            "engine_params": {
                "mujoco:solreflimit": tuple(float(x) for x in m.jnt_solref[joint]),
                "mujoco:solimplimit": tuple(float(x) for x in m.jnt_solimp[joint]),
                "mujoco:limit_margin": float(m.jnt_margin[joint]),
            },
        }

    def _limits(self, joint: int) -> tuple[float, float]:
        m = self.m
        if not bool(m.jnt_limited[joint]):
            return UNBOUNDED_LIMITS
        return (float(m.jnt_range[joint][0]), float(m.jnt_range[joint][1]))

    def _single_joint(self, joint: int, body_pose: PoseRecord) -> JointRecord:
        """A hinge or slide; ``body_pose`` is the body frame in the parent link frame."""
        m = self.m
        kind = int(m.jnt_type[joint])
        ref = float(m.qpos0[int(m.jnt_qposadr[joint])])
        frame = PoseRecord(
            position=_vector(m.jnt_pos[joint]),
            orientation=quat_x_to_axis(_vector(m.jnt_axis[joint])),
        )
        if kind == _HINGE:
            motion = PoseRecord(orientation=quat_from_axis_angle((1.0, 0.0, 0.0), ref))
        else:
            motion = PoseRecord(position=(ref, 0.0, 0.0))
        common = self._joint_common(joint)
        poses = {
            "name": self.joint_name(joint),
            "pose_in_parent": compose_poses(body_pose, frame),
            "pose_in_child": compose_poses(frame, motion),
        }
        limits = self._limits(joint)
        if kind == _SLIDE:
            return PrismaticJointRecord(**poses, limits=limits, **common)
        if limits == UNBOUNDED_LIMITS:
            return ContinuousJointRecord(**poses, **common)
        return RevoluteJointRecord(**poses, limits=limits, **common)

    def _multi_axis_joint(
        self, body: int, joints: list[int], body_pose: PoseRecord
    ) -> MultiAxisJointRecord:
        m = self.m
        hinges = [j for j in joints if int(m.jnt_type[j]) == _HINGE]
        anchor = _vector(m.jnt_pos[hinges[0]]) if hinges else (0.0, 0.0, 0.0)
        frame = PoseRecord(position=anchor)
        axes: list[JointAxisRecord] = []
        for joint in joints:
            common = self._joint_common(joint)
            axes.append(
                JointAxisRecord(
                    name=self.joint_name(joint),
                    kind="prismatic"
                    if int(m.jnt_type[joint]) == _SLIDE
                    else "revolute",
                    axis=_vector(m.jnt_axis[joint]),
                    limits=self._limits(joint),
                    **common,
                )
            )
        return MultiAxisJointRecord(
            name="+".join(axis.name for axis in axes),
            pose_in_parent=compose_poses(body_pose, frame),
            pose_in_child=frame,
            axes=tuple(axes),
        )

    # ------------------------------------------------------------------------ #
    # Actuators
    # ------------------------------------------------------------------------ #
    def _actuators(self) -> tuple[dict[int, DriveRecord], list[MJCFActuator]]:
        m = self.m
        drives: dict[int, DriveRecord] = {}
        actuators: list[MJCFActuator] = []
        for actuator in range(m.nu):
            name = m.actuator(actuator).name or f"actuator_{actuator}"
            trntype = int(m.actuator_trntype[actuator])
            joint = int(m.actuator_trnid[actuator][0])
            if trntype not in (_TRN_JOINT, _TRN_JOINTINPARENT) or int(
                m.jnt_type[joint]
            ) not in (_SLIDE, _HINGE):
                self.warn_once(
                    f"actuator {name}",
                    f"actuator {name!r} does not drive one hinge or slide joint; skipped",
                )
                continue
            gear = float(m.actuator_gear[actuator][0])
            gain = float(m.actuator_gainprm[actuator][0])
            bias = [float(x) for x in m.actuator_biasprm[actuator][:3]]
            biastype = int(m.actuator_biastype[actuator])
            if (
                int(m.actuator_dyntype[actuator]) != _DYN_NONE
                or int(m.actuator_gaintype[actuator]) != _GAIN_FIXED
            ):
                self.warn_once(
                    f"actuator {name}",
                    f"actuator {name!r} has activation dynamics or a non-fixed gain; "
                    "skipped",
                )
                continue
            kind: Literal["position", "velocity", "effort"]
            if biastype == _BIAS_NONE:
                kind, stiffness, damping = "effort", 0.0, 0.0
            elif biastype == _BIAS_AFFINE and bias[0] == 0.0 and bias[1] == -gain:
                kind, stiffness, damping = (
                    "position",
                    gear * gear * gain,
                    -gear * gear * bias[2],
                )
            elif (
                biastype == _BIAS_AFFINE
                and bias[0] == 0.0
                and bias[1] == 0.0
                and bias[2] == -gain
            ):
                kind, stiffness, damping = "velocity", 0.0, gear * gear * gain
            else:
                self.warn_once(
                    f"actuator {name}",
                    f"actuator {name!r} is not a position, velocity or motor actuator; "
                    "skipped",
                )
                continue
            limits: list[float] = []
            if bool(m.actuator_forcelimited[actuator]):
                low, high = (float(x) for x in m.actuator_forcerange[actuator])
                if -low != high:
                    self.warn_once(
                        f"asymmetric {name}",
                        f"actuator {name!r} has an asymmetric force range; the larger "
                        "magnitude is used",
                    )
                limits.append(abs(gear) * max(abs(low), abs(high)))
            elif kind == "effort" and bool(m.actuator_ctrllimited[actuator]):
                low, high = (float(x) for x in m.actuator_ctrlrange[actuator])
                limits.append(abs(gear * gain) * max(abs(low), abs(high)))
            if bool(m.jnt_actfrclimited[joint]):
                low, high = (float(x) for x in m.jnt_actfrcrange[joint])
                limits.append(max(abs(low), abs(high)))
            ctrl_range = (
                (
                    float(m.actuator_ctrlrange[actuator][0]),
                    float(m.actuator_ctrlrange[actuator][1]),
                )
                if bool(m.actuator_ctrllimited[actuator])
                else None
            )
            actuators.append(
                MJCFActuator(
                    name=name,
                    joint=self.joint_name(joint),
                    kind=kind,
                    gear=gear,
                    ctrl_range=ctrl_range,
                )
            )
            if joint in drives:
                self.warn_once(
                    f"actuators of {joint}",
                    f"joint {self.joint_name(joint)!r} has several actuators; the first "
                    "one gives its drive",
                )
                continue
            drives[joint] = DriveRecord(
                mode=kind,
                stiffness=stiffness,
                damping=damping,
                force_limit=min(limits) if limits else float("inf"),
            )
        return drives, actuators

    # ------------------------------------------------------------------------ #
    # Geoms
    # ------------------------------------------------------------------------ #
    def _add_geoms(self, builder: ActorBuilder, body: int) -> None:
        self.body_builders[body] = builder
        for geom in self.geoms[body]:
            collision, visual = self._geom(geom)
            if collision is not None:
                builder.collision_records.append(collision)
            if visual is not None:
                builder.visual_records.append(visual)

    def _geom(self, geom: int) -> tuple[CollisionRecord | None, VisualRecord | None]:
        m = self.m
        kind = int(m.geom_type[geom])
        name = m.geom(geom).name
        if kind in (_HFIELD, _SDF):
            self.structural(
                f"geom {name or geom!r} is a {'height field' if kind == _HFIELD else 'SDF'}"
                ", which is not supported"
            )
            return None, None
        pose = _pose(m.geom_pos[geom], m.geom_quat[geom])
        size = [float(x) for x in m.geom_size[geom]]
        collides = int(m.geom_contype[geom]) != 0 or int(m.geom_conaffinity[geom]) != 0
        visible = int(m.geom_group[geom]) in self.loader.visual_groups
        collision: CollisionRecord | None = None
        visual: VisualRecord | None = None
        x_pose = compose_poses(pose, PoseRecord(orientation=_Z_TO_X))
        if collides:
            friction = [float(x) for x in m.geom_friction[geom]]
            shared: dict[str, Any] = {
                "name": name,
                "material": PhysicalMaterialRecord(
                    static_friction=friction[0], dynamic_friction=friction[0]
                ),
                "collision_type": int(m.geom_contype[geom]),
                "collision_affinity": int(m.geom_conaffinity[geom]),
                "engine_params": {
                    "mujoco:condim": int(m.geom_condim[geom]),
                    "mujoco:priority": int(m.geom_priority[geom]),
                    "mujoco:solmix": float(m.geom_solmix[geom]),
                    "mujoco:solref": tuple(float(x) for x in m.geom_solref[geom]),
                    "mujoco:solimp": tuple(float(x) for x in m.geom_solimp[geom]),
                    "mujoco:margin": float(m.geom_margin[geom]),
                    "mujoco:gap": float(m.geom_gap[geom]),
                    "mujoco:friction_torsional": friction[1],
                    "mujoco:friction_rolling": friction[2],
                },
            }
            if kind == _PLANE:
                collision = PlaneCollisionRecord(pose=pose, **shared)
            elif kind == _SPHERE:
                collision = SphereCollisionRecord(pose=pose, radius=size[0], **shared)
            elif kind == _CAPSULE:
                collision = CapsuleCollisionRecord(
                    pose=x_pose, radius=size[0], half_length=size[1], **shared
                )
            elif kind == _CYLINDER:
                collision = CylinderCollisionRecord(
                    pose=x_pose, radius=size[0], half_length=size[1], **shared
                )
            elif kind == _BOX:
                collision = BoxCollisionRecord(
                    pose=pose, half_size=_vector(size), **shared
                )
            elif kind == _ELLIPSOID:
                collision = EllipsoidCollisionRecord(
                    pose=pose, radii=_vector(size), **shared
                )
            elif kind == _MESH:
                collision = ConvexMeshCollisionRecord(
                    pose=pose,
                    mesh=self._compiled_mesh(int(m.geom_dataid[geom])),
                    **shared,
                )
        if visible:
            if kind == _PLANE:
                visual = PlaneVisualRecord(
                    name=name,
                    pose=pose,
                    width=2.0 * size[0] if size[0] > 0.0 else 10.0,
                    length=2.0 * size[1] if size[1] > 0.0 else 10.0,
                )
            elif kind == _SPHERE:
                visual = SphereVisualRecord(name=name, pose=pose, radius=size[0])
            elif kind == _CAPSULE:
                visual = CapsuleVisualRecord(
                    name=name, pose=x_pose, radius=size[0], half_length=size[1]
                )
            elif kind == _CYLINDER:
                visual = CylinderVisualRecord(
                    name=name, pose=x_pose, radius=size[0], half_length=size[1]
                )
            elif kind == _BOX:
                visual = BoxVisualRecord(name=name, pose=pose, half_size=_vector(size))
            elif kind == _ELLIPSOID:
                visual = MeshVisualRecord(
                    name=name, pose=pose, mesh=_ellipsoid_mesh(size)
                )
            elif kind == _MESH:
                visual = self._mesh_visual(name, pose, int(m.geom_dataid[geom]))
            if visual is not None:
                material = VisualMaterialRecord(base_color=self._rgba(geom))
                visual = replace(visual, material=material)
        return collision, visual

    def _rgba(self, geom: int) -> tuple[float, float, float, float]:
        """A geom's colour as MuJoCo draws it: its own rgba unless that is the default
        and it has a material."""
        m = self.m
        rgba = tuple(float(x) for x in m.geom_rgba[geom])
        material = int(m.geom_matid[geom])
        if material >= 0 and rgba == DEFAULT_GEOM_RGBA:
            rgba = tuple(float(x) for x in m.mat_rgba[material])
        return (rgba[0], rgba[1], rgba[2], rgba[3])

    def _compiled_mesh(self, mesh: int) -> MeshData:
        m = self.m
        vert = int(m.mesh_vertadr[mesh])
        face = int(m.mesh_faceadr[mesh])
        return MeshData(
            vertices=np.asarray(
                m.mesh_vert[vert : vert + int(m.mesh_vertnum[mesh])], dtype=np.float64
            ),
            faces=np.asarray(
                m.mesh_face[face : face + int(m.mesh_facenum[mesh])], dtype=np.int32
            ),
        )

    def _mesh_path(self, mesh: int) -> str:
        m = self.m
        address = int(m.mesh_pathadr[mesh])
        if address < 0:
            return ""
        paths: bytes = m.paths
        return paths[address : paths.index(b"\0", address)].decode()

    def _mesh_visual(self, name: str, pose: PoseRecord, mesh: int) -> MeshVisualRecord:
        m = self.m
        path = self._mesh_path(mesh)
        if path and path.lower().endswith(TRIMESH_EXTENSIONS) and os.path.isfile(path):
            # Compiled vertices are the scaled file vertices moved into the frame
            # (mesh_pos, mesh_quat); undo that offset to place the file itself.
            offset = _pose(m.mesh_pos[mesh], m.mesh_quat[mesh])
            return MeshVisualRecord(
                name=name,
                pose=compose_poses(pose, invert_pose(offset)),
                filename=path,
                scale=_vector(m.mesh_scale[mesh]),
            )
        return MeshVisualRecord(name=name, pose=pose, mesh=self._compiled_mesh(mesh))

    # ------------------------------------------------------------------------ #
    # Couplings and filters
    # ------------------------------------------------------------------------ #
    def _name_articulations(self) -> None:
        single = len(self.articulations) == 1
        for info in self.articulations:
            top = self.body_name(info.bodies[0])
            if self.loader.name:
                name = self.loader.name if single else f"{self.loader.name}-{top}"
            else:
                name = top
            info.builder.set_name(name)

    def _mimic_joints(self) -> None:
        m = self.m
        for index in range(m.neq):
            kind = int(m.eq_type[index])
            name = m.equality(index).name or f"equality_{index}"
            if kind != _EQ_JOINT:
                self.structural(
                    f"equality {name!r} is a connect, weld, tendon or flex constraint, "
                    "which is not supported"
                )
                continue
            if not bool(m.eq_active0[index]):
                self.warn_once(
                    f"inactive {name}",
                    f"equality {name!r} is inactive at the start; not imported",
                )
                continue
            follower, leader = int(m.eq_obj1id[index]), int(m.eq_obj2id[index])
            coefficients = [float(x) for x in m.eq_data[index][:5]]
            a = self.joint_refs.get(follower)
            b = self.joint_refs.get(leader) if leader >= 0 else None
            if (
                a is None
                or b is None
                or a.builder is not b.builder
                or not (a.single_axis and b.single_axis)
                or any(c != 0.0 for c in coefficients[2:])
            ):
                self.structural(
                    f"equality {name!r} is not a linear coupling of two single-axis "
                    "joints of one articulation"
                )
                continue
            # MuJoCo: q1 - q1_0 = c0 + c1 (q2 - q2_0), with q_0 the reference positions.
            q1_0 = float(m.qpos0[int(m.jnt_qposadr[follower])])
            q2_0 = float(m.qpos0[int(m.jnt_qposadr[leader])])
            c0, c1 = coefficients[0], coefficients[1]
            solref = tuple(float(x) for x in m.eq_solref[index])
            solimp = tuple(float(x) for x in m.eq_solimp[index])
            if solref != EQUALITY_SOLREF or solimp != EQUALITY_SOLIMP:
                self.warn_once(
                    f"equality solver {name}",
                    f"equality {name!r} sets solref {solref} or solimp {solimp}; Newton "
                    "gives mimic joints MuJoCo's defaults",
                )
            a.builder.add_mimic_joint(
                a.name, b.name, multiplier=c1, offset=c0 + q1_0 - c1 * q2_0
            )

    def _collision_filters(self) -> None:
        """Disable the link pairs MuJoCo never collides: one weld group, a weld group
        and its parent group (neither the world), and ``<exclude>`` pairs."""
        mujoco = _mujoco()

        m = self.m
        weld = [int(x) for x in m.body_weldid]
        parent_weld = [weld[int(m.body_parentid[weld[b]])] for b in range(m.nbody)]
        filter_parent = not (
            int(m.opt.disableflags) & int(mujoco.mjtDisableBit.mjDSBL_FILTERPARENT)
        )
        excluded = {
            (int(signature) >> 16, int(signature) & 0xFFFF)
            for signature in m.exclude_signature
        }
        for info in self.articulations:
            bodies = [b for b in info.bodies if self._collides(b)]
            for i, first in enumerate(bodies):
                for second in bodies[i + 1 :]:
                    same = weld[first] == weld[second]
                    family = (
                        filter_parent
                        and weld[first] != 0
                        and weld[second] != 0
                        and (
                            weld[first] == parent_weld[second]
                            or weld[second] == parent_weld[first]
                        )
                    )
                    exclude = (first, second) in excluded or (second, first) in excluded
                    if same or family or exclude:
                        info.builder.disable_collision_between(
                            info.link_of_body[first], info.link_of_body[second]
                        )
        articulation_of_body = {
            body: info.builder for info in self.articulations for body in info.bodies
        }
        for first, second in sorted(excluded):
            if first in articulation_of_body and (
                articulation_of_body[first] is articulation_of_body.get(second)
            ):
                continue  # The articulation already owns this pair.
            first_builder = self.body_builders.get(first)
            second_builder = self.body_builders.get(second)
            if (
                first_builder is not None
                and second_builder is not None
                and first_builder is not second_builder
            ):
                first_builder.disable_collision_with(second_builder)

    def _collides(self, body: int) -> bool:
        m = self.m
        return any(
            int(m.geom_contype[g]) != 0 or int(m.geom_conaffinity[g]) != 0
            for g in self.geoms[body]
        )

    # ------------------------------------------------------------------------ #
    # Keyframes
    # ------------------------------------------------------------------------ #
    def _keyframes(self) -> dict[str, MJCFKeyframe]:
        m = self.m
        keyframes: dict[str, MJCFKeyframe] = {}
        for key in range(m.nkey):
            name = m.key(key).name or f"key_{key}"
            qpos = np.asarray(m.key_qpos[key], dtype=np.float64)
            positions: dict[str, Array] = {}
            roots: dict[str, PoseRecord] = {}
            for info in self.articulations:
                positions[info.builder.name] = qpos[info.qpos_addresses].copy()
                if info.floating_root is not None:
                    a = info.floating_root
                    roots[info.builder.name] = _pose(
                        qpos[a : a + 3], qpos[a + 3 : a + 7]
                    )
            for actor_name, (_, a) in self.dynamic_actors.items():
                roots[actor_name] = _pose(qpos[a : a + 3], qpos[a + 3 : a + 7])
            keyframes[name] = MJCFKeyframe(qpos=positions, root_poses=roots)
        return keyframes


def _ellipsoid_mesh(radii: Sequence[float]) -> MeshData:
    """An icosphere scaled to an ellipsoid's radii."""
    import trimesh

    sphere = trimesh.creation.icosphere(  # pyright: ignore[reportUnknownMemberType]
        subdivisions=ELLIPSOID_SUBDIVISIONS
    )
    return MeshData(
        vertices=np.asarray(sphere.vertices, dtype=np.float64) * np.asarray(radii[:3]),
        faces=np.asarray(sphere.faces, dtype=np.int32),
    )


__all__ = ["MJCFActuator", "MJCFKeyframe", "MJCFLoader", "ParsedMJCFData"]
