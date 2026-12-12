# Loads USD files through OpenUSD's UsdPhysics parser into backend-agnostic builders.

from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from importlib import metadata
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Literal, TypedDict, cast

import numpy as np

from mani_skill.sim.core.builders.actor import ActorBuilder
from mani_skill.sim.core.builders.articulation import (
    ArticulationBuilder,
    LinkBuilder,
)
from mani_skill.sim.core.builders.pose_math import (
    compose_poses,
    invert_pose,
    quat_from_axis_angle,
    quat_from_matrix,
    quat_normalize,
    quat_rotate,
    quat_to_matrix,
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
    JointLimitResponse,
    JointRecord,
    MassPropertiesRecord,
    MeshData,
    MeshVisualRecord,
    MultiAxisJointRecord,
    NonconvexMeshCollisionRecord,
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
from mani_skill.sim.core.loaders.mjcf import (
    EQUALITY_SOLIMP,
    EQUALITY_SOLREF,
    INTERMEDIATE_MASS_FRACTION,
)
from mani_skill.utils.logging import logger

if TYPE_CHECKING:
    from mani_skill.envs.scene import ManiSkillScene
    from mani_skill.sim.core.entities.articulation import Articulation

Array = np.ndarray[Any, Any]

USD_INSTALL_HINT = (
    "reading USD files needs usd-core; install it with: pip install 'mani-skill[usd]'"
)

DEFAULT_DENSITY = 1000.0
"""UsdPhysics' density, in kg/m³, of a collider that no authored density reaches."""

CONE_SEGMENTS = 64
"""Segments around the axis of the convex mesh that stands in for a cone, and for a
capsule or cylinder whose cross-section a scale makes elliptic."""

SCALE_TOLERANCE = 1e-6
"""Relative difference under which two scale factors count as equal, and the largest
deviation from orthonormal of the axes of a transform without shear. USD stores scales
and orientations in single precision."""

CONSISTENCY_POSITION_TOLERANCE = 1e-4
CONSISTENCY_ANGLE_TOLERANCE = 1e-3
"""Largest difference, in meters and radians, between a body pose written in the file
and the pose its joints give it before the loader warns."""

USD_AXIS_TOLERANCE = 1e-6
"""Largest cosine between joint axes, and distance in meters between joint anchors,
that still count as orthogonal and equal when joints combine into one multi-axis
joint. USD stores joint frames in single precision; the axes are then made exactly
orthogonal."""

_DEG = math.pi / 180.0
_REMOTE = re.compile(r"[A-Za-z][A-Za-z0-9+.-]+:")
"""A URL scheme (two or more letters, so not a Windows drive)."""
_AXIS_VECTORS: dict[str, Vector3] = {
    "X": (1.0, 0.0, 0.0),
    "Y": (0.0, 1.0, 0.0),
    "Z": (0.0, 0.0, 1.0),
}
_D6_DOFS = ("transX", "transY", "transZ", "rotX", "rotY", "rotZ")
_MUJOCO_SOLIMP = (0.9, 0.95, 0.001, 0.5, 2.0)
_MJC_FALLBACKS: dict[str, dict[str, object]] = {
    "MjcJointAPI": {
        "mjc:solreflimit": (0.02, 1.0),
        "mjc:solimplimit": _MUJOCO_SOLIMP,
        "mjc:margin": 0.0,
    },
    "MjcCollisionAPI": {
        "mjc:condim": 3,
        "mjc:solref": (0.02, 1.0),
        "mjc:solimp": _MUJOCO_SOLIMP,
        "mjc:margin": 0.0,
        "mjc:gap": 0.0,
    },
}
"""The MjcPhysics schema's fallbacks (MuJoCo's defaults) of the MuJoCo solver settings
the loader reads. An applied API schema's unwritten attribute has its fallback value,
but usd-core only knows it when the schema is registered; mujoco-usd-converter writes
only the settings that differ from MuJoCo's defaults, and Newton's own defaults differ
(it derives a joint limit's solref from its limit stiffness)."""
_Y_UP_TO_Z_UP = np.array(
    [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0, 0, 0, 1.0]]
)
"""Rotation by +90° about x: a Y-up stage's y-axis becomes z."""


@dataclass(frozen=True)
class USDActuator:
    """An ``MjcActuator`` of the file, kept for controllers that want MuJoCo's control
    space."""

    name: str
    joint: str
    kind: Literal["position", "velocity", "effort"]
    gear: float
    ctrl_range: tuple[float, float] | None


class ParsedUSDData(TypedDict):
    """Builders and metadata of one USD file."""

    articulation_builders: list[ArticulationBuilder]
    actor_builders: list[ActorBuilder]
    static_actor_builders: list[ActorBuilder]
    kinematic_actor_builders: list[ActorBuilder]
    initial_joint_positions: dict[str, dict[str, float]]
    """Joint positions written in the file (``state:*:physics:position``), by
    articulation name and joint name; joints without one start at zero."""
    initial_joint_velocities: dict[str, dict[str, float]]
    """Initial joint velocities, in metres/s or radians/s, grouped by articulation."""
    actuators: list[USDActuator]
    cameras: list[Any]


class USDLoader:
    """Load USD files into backend-agnostic builders through OpenUSD's UsdPhysics parser.

    The stage is composed by OpenUSD (references, payloads, sublayers, variants and
    instancing) and read by ``UsdPhysics.LoadUsdPhysicsFromRange``. Lengths are converted
    with ``metersPerUnit`` (1 when it is not written), masses with ``kilogramsPerUnit``,
    angles from degrees, and a Y-up stage is turned Z-up.

    Optional Newton attributes override other sources only when the composed
    stage supplies a value at default time. Registering a schema at import
    time does not create an authored setting. Applied MjcPhysics APIs retain
    the loader's explicit defaults even without an installed schema plugin.

    Structure:

    - Rigid bodies connected by joints become articulations, one per connected group.
      A root body jointed to the world by a fixed joint is a fixed root; one jointed to
      the world by a moving joint gets a fixed root link named ``world``; a root without
      a world joint is floating.
    - Several joints between one pair of bodies are combined like the joints of one
      MJCF body: one multi-axis joint when it represents them exactly, otherwise a chain
      of intermediate links named ``<body>__<joint>``.
    - A rigid body without joints becomes a dynamic actor, a kinematic one a kinematic
      actor, and one with ``rigidBodyEnabled = false`` a static actor. Colliders outside
      rigid bodies become static actors, one per prim at the first level of the scene
      root (``root_path``, or the default prim when ``root_path`` is ``/``).
    - Masses follow UsdPhysics' rules and are computed in double precision.

    Elements that change degrees of freedom or couple joints (spherical, distance and
    custom joints, joints excluded from articulations or closing loops, tendons,
    connect and weld constraints, missing or remote layers) raise ``ValueError`` when
    ``strict`` is True and are skipped with a warning otherwise. Elements that do not
    affect the mechanism (cameras, lights, textures, soft bodies, engine settings MS4
    has no counterpart for) are skipped with one warning each.
    """

    def __init__(self, scene: ManiSkillScene | None = None) -> None:
        """Create a loader.

        Args:
            scene: Scene in which loaded builders are built.
        """
        self.scene = scene
        self.name = ""
        """Name of the loaded articulation when the file holds exactly one; defaults to
        the name of the prim with ``ArticulationRootAPI``, or of the root body."""
        self.strict = True
        """Whether elements that change the mechanism raise instead of being skipped."""
        self.root_path = "/"
        """Only prims at or below this path are loaded."""
        self.visual_purposes: tuple[str, ...] = ("default", "render")
        """Purposes of the geometry that gets visual records."""

    def parse(self, usd_file: str) -> ParsedUSDData:
        """Parse a USD file into builders without building them.

        Args:
            usd_file: Path of the USD file.

        Returns:
            The builders, initial joint state and actuators of the file.

        Raises:
            ImportError: If usd-core is not installed.
            ValueError: If the file cannot be opened, or if ``strict`` and the file uses
                an element that changes the mechanism.
        """
        return _Parser(self, usd_file).run()

    def load_file_as_articulation_builder(self, usd_file: str) -> ArticulationBuilder:
        """Parse a USD file that holds exactly one articulation.

        The file's actors, such as a floor, are not loaded; a warning names them.

        Raises:
            ValueError: If the file does not hold exactly one articulation.
        """
        parsed = self.parse(usd_file)
        builders = parsed["articulation_builders"]
        if len(builders) != 1:
            raise ValueError(
                f"{usd_file} holds {len(builders)} articulations; expected exactly one"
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
                usd_file,
                ", ".join(repr(name) for name in actors),
            )
        return builders[0]

    def load(
        self,
        usd_file: str,
        name: str | None = None,
        scene_idxs: Sequence[int] | None = None,
    ) -> Articulation:
        """Parse a USD file holding one articulation and build it in the scene.

        Args:
            usd_file: Path of the USD file.
            name: Articulation name. Defaults to the loader name or the file's.
            scene_idxs: Parallel scene indices. Defaults to every environment.

        Returns:
            The built articulation.
        """
        if name is not None:
            self.name = name
        builder = self.load_file_as_articulation_builder(usd_file)
        if scene_idxs is not None:
            builder.set_scene_idxs(list(scene_idxs))
        return builder.build()


def _pxr() -> Any:
    """Import the OpenUSD modules, which usd-core provides without type stubs."""
    try:
        from pxr import (  # pyright: ignore[reportMissingTypeStubs]
            Gf,  # pyright: ignore[reportUnknownVariableType]
            Sdf,  # pyright: ignore[reportUnknownVariableType]
            Usd,  # pyright: ignore[reportUnknownVariableType]
            UsdGeom,  # pyright: ignore[reportUnknownVariableType]
            UsdPhysics,  # pyright: ignore[reportUnknownVariableType]
            UsdShade,  # pyright: ignore[reportUnknownVariableType]
            UsdUtils,  # pyright: ignore[reportUnknownVariableType]
        )
    except ImportError as error:
        raise ImportError(USD_INSTALL_HINT) from error
    return SimpleNamespace(
        Gf=Gf,
        Sdf=Sdf,
        Usd=Usd,
        UsdGeom=UsdGeom,
        UsdPhysics=UsdPhysics,
        UsdShade=UsdShade,
        UsdUtils=UsdUtils,
    )


# ---------------------------------------------------------------------------- #
# Small helpers
# ---------------------------------------------------------------------------- #
def _vector(values: Any) -> Vector3:
    return (float(values[0]), float(values[1]), float(values[2]))


def _xyzw(quaternion: Any) -> Quaternion:
    """Convert a ``Gf.Quat`` to the records' (x, y, z, w)."""
    imaginary = quaternion.GetImaginary()
    return (
        float(imaginary[0]),
        float(imaginary[1]),
        float(imaginary[2]),
        float(quaternion.GetReal()),
    )


def _matrix(pose: PoseRecord) -> Array:
    """The 4x4 matrix of a pose, acting on column vectors."""
    matrix = np.eye(4)
    matrix[:3, :3] = quat_to_matrix(pose.orientation)
    matrix[:3, 3] = pose.position
    return matrix


def _split(matrix: Array) -> tuple[PoseRecord, Array, bool]:
    """Split an affine matrix into a rigid pose and a scale along the pose's axes.

    Returns:
        The pose, the scale (negative along z when the matrix mirrors) and whether the
        matrix has shear, in which case the pose is only approximate.
    """
    linear = matrix[:3, :3]
    scale = np.linalg.norm(linear, axis=0)
    if float(scale.min()) <= 0.0:
        return PoseRecord(position=_vector(matrix[:3, 3])), scale, True
    rotation = linear / scale
    sheared = float(np.abs(rotation.T @ rotation - np.eye(3)).max()) > SCALE_TOLERANCE
    if float(np.linalg.det(rotation)) < 0.0:
        scale[2] = -scale[2]
        rotation[:, 2] = -rotation[:, 2]
    pose = PoseRecord(
        position=_vector(matrix[:3, 3]), orientation=quat_from_matrix(rotation)
    )
    return pose, scale, sheared


def _uniform(values: Iterable[float]) -> bool:
    magnitudes = [abs(v) for v in values]
    return max(magnitudes) - min(magnitudes) <= SCALE_TOLERANCE * max(magnitudes)


def _z_to_axis(axis: str) -> Quaternion:
    """The rotation that turns z onto a USD axis token, for planes."""
    if axis == "X":
        return quat_from_axis_angle((0.0, 1.0, 0.0), 0.5 * math.pi)
    if axis == "Y":
        return quat_from_axis_angle((1.0, 0.0, 0.0), -0.5 * math.pi)
    return (0.0, 0.0, 0.0, 1.0)


def _pose_close(a: PoseRecord, b: PoseRecord) -> tuple[float, float]:
    """Position and angle difference of two poses."""
    distance = math.dist(a.position, b.position)
    dot = abs(sum(x * y for x, y in zip(a.orientation, b.orientation)))
    return distance, 2.0 * math.acos(min(1.0, dot))


def _unique_names(paths: Sequence[str]) -> dict[str, str]:
    """Name every prim path by its last element; paths that share one are named by
    their shortest distinguishing tail of path elements, joined with ``__``."""
    groups: dict[str, list[str]] = defaultdict(list)
    for path in paths:
        groups[path.rsplit("/", 1)[-1]].append(path)
    names: dict[str, str] = {}
    for name, members in groups.items():
        if len(members) == 1:
            names[members[0]] = name
            continue
        parts = [member.strip("/").split("/") for member in members]
        depth = 2
        while depth < max(len(p) for p in parts) and len(
            {tuple(p[-depth:]) for p in parts}
        ) < len(parts):
            depth += 1
        for member, elements in zip(members, parts):
            names[member] = "__".join(elements[-depth:])
    taken: set[str] = set()
    for path in paths:
        name = names[path]
        candidate, index = name, 1
        while candidate in taken:
            candidate = f"{name}_{index}"
            index += 1
        names[path] = candidate
        taken.add(candidate)
    return names


# ---------------------------------------------------------------------------- #
# Geometry
# ---------------------------------------------------------------------------- #
ShapeKind = Literal[
    "box", "sphere", "ellipsoid", "capsule", "cylinder", "plane", "mesh"
]


@dataclass
class _Shape:
    """A shape in the frame of the entity that holds it, in meters."""

    kind: ShapeKind
    pose: PoseRecord
    size: tuple[float, ...] = ()
    """Box half sizes, sphere radius, ellipsoid radii, capsule or cylinder radius and
    half length along x, or plane width and length."""
    mesh: MeshData | None = None
    """Mesh vertices in the frame of ``pose``."""


def _triangle_mesh(
    points: Array, counts: Sequence[int], indices: Sequence[int], flip: bool
) -> MeshData:
    """Fan-triangulate the polygons of a USD mesh."""
    faces: list[tuple[int, int, int]] = []
    start = 0
    for count in counts:
        polygon = indices[start : start + count]
        for k in range(1, count - 1):
            if flip:
                faces.append((polygon[0], polygon[k + 1], polygon[k]))
            else:
                faces.append((polygon[0], polygon[k], polygon[k + 1]))
        start += count
    return MeshData(
        vertices=np.asarray(points, dtype=np.float64),
        faces=np.asarray(faces, dtype=np.int32).reshape(-1, 3),
    )


def _transform_mesh(mesh: MeshData, matrix: Array) -> MeshData:
    """Apply an affine matrix to a mesh, keeping its faces outward when it mirrors."""
    vertices = mesh.vertices @ matrix[:3, :3].T + matrix[:3, 3]
    faces = mesh.faces
    if float(np.linalg.det(matrix[:3, :3])) < 0.0:
        faces = faces[:, ::-1].copy()
    return MeshData(vertices=vertices, faces=faces)


def _revolved_mesh(
    radius_bottom: float, radius_top: float, half_height: float, caps: bool
) -> MeshData:
    """A convex cylinder, truncated cone or cone (``radius_top`` 0) along x, or with
    ``caps`` a capsule whose ends may have different radii."""
    import trimesh

    if caps:
        # The convex hull of the two end spheres.
        sphere = _icosphere(1.0).vertices
        vertices = np.concatenate(
            [
                sphere * radius_bottom - [0.0, 0.0, half_height],
                sphere * radius_top + [0.0, 0.0, half_height],
            ]
        )
    else:
        angles = np.linspace(0.0, 2.0 * math.pi, CONE_SEGMENTS, endpoint=False)
        ring = np.stack([np.cos(angles), np.sin(angles)], axis=1)
        bottom = np.column_stack(
            [radius_bottom * ring, np.full(CONE_SEGMENTS, -half_height)]
        )
        if radius_top > 0.0:
            top = np.column_stack(
                [radius_top * ring, np.full(CONE_SEGMENTS, half_height)]
            )
        else:
            top = np.array([[0.0, 0.0, half_height]])
        vertices = np.concatenate([bottom, top])
    hull = cast(
        "trimesh.Trimesh",
        trimesh.convex.convex_hull(vertices),  # pyright: ignore[reportUnknownMemberType]
    )
    vertices = np.asarray(hull.vertices, dtype=np.float64)
    faces = np.asarray(hull.faces, dtype=np.int32)
    # Built along z; the records' axis is x.
    z_to_x = quat_to_matrix(quat_x_to_axis((0.0, 0.0, 1.0))).T
    return MeshData(vertices=vertices @ z_to_x.T, faces=faces)


def _unit_mass(shape: _Shape, convex: bool) -> tuple[float, Array, Array] | None:
    """Volume, center of mass and inertia at unit density of a shape, in its entity
    frame. ``convex`` takes a mesh's convex hull."""
    size = shape.size
    if shape.kind == "plane":
        return None
    if shape.kind == "box":
        hx, hy, hz = size
        volume = 8.0 * hx * hy * hz
        local = (
            volume
            / 3.0
            * np.diag([hy * hy + hz * hz, hx * hx + hz * hz, hx * hx + hy * hy])
        )
    elif shape.kind == "sphere":
        r = size[0]
        volume = 4.0 / 3.0 * math.pi * r**3
        local = np.eye(3) * 0.4 * volume * r * r
    elif shape.kind == "ellipsoid":
        a, b, c = size
        volume = 4.0 / 3.0 * math.pi * a * b * c
        local = volume / 5.0 * np.diag([b * b + c * c, a * a + c * c, a * a + b * b])
    elif shape.kind == "cylinder":
        r, h = size
        volume = math.pi * r * r * 2.0 * h
        across = volume * (3.0 * r * r + 4.0 * h * h) / 12.0
        local = np.diag([0.5 * volume * r * r, across, across])
    elif shape.kind == "capsule":
        # MuJoCo's exact capsule inertia (mjCGeom::SetInertia), along x.
        r, h = size
        height = 2.0 * h
        volume = math.pi * r * r * (height + 4.0 / 3.0 * r)
        sphere = volume * 4.0 * r / (4.0 * r + 3.0 * height)
        cylinder = volume - sphere
        across = cylinder * (3.0 * r * r + height * height) / 12.0
        along = cylinder * r * r / 2.0
        cap = 2.0 * sphere * r * r / 5.0
        across += cap + sphere * height * (3.0 * r + 2.0 * height) / 8.0
        local = np.diag([along + cap, across, across])
    else:
        assert shape.mesh is not None
        import trimesh

        mesh = trimesh.Trimesh(
            vertices=shape.mesh.vertices, faces=shape.mesh.faces, process=False
        )
        if convex:
            mesh = mesh.convex_hull
        volume = float(mesh.volume)  # pyright: ignore[reportUnknownArgumentType]
        if volume <= 0.0:
            return None
        com = np.asarray(mesh.center_mass, dtype=np.float64)
        inertia = np.asarray(mesh.moment_inertia, dtype=np.float64)
        rotation = quat_to_matrix(shape.pose.orientation)
        return (
            volume,
            rotation @ com + np.asarray(shape.pose.position),
            rotation @ inertia @ rotation.T,
        )
    rotation = quat_to_matrix(shape.pose.orientation)
    return (
        volume,
        np.asarray(shape.pose.position, dtype=np.float64),
        rotation @ local @ rotation.T,
    )


def _principal(inertia: Array) -> tuple[Quaternion, Vector3]:
    """Principal axes and moments of an inertia tensor."""
    off_diagonal = inertia - np.diag(np.diag(inertia))
    if float(np.abs(off_diagonal).max()) <= 1e-12 * max(
        float(np.trace(inertia)), 1e-300
    ):
        return (0.0, 0.0, 0.0, 1.0), _vector(np.diag(inertia))
    moments, axes = np.linalg.eigh(inertia)
    if float(np.linalg.det(axes)) < 0.0:
        axes[:, 2] = -axes[:, 2]
    return quat_from_matrix(axes), _vector(moments)


# ---------------------------------------------------------------------------- #
# Parser state
# ---------------------------------------------------------------------------- #
@dataclass
class _Body:
    path: str
    prim: Any
    desc: Any
    pose: PoseRecord
    """World pose, Z-up, in meters."""
    scale: Array
    kind: Literal["dynamic", "kinematic", "static"]
    colliders: list[str] = field(default_factory=lambda: list[str]())


@dataclass
class _Joint:
    path: str
    prim: Any
    desc: Any
    kind: Literal["fixed", "revolute", "prismatic", "d6", "spherical", "other"]
    order: int
    body0: str | None
    """Dynamic body at the first end, or None for the world."""
    body1: str | None
    frame0: PoseRecord
    """Joint frame at the first end, in that body's frame or the world's."""
    frame1: PoseRecord


@dataclass
class _JointRef:
    builder: ArticulationBuilder
    name: str
    single_axis: bool
    angular: bool


@dataclass
class _ArticulationInfo:
    builder: ArticulationBuilder
    root_prim: str
    bodies: list[str]
    link_of_body: dict[str, LinkBuilder] = field(
        default_factory=lambda: dict[str, LinkBuilder]()
    )


class _Parser:
    """One parse of a USD stage."""

    def __init__(self, loader: USDLoader, usd_file: str) -> None:
        self.loader = loader
        self.file = usd_file
        self.px = _pxr()
        self.warned: set[str] = set()
        self.stage = self._open()
        px = self.px
        stage = self.stage
        self.root = loader.root_path.rstrip("/") or "/"
        if not stage.GetPrimAtPath(self.root).IsValid():
            raise ValueError(f"{usd_file} has no prim at root_path {self.root!r}")
        if px.UsdGeom.StageHasAuthoredMetersPerUnit(stage):
            self.mpu = float(px.UsdGeom.GetStageMetersPerUnit(stage))
        else:
            self.mpu = 1.0
            self.warn_once(
                "metersPerUnit",
                f"{usd_file} does not set metersPerUnit; its lengths are read as meters "
                "(USD's fallback would be centimeters)",
            )
        self.kpu = float(px.UsdPhysics.GetStageKilogramsPerUnit(stage))
        up = str(px.UsdGeom.GetStageUpAxis(stage))
        self.up = _Y_UP_TO_Z_UP if up == "Y" else np.eye(4)
        self.xforms = px.UsdGeom.XformCache(px.Usd.TimeCode.Default())
        self.order: dict[str, int] = {}
        for index, prim in enumerate(
            px.Usd.PrimRange(
                stage.GetPrimAtPath(self.root), px.Usd.TraverseInstanceProxies()
            )
        ):
            self.order[str(prim.GetPath())] = index
        self.descs = self._descriptors()
        self.bodies: dict[str, _Body] = {}
        self.colliders: dict[str, Any] = {}
        """Collider path to its shape descriptor."""
        self.materials: dict[str, Any] = {
            str(path): desc for path, desc in self.descs.get("RigidBodyMaterial", [])
        }
        self.articulations: list[_ArticulationInfo] = []
        self.dynamic_actors: list[ActorBuilder] = []
        self.static_actors: list[ActorBuilder] = []
        self.kinematic_actors: list[ActorBuilder] = []
        self.entity_of_collider: dict[str, tuple[object, str]] = {}
        """Collider path to its entity (builder) and link name."""
        self.joint_refs: dict[str, _JointRef] = {}
        self.actuators: list[USDActuator] = []
        self.angle_scale = _DEG
        """Radians per unit of ``mjc:`` angles (``mjc:compiler:angle``)."""
        self.actor_names: dict[str, str] = {}
        self.link_names: dict[str, str] = {}
        self.joint_names: dict[str, str] = {}
        """Names of the bodies and joints of the articulation being built."""
        self.placed: set[str] = set()
        """Joints that have become joint records or were reported."""
        self.drives: dict[str, DriveRecord] = {}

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

    @cached_property
    def _newton_version(self) -> str | None:
        try:
            return metadata.version("newton")
        except metadata.PackageNotFoundError:
            return None

    def _warn_physx_limit_response(
        self, joint: _Joint, dof: str, response: JointLimitResponse
    ) -> None:
        if self._newton_version != "1.8.0":
            return
        axis = f"joint {joint.path} ({dof}) in {self.file}"
        if response.stiffness > 0 and response.damping > 0:
            self.warn_once(
                "physx limit response",
                f"Imported PhysX limit stiffness and damping on {axis}. Newton 1.8.0 "
                "converts these gains, but the transient limit response can differ "
                "from the authored gains (Newton issue #5787).",
            )
        elif response.stiffness > 0 or response.damping > 0:
            self.warn_once(
                "physx limit fallback",
                f"Imported a single positive PhysX limit gain on {axis}. Newton 1.8.0 "
                "requires positive stiffness and damping for the conversion and uses "
                "the native MuJoCo limit response for this axis.",
            )

    # ------------------------------------------------------------------------ #
    # Stage
    # ------------------------------------------------------------------------ #
    def _open(self) -> Any:
        px = self.px
        try:
            layer = px.Sdf.Layer.FindOrOpen(self.file)
        except Exception as error:
            raise ValueError(f"OpenUSD cannot read {self.file}: {error}") from error
        if layer is None:
            raise ValueError(f"OpenUSD cannot read {self.file}")
        _, _, unresolved = px.UsdUtils.ComputeAllDependencies(
            px.Sdf.AssetPath(self.file)
        )
        # Layers (sublayers, references, payloads) shape the stage; other assets
        # (textures, MDL shaders found on a renderer's search path) are not read.
        layers = [p for p in unresolved if self._is_layer(p)]
        if len(layers) < len(unresolved):
            logger.info(
                f"{self.file} refers to assets that are not found and not needed: "
                f"{[p for p in unresolved if p not in layers]}"
            )
        # ComputeAllDependencies reports omniverse://host/a.usd as omniverse:/host/a.usd.
        remote = [p for p in layers if _REMOTE.match(p)]
        missing = [p for p in layers if not _REMOTE.match(p)]
        if remote:
            self.structural(
                f"{self.file} refers to remote layers {remote}; only local files are "
                "supported"
            )
        if missing:
            self.structural(f"{self.file} refers to missing layers {missing}")
        stage = px.Usd.Stage.Open(layer, px.Usd.Stage.LoadAll)
        if stage is None:
            raise ValueError(f"OpenUSD cannot open {self.file}")
        return stage

    def _is_layer(self, asset: str) -> bool:
        extension = asset.split("?", 1)[0].rsplit(".", 1)[-1].lower()
        return self.px.Sdf.FileFormat.FindByExtension(extension) is not None

    def _descriptors(self) -> dict[str, list[tuple[str, Any]]]:
        px = self.px
        load = getattr(px.UsdPhysics, "UsdPhysicsLoadStageFromPrimRange", None)
        if load is None:
            load = px.UsdPhysics.LoadUsdPhysicsFromRange
        result = load(self.stage, [self.root], excludePaths=[])
        descs: dict[str, list[tuple[str, Any]]] = {}
        for kind, (paths, values) in result.items():
            name = str(kind).rsplit(".", 1)[-1]
            descs[name] = [(str(path), value) for path, value in zip(paths, values)]
        return descs

    def _world(self, prim: Any) -> Array:
        """World matrix of a prim, Z-up, translation in meters, on column vectors."""
        matrix = np.array(
            self.xforms.GetLocalToWorldTransform(prim), dtype=np.float64
        ).T
        matrix[:3, 3] *= self.mpu
        return self.up @ matrix

    def _attr(self, prim: Any, name: str) -> Any:
        """Read a composed default-time value, excluding implicit Newton settings."""
        attribute = prim.GetAttribute(name)
        if not attribute or not attribute.HasValue():
            return None
        if name.startswith("newton:"):
            # An optional plugin registered before the first stage can add
            # e.g. contactMargin=0. A time sample alone can also make
            # HasAuthoredValue() true while Get() still returns that fallback.
            usd = self.px.Usd
            info = attribute.GetResolveInfo(usd.TimeCode.Default())
            if info.GetSource() == usd.ResolveInfoSourceFallback:
                return None
        return attribute.Get()

    def _mjc(self, prim: Any, name: str) -> Any:
        """An attribute's value, or the MjcPhysics fallback when its API is applied."""
        value = self._attr(prim, name)
        if value is None:
            for api, fallbacks in _MJC_FALLBACKS.items():
                if name in fallbacks and api in self._schemas(prim):
                    return fallbacks[name]
        return value

    def _first(self, prim: Any, names: Sequence[str]) -> tuple[str, Any] | None:
        for name in names:
            value = self._attr(prim, name)
            if value is not None:
                return name, value
        return None

    def _schemas(self, prim: Any) -> list[str]:
        """Applied API schemas, including those usd-core has no definition for (such as
        ``NewtonMimicAPI``), which ``GetAppliedSchemas`` leaves out."""
        names = [str(s) for s in prim.GetAppliedSchemas()]
        listop = prim.GetMetadata("apiSchemas")
        if listop:
            names += [
                str(s) for s in listop.GetAddedOrExplicitItems() if str(s) not in names
            ]
        return names

    def _targets(self, prim: Any, name: str) -> list[str]:
        relationship = prim.GetRelationship(name)
        if not relationship:
            return []
        return [str(path) for path in relationship.GetForwardedTargets()]

    # ------------------------------------------------------------------------ #
    # Whole file
    # ------------------------------------------------------------------------ #
    def run(self) -> ParsedUSDData:
        self._check_elements()
        self._read_scene()
        self._read_bodies()
        joints = self._read_joints()
        drives = self._mjc_actuators()
        in_articulation = self._articulations(joints, drives)
        for path, body in self.bodies.items():
            if path not in in_articulation:
                self._actor(body)
        self._static_actors()
        self._name_articulations()
        self._mimic_joints()
        self._collision_filters()
        for info in self.articulations:
            self._check_consistency(info)
        return ParsedUSDData(
            articulation_builders=[info.builder for info in self.articulations],
            actor_builders=self.dynamic_actors,
            static_actor_builders=self.static_actors,
            kinematic_actor_builders=self.kinematic_actors,
            initial_joint_positions={
                info.builder.name: dict(info.builder.initial_joint_positions)
                for info in self.articulations
            },
            initial_joint_velocities={
                info.builder.name: dict(info.builder.initial_joint_velocities)
                for info in self.articulations
            },
            actuators=self.actuators,
            cameras=[],
        )

    def _prims(self) -> Iterable[Any]:
        px = self.px
        return px.Usd.PrimRange(
            self.stage.GetPrimAtPath(self.root), px.Usd.TraverseInstanceProxies()
        )

    def _check_elements(self) -> None:
        px = self.px
        for prim in self._prims():
            type_name = str(prim.GetTypeName())
            schemas = self._schemas(prim)
            if prim.IsA(px.UsdGeom.Camera):
                self.warn_once("camera", "USD cameras are not imported")
            elif type_name.endswith("Light") or any(
                s.endswith("LightAPI") for s in schemas
            ):
                self.warn_once("light", "USD lights are not imported")
            elif type_name == "MjcKeyframe":
                self.warn_once("keyframe", "MjcKeyframe prims are not imported")
            elif type_name == "MjcTendon":
                self._mjc_tendon(prim)
            for schema in schemas:
                if schema.startswith("PhysxTendon") or "TendonAPI" in schema:
                    self.structural(
                        f"{prim.GetPath()} has the tendon {schema}; tendons are not "
                        "supported"
                    )
                elif schema in ("MjcEqualityConnectAPI", "MjcEqualityWeldAPI"):
                    self.structural(
                        f"{prim.GetPath()} has a {schema[11:-3].lower()} constraint, "
                        "which is not supported"
                    )
                elif (
                    schema.startswith(
                        (
                            "PhysxDeformable",
                            "PhysxParticle",
                            "PhysxPBD",
                            "OmniPhysicsDeformable",
                        )
                    )
                    or "Deformable" in schema
                    or "Particle" in schema
                ):
                    self.warn_once(
                        f"soft {schema}",
                        f"soft bodies and particles ({schema}) are not imported",
                    )
            self._check_attributes(prim)

    def _mjc_tendon(self, prim: Any) -> None:
        limited = self._attr(prim, "mjc:limited")
        passive = str(limited) == "true" or any(
            float(self._attr(prim, name) or 0.0) != 0.0
            for name in ("mjc:stiffness", "mjc:damping", "mjc:frictionloss")
        )
        if passive:
            self.structural(
                f"tendon {prim.GetPath()} has limits or passive forces; tendons are not "
                "supported"
            )
        else:
            self.warn_once(
                f"tendon {prim.GetPath()}",
                f"tendon {prim.GetPath()} is not imported; actuators on it are skipped",
            )

    _IGNORED_ATTRIBUTES = (
        ("physxRigidBody:linearDamping", (), "PhysX rigid body damping values"),
        ("physxRigidBody:angularDamping", (), "PhysX rigid body damping values"),
        ("physxCollision:contactOffset", (), "PhysX contact offsets"),
        ("physxCollision:restOffset", (), "PhysX contact offsets"),
        ("physxJoint:jointFriction", (), "PhysX joint friction coefficients"),
        (
            "newton:contactStiffness",
            (),
            "newton:contactStiffness and contactDamping values",
        ),
        (
            "newton:contactDamping",
            (),
            "newton:contactStiffness and contactDamping values",
        ),
        ("urdf:", (), "urdf: attributes"),
    )

    def _check_attributes(self, prim: Any) -> None:
        for attribute in prim.GetAuthoredAttributes():
            name = str(attribute.GetName())
            for prefix, suffixes, what in self._IGNORED_ATTRIBUTES:
                if name.startswith(prefix) and (
                    not suffixes or name.endswith(suffixes)
                ):
                    self.warn_once(
                        what, f"{what} are not imported (e.g. {prim.GetPath()}.{name})"
                    )

    def _read_scene(self) -> None:
        for path, desc in self.descs.get("Scene", []):
            prim = self.stage.GetPrimAtPath(path)
            angle = self._attr(prim, "mjc:compiler:angle")
            if angle is not None and str(angle) == "radian":
                self.angle_scale = 1.0
            logger.info(
                "USD physics scene %s is not applied (gravity %g along %s); the scene's "
                "simulation settings are used.",
                path,
                float(desc.gravityMagnitude),
                list(desc.gravityDirection),
            )

    # ------------------------------------------------------------------------ #
    # Bodies and shapes
    # ------------------------------------------------------------------------ #
    def _read_bodies(self) -> None:
        stage = self.stage
        for path, desc in self.descs.get("RigidBody", []):
            prim = stage.GetPrimAtPath(path)
            pose, scale, sheared = _split(self._world(prim))
            if sheared:
                self.structural(
                    f"rigid body {path} has a sheared or degenerate transform"
                )
            if not desc.rigidBodyEnabled:
                kind = "static"
            elif desc.kinematicBody:
                kind = "kinematic"
            else:
                kind = "dynamic"
            self.bodies[path] = _Body(path, prim, desc, pose, scale, kind)
        shape_kinds = [k for k in self.descs if k.endswith("Shape")]
        for kind in shape_kinds:
            for path, desc in self.descs[kind]:
                if kind in ("CustomShape", "SpherePointsShape"):
                    self.warn_once(
                        f"shape {kind}",
                        f"{kind} colliders are not imported (e.g. {path})",
                    )
                    continue
                if not desc.collisionEnabled:
                    continue
                self.colliders[path] = desc
                body = str(desc.rigidBody)
                if body in self.bodies:
                    self.bodies[body].colliders.append(path)
        for body in self.bodies.values():
            body.colliders.sort(key=lambda p: self.order.get(p, 0))

    def _shape(self, prim: Any, frame: PoseRecord) -> _Shape | None:
        """The geometry of a gprim in an entity frame."""
        px = self.px
        geom = px.UsdGeom
        relative = np.linalg.inv(_matrix(frame)) @ self._world(prim)
        pose, scale, sheared = _split(relative)
        s = np.abs(scale)
        mpu = self.mpu
        path = str(prim.GetPath())

        def mesh_shape(mesh: MeshData) -> _Shape:
            """A mesh given in the prim's own frame, moved into the entity frame."""
            return _Shape("mesh", PoseRecord(), mesh=_transform_mesh(mesh, relative))

        if prim.IsA(geom.Mesh):
            mesh = geom.Mesh(prim)
            points = mesh.GetPointsAttr().Get()
            counts = mesh.GetFaceVertexCountsAttr().Get()
            indices = mesh.GetFaceVertexIndicesAttr().Get()
            if points is None or counts is None or indices is None or len(points) == 0:
                self.warn_once(f"empty {path}", f"mesh {path} has no points; skipped")
                return None
            if mesh.GetHoleIndicesAttr().Get():
                self.warn_once("holes", f"mesh holes are not supported (e.g. {path})")
            flip = str(mesh.GetOrientationAttr().Get()) == "leftHanded"
            data = _triangle_mesh(
                np.asarray(points, dtype=np.float64) * mpu,
                [int(c) for c in counts],
                [int(i) for i in indices],
                flip,
            )
            return mesh_shape(data)
        if prim.IsA(geom.Cube):
            size = float(geom.Cube(prim).GetSizeAttr().Get()) * mpu
            half = 0.5 * size * s
            if sheared:
                import trimesh

                box = trimesh.creation.box(extents=(size, size, size))  # pyright: ignore[reportUnknownMemberType]
                data = MeshData(
                    vertices=np.asarray(box.vertices, dtype=np.float64),
                    faces=np.asarray(box.faces, dtype=np.int32),
                )
                return self._sheared(path, mesh_shape(data))
            return _Shape("box", pose, size=_vector(half))
        if prim.IsA(geom.Sphere):
            radius = float(geom.Sphere(prim).GetRadiusAttr().Get()) * mpu
            if _uniform(s) and not sheared:
                return _Shape("sphere", pose, size=(radius * float(s[0]),))
            if sheared:
                return self._sheared(path, mesh_shape(_icosphere(radius)))
            return _Shape("ellipsoid", pose, size=_vector(radius * s))
        if prim.IsA(geom.Plane):
            plane = geom.Plane(prim)
            axis = str(plane.GetAxisAttr().Get())
            width = float(plane.GetWidthAttr().Get()) * mpu
            length = float(plane.GetLengthAttr().Get()) * mpu
            # USD's width and length lie along x and y, x and z, or z and y.
            u, v = {"Z": (0, 1), "Y": (0, 2), "X": (2, 1)}[axis]
            return _Shape(
                "plane",
                compose_poses(pose, PoseRecord(orientation=_z_to_axis(axis))),
                size=(width * float(s[u]), length * float(s[v])),
            )
        revolved = self._revolved(prim)
        if revolved is None:
            return None
        axis, radius_bottom, radius_top, half_height, caps = revolved
        a = "XYZ".index(axis)
        radial = [float(s[i]) for i in range(3) if i != a]
        to_axis = quat_x_to_axis(_AXIS_VECTORS[axis])
        round_section = _uniform(radial) and not sheared
        if round_section and radius_bottom == radius_top and (caps or radius_top > 0.0):
            kind: ShapeKind = "capsule" if caps else "cylinder"
            return _Shape(
                kind,
                compose_poses(pose, PoseRecord(orientation=to_axis)),
                size=(radius_bottom * radial[0], half_height * float(s[a])),
            )
        if prim.IsA(geom.Cone):
            self.warn_once("cone", f"cones become convex meshes (e.g. {path})")
        elif not round_section:
            self.warn_once(
                f"elliptic {path}",
                f"{path} is scaled to an elliptic cross-section; it becomes a convex mesh",
            )
        else:
            self.warn_once(
                f"tapered {path}",
                f"{path} has different end radii; it becomes a convex mesh",
            )
        local = _revolved_mesh(radius_bottom, radius_top, half_height, caps)
        rotated = _transform_mesh(local, _matrix(PoseRecord(orientation=to_axis)))
        if sheared:
            return self._sheared(path, mesh_shape(rotated))
        return mesh_shape(rotated)

    def _sheared(self, path: str, shape: _Shape) -> _Shape:
        self.warn_once(
            f"sheared {path}",
            f"{path} has a sheared transform; it becomes a mesh with the shear applied",
        )
        return shape

    def _revolved(self, prim: Any) -> tuple[str, float, float, float, bool] | None:
        """Axis, bottom and top radius, half height and whether the ends are round."""
        geom = self.px.UsdGeom
        mpu = self.mpu
        capsule_1 = getattr(geom, "Capsule_1", None)
        cylinder_1 = getattr(geom, "Cylinder_1", None)
        if capsule_1 is not None and prim.IsA(capsule_1):
            shape = capsule_1(prim)
            bottom = float(shape.GetRadiusBottomAttr().Get())
            top = float(shape.GetRadiusTopAttr().Get())
            caps = True
        elif cylinder_1 is not None and prim.IsA(cylinder_1):
            shape = cylinder_1(prim)
            bottom = float(shape.GetRadiusBottomAttr().Get())
            top = float(shape.GetRadiusTopAttr().Get())
            caps = False
        elif prim.IsA(geom.Capsule):
            shape = geom.Capsule(prim)
            bottom = top = float(shape.GetRadiusAttr().Get())
            caps = True
        elif prim.IsA(geom.Cylinder):
            shape = geom.Cylinder(prim)
            bottom = top = float(shape.GetRadiusAttr().Get())
            caps = False
        elif prim.IsA(geom.Cone):
            shape = geom.Cone(prim)
            bottom = float(shape.GetRadiusAttr().Get())
            top = 0.0
            caps = False
        else:
            return None
        axis = str(shape.GetAxisAttr().Get())
        half_height = 0.5 * float(shape.GetHeightAttr().Get())
        return axis, bottom * mpu, top * mpu, half_height * mpu, caps

    def _collision_shape(
        self, path: str, frame: PoseRecord
    ) -> tuple[_Shape, Literal["convex", "nonconvex", "primitive"]] | None:
        """A collider's geometry after its mesh approximation."""
        prim = self.stage.GetPrimAtPath(path)
        shape = self._shape(prim, frame)
        if shape is None:
            return None
        if not prim.IsA(self.px.UsdGeom.Mesh):
            return shape, "convex" if shape.kind == "mesh" else "primitive"
        approximation = "none"
        if prim.HasAPI(self.px.UsdPhysics.MeshCollisionAPI):
            value = (
                self.px.UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get()
            )
            approximation = str(value) if value else "none"
        assert shape.mesh is not None
        if approximation == "none":
            return shape, "nonconvex"
        if approximation == "meshSimplification":
            # The specification asks for a simplified triangle mesh; MS4 does not
            # simplify, as Newton's add_usd does not without fast_simplification.
            self.warn_once(
                "meshSimplification",
                "meshSimplification colliders keep their full triangle mesh (e.g. "
                f"{path}); MS4 does not simplify meshes",
            )
            return shape, "nonconvex"
        if approximation in ("boundingCube", "boundingSphere"):
            # The mesh was baked into the entity frame; bound it in the prim's frame.
            relative = np.linalg.inv(_matrix(frame)) @ self._world(prim)
            pose, _, _ = _split(relative)
            local = _transform_mesh(shape.mesh, np.linalg.inv(_matrix(pose)))
            low = local.vertices.min(axis=0)
            high = local.vertices.max(axis=0)
            center = 0.5 * (low + high)
            centered = compose_poses(pose, PoseRecord(position=_vector(center)))
            if approximation == "boundingCube":
                return _Shape(
                    "box", centered, size=_vector(0.5 * (high - low))
                ), "primitive"
            radius = float(np.linalg.norm(local.vertices - center, axis=1).max())
            return _Shape("sphere", centered, size=(radius,)), "primitive"
        if approximation == "convexDecomposition":
            self.warn_once(
                "convexDecomposition",
                "convexDecomposition colliders become one convex hull (e.g. "
                f"{path}); MS4 has no convex decomposition",
            )
        elif approximation != "convexHull":
            self.warn_once(
                f"approximation {approximation}",
                f"{approximation} colliders become convex hulls (e.g. {path})",
            )
        return shape, "convex"

    def _material(
        self, path: str, desc: Any
    ) -> tuple[PhysicalMaterialRecord | None, Any]:
        """The physics material of a collider. UsdPhysics only reports a binding on the
        collider itself; a binding on an ancestor (such as the rigid body) is inherited,
        as UsdShade resolves it and as Newton reads it."""
        paths = [str(p) for p in desc.materials]
        if not paths:
            prim = self.stage.GetPrimAtPath(path)
            bound, _ = self.px.UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial(
                "physics"
            )
            if bound:
                paths = [str(bound.GetPrim().GetPath())]
        for material_path in paths:
            material = self.materials.get(material_path)
            if material is not None:
                api = self.px.UsdPhysics.MaterialAPI(
                    self.stage.GetPrimAtPath(material_path)
                )
                static = float(material.staticFriction)
                if (
                    not api.GetStaticFrictionAttr().HasAuthoredValue()
                    and api.GetDynamicFrictionAttr().HasAuthoredValue()
                ):
                    # MS4's single friction coefficient is the static one; a material
                    # that only sets dynamic friction (as MuJoCo's converter writes)
                    # means that one, not UsdPhysics' default static friction of 0.
                    static = float(material.dynamicFriction)
                return (
                    PhysicalMaterialRecord(
                        static_friction=static,
                        dynamic_friction=float(material.dynamicFriction),
                        restitution=float(material.restitution),
                    ),
                    material,
                )
        return None, None

    def _engine_params(self, prim: Any, material: Any) -> dict[str, object]:
        params: dict[str, object] = {}
        condim = self._mjc(prim, "mjc:condim")
        if condim is not None:
            params["mujoco:condim"] = int(condim)
        for key, name, length in (
            ("mujoco:solref", "mjc:solref", 2),
            ("mujoco:solimp", "mjc:solimp", 5),
        ):
            value = self._mjc(prim, name)
            if value is not None:
                params[key] = tuple(float(x) for x in list(value)[:length])
        for key, names in (
            ("mujoco:margin", ("newton:contactMargin", "mjc:margin")),
            ("mujoco:gap", ("newton:contactGap", "mjc:gap")),
        ):
            for name in names:
                value = self._mjc(prim, name)
                if value is None:
                    continue
                # Newton uses -inf as the explicit "engine default" sentinel.
                distance = float(value)
                if name.startswith("newton:") and distance == -math.inf:
                    continue
                if not math.isfinite(distance):
                    raise ValueError(f"{prim.GetPath()} has non-finite {name}")
                params[key] = distance * self.mpu
                break
        if material is not None:
            material_prim = self.stage.GetPrimAtPath(material.primPath)
            for key, frictions in (
                (
                    "mujoco:friction_torsional",
                    ("newton:torsionalFriction", "mjc:torsionalfriction"),
                ),
                (
                    "mujoco:friction_rolling",
                    ("newton:rollingFriction", "mjc:rollingfriction"),
                ),
            ):
                found = self._first(material_prim, frictions)
                if found is not None:
                    params[key] = float(found[1]) * self.mpu
        return params

    def _collision_record(
        self, path: str, shape: _Shape, mode: str, density: float
    ) -> CollisionRecord:
        prim = self.stage.GetPrimAtPath(path)
        desc = self.colliders[path]
        material, material_desc = self._material(path, desc)
        shared: dict[str, Any] = {
            "name": str(prim.GetName()),
            "pose": shape.pose,
            "material": material,
            "engine_params": self._engine_params(prim, material_desc),
        }
        size = shape.size
        if shape.kind == "plane":
            return PlaneCollisionRecord(**shared)
        shared["density"] = density
        if shape.kind == "box":
            return BoxCollisionRecord(half_size=_vector(size), **shared)
        if shape.kind == "sphere":
            return SphereCollisionRecord(radius=size[0], **shared)
        if shape.kind == "ellipsoid":
            return EllipsoidCollisionRecord(radii=_vector(size), **shared)
        if shape.kind == "capsule":
            return CapsuleCollisionRecord(radius=size[0], half_length=size[1], **shared)
        if shape.kind == "cylinder":
            return CylinderCollisionRecord(
                radius=size[0], half_length=size[1], **shared
            )
        if mode == "nonconvex":
            return NonconvexMeshCollisionRecord(mesh=shape.mesh, **shared)
        return ConvexMeshCollisionRecord(mesh=shape.mesh, **shared)

    def _fill_entity(
        self,
        builder: ActorBuilder,
        frame: PoseRecord,
        colliders: list[str],
        visual_roots: list[Any],
        body: _Body | None,
        *,
        is_link: bool,
    ) -> None:
        """Add the collisions, mass and visuals of one entity in ``frame``."""
        shapes: list[tuple[str, _Shape, str]] = []
        for path in colliders:
            result = self._collision_shape(path, frame)
            if result is None:
                continue
            shape, mode = result
            if shape.kind == "plane" and body is not None and body.kind == "dynamic":
                self.structural(f"plane collider {path} belongs to a moving body")
                continue
            shapes.append((path, shape, mode))
        densities: dict[str, float] = {}
        if body is not None and body.kind == "dynamic":
            densities = self._mass(builder, body, shapes, is_link=is_link)
        for path, shape, mode in shapes:
            record = self._collision_record(
                path, shape, mode, densities.get(path, DEFAULT_DENSITY)
            )
            builder.collision_records.append(record)
            self.entity_of_collider[path] = (builder, builder.name)
        for root in visual_roots:
            self._add_visuals(builder, frame, root)

    # ------------------------------------------------------------------------ #
    # Mass
    # ------------------------------------------------------------------------ #
    def _mass_api(self, prim: Any) -> dict[str, Any]:
        """The effective MassAPI values of a prim: zero and non-finite values mean
        unset, as in UsdPhysics."""
        px = self.px
        if not prim.HasAPI(px.UsdPhysics.MassAPI):
            return {}
        api = px.UsdPhysics.MassAPI(prim)
        values: dict[str, Any] = {}
        mass = api.GetMassAttr().Get()
        if mass is not None and math.isfinite(mass) and mass > 0.0:
            values["mass"] = float(mass)
        density = api.GetDensityAttr().Get()
        if density is not None and math.isfinite(density) and density > 0.0:
            values["density"] = float(density)
        inertia = api.GetDiagonalInertiaAttr().Get()
        if inertia is not None and any(v != 0.0 for v in inertia):
            if all(math.isfinite(v) and v >= 0.0 for v in inertia):
                values["inertia"] = _vector(inertia)
        axes = api.GetPrincipalAxesAttr().Get()
        if axes is not None and (axes.GetReal() != 0.0 or any(axes.GetImaginary())):
            values["axes"] = quat_normalize(_xyzw(axes))
        com = api.GetCenterOfMassAttr().Get()
        if com is not None and all(math.isfinite(v) for v in com):
            values["com"] = _vector(com)
        return values

    def _mass(
        self,
        builder: ActorBuilder,
        body: _Body,
        shapes: list[tuple[str, _Shape, str]],
        *,
        is_link: bool,
    ) -> dict[str, float]:
        """Set the mass properties of a body by UsdPhysics' rules and return the
        density, in kg/m³, that gives each collider its mass."""
        stage_density = self.kpu / self.mpu**3
        own = self._mass_api(body.prim)
        items: list[tuple[str, float, float, Array, Array]] = []
        for path, shape, mode in shapes:
            unit = _unit_mass(shape, mode == "convex")
            if unit is None:
                if shape.kind == "mesh":
                    self.warn_once(
                        f"volume {path}",
                        f"collider {path} has no volume; it adds no mass",
                    )
                continue
            volume, com, inertia = unit
            if mode == "nonconvex" and not _watertight(shape):
                self.warn_once(
                    f"watertight {path}",
                    f"mesh collider {path} is not closed; its mass is approximate",
                )
            collider = self._mass_api(self.stage.GetPrimAtPath(path))
            if "inertia" in collider or "com" in collider:
                self.warn_once(
                    f"collider inertia {path}",
                    f"collider {path} sets its own inertia or center of mass; MS4 uses "
                    "its geometry's",
                )
            if "mass" in collider:
                density = collider["mass"] * self.kpu / volume
            else:
                _, material = self._material(path, self.colliders[path])
                authored = (
                    collider.get("density")
                    or own.get("density")
                    or (
                        float(material.density)
                        if material is not None and material.density > 0.0
                        else None
                    )
                )
                density = authored * stage_density if authored else DEFAULT_DENSITY
            items.append((path, density, volume, com, inertia))
        total = sum(density * volume for _, density, volume, _, _ in items)
        scale_mass = 1.0
        if not items and "mass" not in own:
            if not is_link:
                self.structural(
                    f"rigid body {body.path} has neither colliders nor a mass"
                )
            return {}
        if "com" in own:
            com = np.asarray(own["com"]) * body.scale * self.mpu
        elif total > 0.0:
            com = sum(d * v * c for _, d, v, c, _ in items) / total
        else:
            com = np.zeros(3)
        inertia = np.zeros((3, 3))
        for _, density, volume, center, unit_inertia in items:
            mass = density * volume
            offset = center - com
            inertia += density * unit_inertia + mass * (
                float(offset @ offset) * np.eye(3) - np.outer(offset, offset)
            )
        mass = total
        if "mass" in own:
            mass = own["mass"] * self.kpu
            if total > 0.0:
                scale_mass = mass / total
                inertia *= scale_mass
        # An authored inertia is used as written, also on a scaled body, as
        # UsdPhysics' ComputeMassProperties does.
        if "inertia" in own:
            moments = _vector(np.asarray(own["inertia"]) * self.kpu * self.mpu**2)
            axes = own.get("axes", (0.0, 0.0, 0.0, 1.0))
        else:
            axes, moments = _principal(inertia)
        if not items and "inertia" not in own:
            self.warn_once(
                f"no inertia {body.path}",
                f"rigid body {body.path} has a mass but neither colliders nor an "
                "inertia; its inertia is zero",
            )
        builder.mass_properties = MassPropertiesRecord(
            mass=mass,
            cmass_local_pose=PoseRecord(position=_vector(com), orientation=axes),
            inertia=moments,
        )
        return {path: density * scale_mass for path, density, _, _, _ in items}

    # ------------------------------------------------------------------------ #
    # Visuals
    # ------------------------------------------------------------------------ #
    def _add_visuals(self, builder: ActorBuilder, frame: PoseRecord, root: Any) -> None:
        px = self.px
        purposes = self.loader.visual_purposes
        prims = iter(px.Usd.PrimRange(root, px.Usd.TraverseInstanceProxies()))
        for prim in prims:
            if prim != root and prim.HasAPI(px.UsdPhysics.RigidBodyAPI):
                prims.PruneChildren()
                continue
            if not prim.IsA(px.UsdGeom.Gprim):
                continue
            imageable = px.UsdGeom.Imageable(prim)
            if str(imageable.ComputeVisibility()) == "invisible":
                continue
            if str(imageable.ComputePurpose()) not in purposes:
                continue
            shape = self._shape(prim, frame)
            if shape is None:
                continue
            record = self._visual_record(prim, shape)
            if record is not None:
                builder.visual_records.append(record)

    def _visual_record(self, prim: Any, shape: _Shape) -> VisualRecord | None:
        name = str(prim.GetName())
        size = shape.size
        record: VisualRecord
        if shape.kind == "box":
            record = BoxVisualRecord(
                name=name, pose=shape.pose, half_size=_vector(size)
            )
        elif shape.kind == "sphere":
            record = SphereVisualRecord(name=name, pose=shape.pose, radius=size[0])
        elif shape.kind == "capsule":
            record = CapsuleVisualRecord(
                name=name, pose=shape.pose, radius=size[0], half_length=size[1]
            )
        elif shape.kind == "cylinder":
            record = CylinderVisualRecord(
                name=name, pose=shape.pose, radius=size[0], half_length=size[1]
            )
        elif shape.kind == "plane":
            record = PlaneVisualRecord(
                name=name, pose=shape.pose, width=size[0], length=size[1]
            )
        elif shape.kind == "ellipsoid":
            ellipsoid = _icosphere(1.0)
            vertices = ellipsoid.vertices * np.asarray(size)
            record = MeshVisualRecord(
                name=name,
                pose=shape.pose,
                mesh=MeshData(vertices=vertices, faces=ellipsoid.faces),
            )
        else:
            record = MeshVisualRecord(name=name, pose=shape.pose, mesh=shape.mesh)
        color = self._color(prim)
        if color is not None:
            record = replace(record, material=VisualMaterialRecord(base_color=color))
        return record

    def _color(self, prim: Any) -> tuple[float, float, float, float] | None:
        """The diffuse colour of a gprim's bound preview material, else its display
        colour."""
        px = self.px
        material, _ = px.UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        if material:
            shader = material.ComputeSurfaceSource()[0]
            if shader and str(shader.GetIdAttr().Get() or "") == "UsdPreviewSurface":
                diffuse = shader.GetInput("diffuseColor")
                if diffuse and diffuse.HasConnectedSource():
                    self.warn_once("texture", "USD textures are not imported")
                elif diffuse and diffuse.Get() is not None:
                    color = diffuse.Get()
                    opacity = shader.GetInput("opacity")
                    alpha = (
                        float(opacity.Get())
                        if opacity and opacity.Get() is not None
                        else 1.0
                    )
                    return (float(color[0]), float(color[1]), float(color[2]), alpha)
            elif shader or any(
                o.HasConnectedSource() for o in material.GetSurfaceOutputs()
            ):
                self.warn_once(
                    "shader",
                    "USD materials other than UsdPreviewSurface (MDL, OpenPBR) are not "
                    "imported; the display colour is used",
                )
        gprim = px.UsdGeom.Gprim(prim)
        colors = gprim.GetDisplayColorAttr().Get()
        if colors:
            opacities = gprim.GetDisplayOpacityAttr().Get()
            alpha = float(opacities[0]) if opacities else 1.0
            return (
                float(colors[0][0]),
                float(colors[0][1]),
                float(colors[0][2]),
                alpha,
            )
        return None

    # ------------------------------------------------------------------------ #
    # Actors
    # ------------------------------------------------------------------------ #
    def _actor(self, body: _Body) -> None:
        builder = ActorBuilder(scene=self.loader.scene)
        builder.set_name(self._actor_name(body.path))
        builder.initial_pose = body.pose
        self._fill_entity(
            builder, body.pose, body.colliders, [body.prim], body, is_link=False
        )
        gravity = self._gravity_disabled(body.prim)
        if gravity and body.kind == "dynamic":
            self.warn_once(
                f"actor gravity {body.path}",
                f"rigid body {body.path} turns gravity off; actors always feel gravity",
            )
        if body.kind == "static":
            self.static_actors.append(builder)
        elif body.kind == "kinematic":
            self.kinematic_actors.append(builder)
        else:
            self.dynamic_actors.append(builder)

    def _actor_name(self, path: str) -> str:
        if not self.actor_names:
            paths = sorted(self.bodies, key=lambda p: self.order.get(p, 0))
            self.actor_names = _unique_names(paths)
        return self.actor_names[path]

    def _gravity_disabled(self, prim: Any) -> bool:
        enabled = self._attr(prim, "newton:gravityEnabled")
        if enabled is not None:
            return not bool(enabled)
        return bool(self._attr(prim, "physxRigidBody:disableGravity") or False)

    def _scene_root(self) -> Any:
        stage = self.stage
        if self.root == "/" and stage.HasDefaultPrim():
            return stage.GetDefaultPrim()
        return stage.GetPrimAtPath(self.root)

    def _static_actors(self) -> None:
        """Group the colliders and visuals outside rigid bodies by the first-level prim
        of the scene root."""
        px = self.px
        scene_root = self._scene_root()
        root_path = str(scene_root.GetPath())
        groups: dict[str, list[str]] = defaultdict(list)
        visual_groups: dict[str, list[Any]] = defaultdict(list)
        for path, desc in self.colliders.items():
            if str(desc.rigidBody) in self.bodies:
                continue
            groups[self._group(path, root_path)].append(path)
        prims = iter(px.Usd.PrimRange(scene_root, px.Usd.TraverseInstanceProxies()))
        for prim in prims:
            if prim.HasAPI(px.UsdPhysics.RigidBodyAPI):
                prims.PruneChildren()
                continue
            if prim.IsA(px.UsdGeom.Gprim):
                visual_groups[self._group(str(prim.GetPath()), root_path)].append(prim)
        names = sorted(
            set(groups) | set(visual_groups), key=lambda p: self.order.get(p, 0)
        )
        for group in names:
            prim = self.stage.GetPrimAtPath(group)
            frame, _, _ = _split(self._world(prim))
            builder = ActorBuilder(scene=self.loader.scene)
            builder.set_name(group.rsplit("/", 1)[-1])
            builder.initial_pose = frame
            colliders = sorted(
                groups.get(group, []), key=lambda p: self.order.get(p, 0)
            )
            self._fill_entity(builder, frame, colliders, [], None, is_link=False)
            for visual in visual_groups.get(group, []):
                self._add_visual_prim(builder, frame, visual)
            if builder.collision_records or builder.visual_records:
                self.static_actors.append(builder)

    def _add_visual_prim(
        self, builder: ActorBuilder, frame: PoseRecord, prim: Any
    ) -> None:
        px = self.px
        imageable = px.UsdGeom.Imageable(prim)
        if str(imageable.ComputeVisibility()) == "invisible":
            return
        if str(imageable.ComputePurpose()) not in self.loader.visual_purposes:
            return
        shape = self._shape(prim, frame)
        if shape is not None:
            record = self._visual_record(prim, shape)
            if record is not None:
                builder.visual_records.append(record)

    def _group(self, path: str, root_path: str) -> str:
        if path == root_path:
            return path
        prefix = root_path.rstrip("/") + "/"
        if not path.startswith(prefix):
            return path
        first = path[len(prefix) :].split("/", 1)[0]
        return prefix + first

    # ------------------------------------------------------------------------ #
    # Joints
    # ------------------------------------------------------------------------ #
    def _read_joints(self) -> list[_Joint]:
        kinds: dict[
            str, Literal["fixed", "revolute", "prismatic", "d6", "spherical", "other"]
        ] = {
            "FixedJoint": "fixed",
            "RevoluteJoint": "revolute",
            "PrismaticJoint": "prismatic",
            "D6Joint": "d6",
            "SphericalJoint": "spherical",
            "DistanceJoint": "other",
            "CustomJoint": "other",
        }
        joints: list[_Joint] = []
        for descriptor, kind in kinds.items():
            for path, desc in self.descs.get(descriptor, []):
                prim = self.stage.GetPrimAtPath(path)
                if not desc.jointEnabled:
                    logger.info("Joint %s is disabled; not imported.", path)
                    continue
                if kind == "other":
                    self.structural(
                        f"joint {path} is a {descriptor[:-5].lower()} joint, which is not "
                        "supported"
                    )
                    continue
                if desc.excludeFromArticulation:
                    self.structural(
                        f"joint {path} is excluded from articulations; maximal-coordinate "
                        "joints are not supported"
                    )
                    continue
                if desc.collisionEnabled:
                    self.warn_once(
                        "joint collision",
                        f"joint {path} lets its bodies collide; MS4 never collides a "
                        "parent and child link",
                    )
                ends: list[tuple[str | None, PoseRecord]] = []
                skip = False
                for body, position, orientation in (
                    (desc.body0, desc.localPose0Position, desc.localPose0Orientation),
                    (desc.body1, desc.localPose1Position, desc.localPose1Orientation),
                ):
                    local = PoseRecord(
                        position=_vector(np.asarray(position) * self.mpu),
                        orientation=_xyzw(orientation),
                    )
                    end = self._end(str(body), local)
                    if end is None:
                        skip = True
                        break
                    ends.append(end)
                if skip:
                    continue
                (body0, frame0), (body1, frame1) = ends
                if body0 is None and body1 is None:
                    self.structural(f"joint {path} connects no moving body")
                    continue
                if body0 == body1:
                    self.structural(f"joint {path} connects a body to itself")
                    continue
                joints.append(
                    _Joint(
                        path=path,
                        prim=prim,
                        desc=desc,
                        kind=kind,
                        order=self.order.get(path, 0),
                        body0=body0,
                        body1=body1,
                        frame0=frame0,
                        frame1=frame1,
                    )
                )
        joints.sort(key=lambda j: j.order)
        return joints

    def _end(
        self, path: str, local: PoseRecord
    ) -> tuple[str | None, PoseRecord] | None:
        """The moving (dynamic or kinematic) body at one end of a joint and the joint
        frame in its frame; the world's frame for anything else."""
        body = self.bodies.get(path)
        if body is not None and body.kind != "static":
            return path, local
        prim = self.stage.GetPrimAtPath(path) if path else None
        if prim is not None and prim.IsValid() and prim.IsA(self.px.UsdGeom.Xformable):
            frame, _, _ = _split(self._world(prim))
        else:
            frame, _, _ = _split(self.up)
        return None, compose_poses(frame, local)

    def _mjc_actuators(self) -> dict[str, DriveRecord]:
        """Drives from ``MjcActuator`` prims, by joint path, with MJCF's rules."""
        drives: dict[str, DriveRecord] = {}
        for prim in self._prims():
            if str(prim.GetTypeName()) != "MjcActuator":
                continue
            name = str(prim.GetName())
            targets = self._targets(prim, "mjc:target")
            joint = self.stage.GetPrimAtPath(targets[0]) if targets else None
            px = self.px
            if joint is None or not (
                joint.IsA(px.UsdPhysics.RevoluteJoint)
                or joint.IsA(px.UsdPhysics.PrismaticJoint)
            ):
                self.warn_once(
                    f"actuator {name}",
                    f"actuator {name!r} does not drive one revolute or prismatic joint; "
                    "skipped",
                )
                continue
            gear = self._floats(prim, "mjc:gear", [1.0])[0]
            gain = self._floats(prim, "mjc:gainPrm", [1.0])[0]
            bias = (self._floats(prim, "mjc:biasPrm", []) + [0.0] * 3)[:3]
            biastype = str(self._attr(prim, "mjc:biasType") or "none")
            dyntype = str(self._attr(prim, "mjc:dynType") or "none")
            gaintype = str(self._attr(prim, "mjc:gainType") or "fixed")
            if dyntype != "none" or gaintype != "fixed":
                self.warn_once(
                    f"actuator {name}",
                    f"actuator {name!r} has activation dynamics or a non-fixed gain; "
                    "skipped",
                )
                continue
            kind: Literal["position", "velocity", "effort"]
            if biastype == "none":
                kind, stiffness, damping = "effort", 0.0, 0.0
            elif biastype == "affine" and bias[0] == 0.0 and bias[1] == -gain:
                kind, stiffness, damping = (
                    "position",
                    gear * gear * gain,
                    -gear * gear * bias[2],
                )
            elif (
                biastype == "affine"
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
            force = self._limited(prim, "mjc:forceLimited", "mjc:forceRange")
            ctrl = self._limited(prim, "mjc:ctrlLimited", "mjc:ctrlRange")
            joint_force = self._limited(
                joint, "mjc:actuatorfrclimited", "mjc:actuatorfrcrange"
            )
            limits: list[float] = []
            if force is not None:
                if -force[0] != force[1]:
                    self.warn_once(
                        f"asymmetric {name}",
                        f"actuator {name!r} has an asymmetric force range; the larger "
                        "magnitude is used",
                    )
                limits.append(abs(gear) * max(abs(force[0]), abs(force[1])))
            elif kind == "effort" and ctrl is not None:
                limits.append(abs(gear * gain) * max(abs(ctrl[0]), abs(ctrl[1])))
            if joint_force is not None:
                limits.append(max(abs(joint_force[0]), abs(joint_force[1])))
            joint_path = str(joint.GetPath())
            self.actuators.append(
                USDActuator(
                    name=name,
                    joint=joint_path,
                    kind=kind,
                    gear=gear,
                    ctrl_range=ctrl,
                )
            )
            if joint_path in drives:
                self.warn_once(
                    f"actuators of {joint_path}",
                    f"joint {joint_path} has several actuators; the first one gives its "
                    "drive",
                )
                continue
            drives[joint_path] = DriveRecord(
                mode=kind,
                stiffness=stiffness,
                damping=damping,
                force_limit=min(limits) if limits else float("inf"),
            )
        return drives

    def _floats(self, prim: Any, name: str, default: Sequence[float]) -> list[float]:
        value = self._attr(prim, name)
        return [float(x) for x in value] if value is not None else list(default)

    def _limited(self, prim: Any, flag: str, prefix: str) -> tuple[float, float] | None:
        """A MuJoCo range that is in force: ``true``, or ``auto`` with a nonempty range."""
        low = self._attr(prim, f"{prefix}:min")
        high = self._attr(prim, f"{prefix}:max")
        if low is None or high is None:
            return None
        token = str(self._attr(prim, flag) or "auto")
        if token == "true" or (token == "auto" and float(low) < float(high)):
            return (float(low), float(high))
        return None

    # ------------------------------------------------------------------------ #
    # Articulations
    # ------------------------------------------------------------------------ #
    def _articulations(
        self, joints: list[_Joint], drives: dict[str, DriveRecord]
    ) -> set[str]:
        """Build one articulation per group of jointed bodies; return their bodies."""
        self.drives = drives
        neighbours: dict[str, set[str]] = defaultdict(set)
        jointed: set[str] = set()
        for joint in joints:
            for body in (joint.body0, joint.body1):
                if body is not None:
                    jointed.add(body)
            if joint.body0 is not None and joint.body1 is not None:
                neighbours[joint.body0].add(joint.body1)
                neighbours[joint.body1].add(joint.body0)
        api_of_body: dict[str, str] = {}
        for path, desc in self.descs.get("Articulation", []):
            for body in [*desc.rootPrims, *desc.articulatedBodies]:
                api_of_body.setdefault(str(body), path)
        seen: set[str] = set()
        for start in sorted(jointed, key=self._rank):
            if start in seen:
                continue
            component: list[str] = []
            stack = [start]
            seen.add(start)
            while stack:
                body = stack.pop()
                component.append(body)
                for other in neighbours[body]:
                    if other not in seen:
                        seen.add(other)
                        stack.append(other)
            component.sort(key=self._rank)
            members = set(component)
            own = [j for j in joints if j.body0 in members or j.body1 in members]
            apis = sorted(
                {api_of_body[b] for b in component if b in api_of_body}, key=self._rank
            )
            if not apis:
                self.warn_once(
                    "no articulation root",
                    f"bodies connected by joints have no ArticulationRootAPI (e.g. "
                    f"{component[0]}); they are loaded as an articulation",
                )
            self._articulation(component, own, apis[0] if apis else component[0])
        return seen

    def _rank(self, path: str | None) -> int:
        return self.order.get(path or "", 0)

    def _articulation(self, bodies: list[str], joints: list[_Joint], api: str) -> None:
        builder = ArticulationBuilder(scene=self.loader.scene)
        self_collisions = self._first(
            self.stage.GetPrimAtPath(api),
            ("newton:selfCollisionEnabled", "physxArticulation:enabledSelfCollisions"),
        )
        if self_collisions is not None and not bool(self_collisions[1]):
            builder.disable_self_collisions = True
        info = _ArticulationInfo(builder=builder, root_prim=api, bodies=bodies)
        self.articulations.append(info)
        self.link_names = _unique_names(bodies)
        self.joint_names = _unique_names([j.path for j in joints])

        world_joints = [j for j in joints if j.body0 is None or j.body1 is None]
        kinematic = [b for b in bodies if self.bodies[b].kind == "kinematic"]
        if kinematic:
            # A kinematic root holds the articulation in place, like a fixed root.
            for joint in world_joints:
                self.placed.add(joint.path)
                self.structural(
                    f"joint {joint.path} attaches an articulation with the kinematic "
                    f"body {kinematic[0]} to the world, which closes a loop"
                )
            world_joints = []
            for extra in kinematic[1:]:
                self.structural(
                    f"kinematic body {extra} is jointed to the articulation of kinematic "
                    f"body {kinematic[0]}; only the root of an articulation can be "
                    "kinematic"
                )
            self.warn_once(
                f"kinematic root {kinematic[0]}",
                f"kinematic body {kinematic[0]} is the root of an articulation; the root "
                "is fixed in place",
            )
        anchored = sorted({j.body0 or j.body1 for j in world_joints}, key=self._rank)
        for extra in anchored[1:]:
            for joint in world_joints:
                if extra in (joint.body0, joint.body1):
                    self.placed.add(joint.path)
                    self.structural(
                        f"joint {joint.path} attaches {extra} to the world although "
                        f"{anchored[0]} of the same articulation is attached already; "
                        "this closes a loop"
                    )
        if kinematic:
            root = kinematic[0]
        elif anchored:
            root = anchored[0]
            assert root is not None
            world_joints = [j for j in world_joints if root in (j.body0, j.body1)]
        elif api in self.bodies:
            root = api
        else:
            inside = [b for b in bodies if b.startswith(api.rstrip("/") + "/")]
            root = min(inside or bodies, key=lambda p: (p.count("/"), self._rank(p)))
        root_body = self.bodies[root]

        if world_joints and not (
            len(world_joints) == 1 and world_joints[0].kind == "fixed"
        ):
            world = builder.create_link_builder()
            world.set_name("world")
            world.set_joint_properties(FixedJointRecord(name="world_root"))
            self._jointed(info, world, None, root, world_joints)
        else:
            link = builder.create_link_builder()
            if world_joints:
                joint = world_joints[0]
                world_frame, body_frame, _ = self._orient(joint, None)
                link.set_joint_properties(
                    FixedJointRecord(name=self.joint_names[joint.path])
                )
                builder.initial_pose = compose_poses(
                    world_frame, invert_pose(body_frame)
                )
                self._register(info, joint, None)
            elif kinematic:
                link.set_joint_properties(
                    FixedJointRecord(name=f"{self.link_names[root]}_root")
                )
                builder.initial_pose = root_body.pose
            else:
                link.set_joint_properties(
                    UndefinedJointRecord(name=f"{self.link_names[root]}_root")
                )
                builder.initial_pose = root_body.pose
            self._fill_link(info, link, root_body)

        def children(parent: str) -> Iterator[tuple[str, list[_Joint]]]:
            pairs: dict[str, list[_Joint]] = defaultdict(list)
            for joint in joints:
                if (
                    joint.body0 is None
                    or joint.body1 is None
                    or joint.path in self.placed
                ):
                    continue
                if parent == joint.body0:
                    pairs[joint.body1].append(joint)
                elif parent == joint.body1:
                    pairs[joint.body0].append(joint)
            for child in sorted(pairs, key=lambda p: pairs[p][0].order):
                yield child, pairs[child]

        # Depth first, siblings in the file's order, as the URDF and MJCF loaders
        # order links: Newton's MuJoCo solver expects joints in depth-first order.
        visited = {root}
        stack = [(root, children(root))]
        while stack:
            parent, pending = stack[-1]
            for child, pair in pending:
                if child in visited:
                    continue
                visited.add(child)
                self._jointed(info, info.link_of_body[parent], parent, child, pair)
                stack.append((child, children(child)))
                break
            else:
                stack.pop()
        for joint in joints:
            if joint.path not in self.placed:
                self.placed.add(joint.path)
                self.structural(
                    f"joint {joint.path} closes a kinematic loop, which is not supported"
                )

    def _fill_link(
        self, info: _ArticulationInfo, link: LinkBuilder, body: _Body
    ) -> None:
        link.set_name(self.link_names[body.path])
        info.link_of_body[body.path] = link
        self._fill_entity(
            link, body.pose, body.colliders, [body.prim], body, is_link=True
        )
        if self._gravity_disabled(body.prim):
            link.set_disable_gravity(True)

    def _orient(
        self, joint: _Joint, parent: str | None
    ) -> tuple[PoseRecord, PoseRecord, bool]:
        """The joint frames on the parent and child side, and whether the joint's
        ``body0`` is the child."""
        if joint.body0 == parent:
            return joint.frame0, joint.frame1, False
        return joint.frame1, joint.frame0, True

    def _register(
        self, info: _ArticulationInfo, joint: _Joint, axis_name: str | None
    ) -> None:
        self.placed.add(joint.path)
        self.joint_refs[joint.path] = _JointRef(
            builder=info.builder,
            name=axis_name or self.joint_names[joint.path],
            single_axis=axis_name is None,
            angular=joint.kind == "revolute",
        )

    def _jointed(
        self,
        info: _ArticulationInfo,
        parent_link: LinkBuilder,
        parent: str | None,
        child: str,
        group: list[_Joint],
    ) -> LinkBuilder:
        """Add ``child`` below ``parent_link`` through the joints between them."""
        builder = info.builder
        body = self.bodies[child]
        if len(group) > 1:
            movable = [j for j in group if j.kind in ("revolute", "prismatic")]
            oriented = [self._orient(j, parent)[2] for j in movable]
            if len(movable) != len(group) or any(oriented):
                rest_ = [j for j in group if j is not group[0]]
                for joint in rest_:
                    self.placed.add(joint.path)
                self.structural(
                    f"joints {[j.path for j in rest_]} join the same bodies as "
                    f"{group[0].path}; only revolute and prismatic joints that all have "
                    f"{child} as body1 combine"
                )
                group = group[:1]
        if len(group) == 1:
            joint = group[0]
            parent_frame, child_frame, reversed_ = self._orient(joint, parent)
            link = builder.create_link_builder(parent_link)
            record = self._joint_record(
                info, joint, parent_frame, child_frame, reversed_
            )
            link.set_joint_properties(record)
            self._fill_link(info, link, body)
            return link

        frames: list[tuple[PoseRecord, PoseRecord]] = []
        for joint in group:
            rotation = PoseRecord(orientation=self._axis_rotation(joint))
            parent_frame, child_frame, _ = self._orient(joint, parent)
            frames.append(
                (
                    compose_poses(parent_frame, rotation),
                    compose_poses(child_frame, rotation),
                )
            )
        rest = compose_poses(frames[0][0], invert_pose(frames[0][1]))
        """The child body in the parent frame with every joint at zero."""
        for joint, (parent_frame, child_frame) in zip(group[1:], frames[1:]):
            distance, angle = _pose_close(
                parent_frame, compose_poses(rest, child_frame)
            )
            if (
                distance > CONSISTENCY_POSITION_TOLERANCE
                or angle > CONSISTENCY_ANGLE_TOLERANCE
            ):
                self.warn_once(
                    f"combined frames {joint.path}",
                    f"joint {joint.path} places {child} {distance:.3g} m and {angle:.3g} rad "
                    f"away from where {group[0].path} does; the first joint's placement "
                    "is used",
                )
        axes = self._multi_axes(group, [f[1] for f in frames])
        if axes is not None:
            anchor, directions = axes
            frame = PoseRecord(position=anchor)
            records: list[JointAxisRecord] = []
            for joint, direction in zip(group, directions):
                name = self.joint_names[joint.path]
                # A locked axis of a combined joint is held by zero limits.
                limits = self._limits(joint) or (0.0, 0.0)
                records.append(
                    JointAxisRecord(
                        name=name,
                        kind="revolute" if joint.kind == "revolute" else "prismatic",
                        axis=direction,
                        limits=limits,
                        **self._joint_params(joint, joint.kind == "revolute", limits),
                    )
                )
                self._register(info, joint, name)
                self._initial(info, joint, name)
            link = builder.create_link_builder(parent_link)
            link.set_joint_properties(
                MultiAxisJointRecord(
                    name="+".join(axis.name for axis in records),
                    pose_in_parent=compose_poses(rest, frame),
                    pose_in_child=frame,
                    axes=tuple(records),
                )
            )
            self._fill_link(info, link, body)
            return link

        # Split into a chain: joint k moves intermediate link k, the last joint the body.
        previous = parent_link
        intermediates: list[LinkBuilder] = []
        for index, (joint, (_, child_frame)) in enumerate(zip(group, frames)):
            link = builder.create_link_builder(previous)
            in_parent = compose_poses(rest, child_frame) if index == 0 else child_frame
            link.set_joint_properties(
                self._single_record(info, joint, in_parent, child_frame)
            )
            if index < len(group) - 1:
                link.set_name(
                    f"{self.link_names[child]}__{self.joint_names[joint.path]}"
                )
                intermediates.append(link)
            previous = link
        self._fill_link(info, previous, body)
        self._split_mass(previous, intermediates)
        # The two bodies are no longer parent and child links; UsdPhysics never
        # collides jointed bodies (and MuJoCo never a body and its parent).
        builder.disable_collision_between(parent_link.link_name, previous.link_name)
        return previous

    def _split_mass(
        self, body_link: LinkBuilder, intermediates: list[LinkBuilder]
    ) -> None:
        """Move ``INTERMEDIATE_MASS_FRACTION`` of a body's mass to each intermediate link."""
        properties = body_link.mass_properties
        if properties is None:
            return
        for link in intermediates:
            link.mass_properties = MassPropertiesRecord(
                mass=properties.mass * INTERMEDIATE_MASS_FRACTION,
                cmass_local_pose=properties.cmass_local_pose,
                inertia=_vector(
                    np.asarray(properties.inertia) * INTERMEDIATE_MASS_FRACTION
                ),
            )
        fraction = 1.0 - len(intermediates) * INTERMEDIATE_MASS_FRACTION
        body_link.mass_properties = MassPropertiesRecord(
            mass=properties.mass * fraction,
            cmass_local_pose=properties.cmass_local_pose,
            inertia=_vector(np.asarray(properties.inertia) * fraction),
        )

    def _multi_axes(
        self, group: list[_Joint], child_frames: list[PoseRecord]
    ) -> tuple[Vector3, list[Vector3]] | None:
        """The anchor and axis directions of one multi-axis joint that reproduces these
        joints applied in order, or None when there is none: prismatic joints first, at
        most three of a kind, revolute joints through one anchor with orthogonal axes
        (within ``USD_AXIS_TOLERANCE``, then made exactly orthogonal)."""
        kinds = [j.kind for j in group]
        slides = kinds.count("prismatic")
        if kinds != ["prismatic"] * slides + ["revolute"] * (len(kinds) - slides):
            return None
        if slides > 3 or len(kinds) - slides > 3:
            return None
        directions = [
            np.asarray(quat_rotate(f.orientation, (1.0, 0.0, 0.0)))
            for f in child_frames
        ]
        hinges = list(range(slides, len(group)))
        anchor = child_frames[hinges[0]].position if hinges else (0.0, 0.0, 0.0)
        for k in hinges:
            if math.dist(child_frames[k].position, anchor) > USD_AXIS_TOLERANCE:
                return None
        for i in hinges:
            for j in hinges:
                if (
                    i < j
                    and abs(float(directions[i] @ directions[j])) > USD_AXIS_TOLERANCE
                ):
                    return None
        exact: list[Vector3] = []
        for k, direction in enumerate(directions):
            if k in hinges:
                for previous in hinges[: hinges.index(k)]:
                    earlier = np.asarray(exact[previous])
                    direction = direction - float(direction @ earlier) * earlier
            exact.append(_vector(direction / np.linalg.norm(direction)))
        return anchor, exact

    def _axis_rotation(self, joint: _Joint) -> Quaternion:
        axis = str(getattr(joint.desc, "axis", "X")).rsplit(".", 1)[-1]
        return quat_x_to_axis(_AXIS_VECTORS.get(axis, (1.0, 0.0, 0.0)))

    def _joint_record(
        self,
        info: _ArticulationInfo,
        joint: _Joint,
        parent_frame: PoseRecord,
        child_frame: PoseRecord,
        reversed_: bool,
    ) -> JointRecord:
        name = self.joint_names[joint.path]
        if joint.kind == "fixed":
            self._register(info, joint, None)
            return FixedJointRecord(
                name=name, pose_in_parent=parent_frame, pose_in_child=child_frame
            )
        if joint.kind == "spherical":
            self.structural(
                f"spherical joint {joint.path} is not supported; it is treated as fixed"
            )
            self.placed.add(joint.path)
            return FixedJointRecord(
                name=name, pose_in_parent=parent_frame, pose_in_child=child_frame
            )
        if joint.kind == "d6":
            return self._d6_record(info, joint, parent_frame, child_frame, reversed_)
        rotation = PoseRecord(orientation=self._axis_rotation(joint))
        if reversed_:
            # Child and parent swap: turning the axis around keeps the joint position.
            rotation = compose_poses(
                rotation, PoseRecord(orientation=(0.0, 0.0, 1.0, 0.0))
            )
        return self._single_record(
            info,
            joint,
            compose_poses(parent_frame, rotation),
            compose_poses(child_frame, rotation),
        )

    def _single_record(
        self,
        info: _ArticulationInfo,
        joint: _Joint,
        pose_in_parent: PoseRecord,
        pose_in_child: PoseRecord,
    ) -> JointRecord:
        """A revolute or prismatic joint whose frames already have x along the axis."""
        name = self.joint_names[joint.path]
        angular = joint.kind == "revolute"
        limits = self._limits(joint)
        self._register(info, joint, None)
        poses: dict[str, Any] = {
            "name": name,
            "pose_in_parent": pose_in_parent,
            "pose_in_child": pose_in_child,
        }
        if limits is None:
            return FixedJointRecord(**poses)
        params = self._joint_params(joint, angular, limits)
        self._initial(info, joint, name)
        if not angular:
            return PrismaticJointRecord(**poses, limits=limits, **params)
        if limits == UNBOUNDED_LIMITS:
            return ContinuousJointRecord(**poses, **params)
        return RevoluteJointRecord(**poses, limits=limits, **params)

    def _limits(self, joint: _Joint) -> tuple[float, float] | None:
        """The joint's limits in meters or radians; ``None`` for a locked joint (lower
        limit above the upper one) with ``strict=False``."""
        limit = joint.desc.limit
        if not limit.enabled:
            return UNBOUNDED_LIMITS
        scale = _DEG if joint.kind == "revolute" else self.mpu
        lower, upper = float(limit.lower), float(limit.upper)
        if not (math.isfinite(lower) or math.isfinite(upper)):
            return UNBOUNDED_LIMITS
        if lower > upper:
            self.structural(
                f"joint {joint.path} has a lower limit above its upper limit; locked "
                "joints are not supported, it is treated as fixed"
            )
            return None
        return (lower * scale, upper * scale)

    def _initial(
        self, info: _ArticulationInfo, joint: _Joint, name: str, dof: str | None = None
    ) -> None:
        if dof is None:
            dof = "angular" if joint.kind == "revolute" else "linear"
        scale = _DEG if dof in ("angular", "rotX", "rotY", "rotZ") else self.mpu
        position = self._attr(joint.prim, f"state:{dof}:physics:position")
        if position is not None:
            info.builder.initial_joint_positions[name] = float(position) * scale
        velocity = self._attr(joint.prim, f"state:{dof}:physics:velocity")
        if velocity is not None:
            info.builder.initial_joint_velocities[name] = float(velocity) * scale

    def _joint_params(
        self,
        joint: _Joint,
        angular: bool,
        limits: tuple[float, float],
        dof: str | None = None,
    ) -> dict[str, Any]:
        """Passive settings, drive and engine parameters of one axis of a joint, in SI
        units and radians. ``dof`` names the drive instance; it defaults to
        ``angular`` or ``linear``."""
        prim = joint.prim
        kpu, mpu = self.kpu, self.mpu
        dof = dof or ("angular" if angular else "linear")
        # Units of a torque and of a force, and of what one radian or meter is worth.
        effort = kpu * mpu * mpu if angular else kpu * mpu
        coordinate = 1.0 if angular else mpu
        params: dict[str, Any] = {}
        # PhysxLimitAPI uses torque per degree or force per stage distance unit.
        # Read the instance named for this axis, including D6's transX/rotX etc.
        limit_ke = self._attr(prim, f"physxLimit:{dof}:stiffness")
        limit_kd = self._attr(prim, f"physxLimit:{dof}:damping")
        limit_response = None
        if limit_ke is not None or limit_kd is not None:
            scale = effort / (_DEG if angular else mpu)
            limit_response = JointLimitResponse(
                stiffness=float(limit_ke or 0.0) * scale,
                damping=float(limit_kd or 0.0) * scale,
            )
            params["limit_response"] = limit_response
        found = self._first(
            prim, ("newton:armature", "physxJoint:armature", "mjc:armature")
        )
        if found is not None:
            # kg·m² for a rotation, kg for a translation.
            params["armature"] = float(found[1]) * (effort if angular else kpu)
        found = self._first(prim, ("newton:damping", "mjc:damping"))
        if found is not None:
            value = float(found[1])
            if angular and found[0] == "newton:damping":
                value /= _DEG
            params["damping"] = value * effort / coordinate
        found = self._first(prim, ("newton:friction", "mjc:frictionloss"))
        if found is not None:
            params["friction"] = float(found[1]) * effort
        found = self._first(
            prim, ("newton:velocityLimit", "physxJoint:maxJointVelocity")
        )
        if found is not None:
            params["velocity_limit"] = float(found[1]) * (_DEG if angular else mpu)
        stiffness = self._attr(prim, "mjc:stiffness")
        if stiffness is not None:
            params["spring_stiffness"] = float(stiffness) * effort / coordinate
        spring_rest = self._attr(prim, "mjc:springref")
        if spring_rest is not None:
            params["spring_rest"] = float(spring_rest) * (
                self.angle_scale if angular else mpu
            )
        reference = self._attr(prim, "mjc:ref")
        if reference is not None and float(reference) != 0.0:
            self.warn_once(
                f"ref {joint.path}",
                f"joint {joint.path} has the MuJoCo reference position {float(reference)}; "
                "USD joints are at zero when their frames align, so it is not imported",
            )
        engine: dict[str, object] = {}
        for key, name, length in (
            ("mujoco:solreflimit", "mjc:solreflimit", 2),
            ("mujoco:solimplimit", "mjc:solimplimit", 5),
        ):
            if (
                name == "mjc:solreflimit"
                and limit_response is not None
                and (limit_response.stiffness > 0 or limit_response.damping > 0)
            ):
                # The MjcJointAPI fallback must not hide authored force gains.
                attr = prim.GetAttribute(name)
                value = attr.Get() if attr and attr.HasAuthoredValueOpinion() else None
            else:
                value = self._mjc(prim, name)
            if value is not None:
                engine[key] = tuple(float(x) for x in list(value)[:length])
        if (
            limit_response is not None
            and limits != UNBOUNDED_LIMITS
            and limits[0] < limits[1]
            and "mujoco:solreflimit" not in engine
        ):
            self._warn_physx_limit_response(joint, dof, limit_response)
        margin = self._mjc(prim, "mjc:margin")
        if margin is not None:
            engine["mujoco:limit_margin"] = float(margin) * coordinate
        if engine:
            params["engine_params"] = engine
        drive = self._drive(joint, angular, dof)
        if drive is not None:
            params["drive"] = drive
        return params

    def _drive(self, joint: _Joint, angular: bool, dof: str) -> DriveRecord | None:
        px = self.px
        prim = joint.prim
        mjc = self.drives.get(joint.path)
        if not prim.HasAPI(px.UsdPhysics.DriveAPI, dof):
            return mjc
        api = px.UsdPhysics.DriveAPI(prim, dof)
        if mjc is not None:
            self.warn_once(
                f"two drives {joint.path}",
                f"joint {joint.path} has a DriveAPI and an MjcActuator; the DriveAPI is used",
            )
        kind = str(api.GetTypeAttr().Get() or "force")
        if kind == "acceleration":
            self.warn_once(
                "acceleration drive",
                f"acceleration drives are read as force drives (e.g. {joint.path})",
            )
        kpu, mpu = self.kpu, self.mpu
        per_unit = 1.0 / _DEG if angular else 1.0
        effort = kpu * mpu * mpu if angular else kpu * mpu
        coordinate = 1.0 if angular else mpu
        stiffness = (
            float(api.GetStiffnessAttr().Get() or 0.0) * per_unit * effort / coordinate
        )
        damping = (
            float(api.GetDampingAttr().Get() or 0.0) * per_unit * effort / coordinate
        )
        max_force = api.GetMaxForceAttr().Get()
        force_limit = (
            float(max_force) * effort
            if max_force is not None and math.isfinite(max_force) and max_force >= 0.0
            else float("inf")
        )
        target_velocity = float(api.GetTargetVelocityAttr().Get() or 0.0)
        mode: Literal["position", "velocity", "position_velocity", "effort"]
        # A position actuator's damping already tracks zero velocity.
        if stiffness > 0.0 and damping > 0.0 and target_velocity != 0.0:
            mode = "position_velocity"
        elif stiffness > 0.0:
            mode = "position"
        elif damping > 0.0:
            mode = "velocity"
        else:
            mode = "effort"
        return DriveRecord(
            mode=mode,
            stiffness=stiffness,
            damping=damping,
            force_limit=force_limit,
            target_position=float(api.GetTargetPositionAttr().Get() or 0.0)
            * (_DEG if angular else mpu),
            target_velocity=target_velocity * (_DEG if angular else mpu),
        )

    def _d6_record(
        self,
        info: _ArticulationInfo,
        joint: _Joint,
        parent_frame: PoseRecord,
        child_frame: PoseRecord,
        reversed_: bool,
    ) -> JointRecord:
        name = self.joint_names[joint.path]
        limits: dict[str, tuple[float, float]] = {}
        for pair in joint.desc.jointLimits:
            # JointDOF names are capitalized (TransX, RotZ); the LimitAPI instances not.
            name_ = str(pair.first).rsplit(".", 1)[-1]
            dof = name_[:1].lower() + name_[1:]
            limit = pair.second
            if limit.enabled:
                limits[dof] = (float(limit.lower), float(limit.upper))
        prim = self.stage.GetPrimAtPath(joint.path)
        applied = {
            schema.split(":", 1)[1]
            for schema in self._schemas(prim)
            if schema.startswith("PhysicsLimitAPI:")
        }
        unapplied = [
            dof
            for dof in _D6_DOFS
            if dof not in applied
            and any(
                prim.GetAttribute(f"limit:{dof}:physics:{end}").HasAuthoredValue()
                for end in ("low", "high")
            )
        ]
        if unapplied:
            # UsdPhysics reads only the limits of applied LimitAPI instances; the
            # others are free axes, whatever their attributes say.
            self.warn_once(
                "unapplied limits",
                "D6 joints write limits for axes without applying their "
                "PhysicsLimitAPI, which leaves those axes free (e.g. "
                f"{joint.path}: {', '.join(unapplied)})",
            )
        free = [
            dof
            for dof in _D6_DOFS
            # A lower limit at or above the upper one locks the axis, as PhysX and
            # Newton read it.
            if not (dof in limits and limits[dof][0] >= limits[dof][1])
        ]
        if not free:
            self._register(info, joint, None)
            return FixedJointRecord(
                name=name, pose_in_parent=parent_frame, pose_in_child=child_frame
            )
        if reversed_ and len(free) > 1:
            self.structural(
                f"D6 joint {joint.path} has several axes and {joint.body0} as its child; "
                "reversed multi-axis joints are not supported"
            )
        if len([d for d in free if d.startswith("rot")]) > 1:
            self.warn_once(
                "d6 rotations",
                f"D6 joint {joint.path} rotates about several axes; MS4 turns them in "
                "order, while PhysX uses swing and twist",
            )
        axes: list[JointAxisRecord] = []
        for dof in free:
            angular = dof.startswith("rot")
            scale = _DEG if angular else self.mpu
            lower, upper = limits.get(dof, (-math.inf, math.inf))
            axis_limits = (lower * scale, upper * scale)
            params = self._joint_params(joint, angular, axis_limits, dof)
            axis_name = f"{name}_{dof}" if len(free) > 1 else name
            axis = _AXIS_VECTORS[dof[-1]]
            if reversed_:
                axis = (-axis[0], -axis[1], -axis[2])
            axes.append(
                JointAxisRecord(
                    name=axis_name,
                    kind="revolute" if angular else "prismatic",
                    axis=axis,
                    limits=axis_limits,
                    **params,
                )
            )
            self._initial(info, joint, axis_name, dof)
        if len(axes) == 1:
            axis = axes[0]
            rotation = PoseRecord(orientation=quat_x_to_axis(axis.axis))
            self._register(info, joint, None)
            poses: dict[str, Any] = {
                "name": name,
                "pose_in_parent": compose_poses(parent_frame, rotation),
                "pose_in_child": compose_poses(child_frame, rotation),
                "friction": axis.friction,
                "damping": axis.damping,
                "armature": axis.armature,
                "velocity_limit": axis.velocity_limit,
                "spring_stiffness": axis.spring_stiffness,
                "spring_rest": axis.spring_rest,
                "drive": axis.drive,
                "engine_params": axis.engine_params,
            }
            if axis.kind == "prismatic":
                return PrismaticJointRecord(**poses, limits=axis.limits)
            if axis.limits == UNBOUNDED_LIMITS:
                return ContinuousJointRecord(**poses)
            return RevoluteJointRecord(**poses, limits=axis.limits)
        self.placed.add(joint.path)
        return MultiAxisJointRecord(
            name=name,
            pose_in_parent=parent_frame,
            pose_in_child=child_frame,
            axes=tuple(axes),
        )

    # ------------------------------------------------------------------------ #
    # Couplings, filters and checks
    # ------------------------------------------------------------------------ #
    def _name_articulations(self) -> None:
        single = len(self.articulations) == 1
        taken: set[str] = set()
        for info in self.articulations:
            own = info.root_prim.rsplit("/", 1)[-1]
            if self.loader.name:
                name = self.loader.name if single else f"{self.loader.name}-{own}"
            else:
                name = own
            candidate, index = name, 1
            while candidate in taken:
                candidate = f"{name}_{index}"
                index += 1
            taken.add(candidate)
            info.builder.set_name(candidate)

    def _mimic_joints(self) -> None:
        px = self.px
        for path, ref in list(self.joint_refs.items()):
            prim = self.stage.GetPrimAtPath(path)
            if not prim.IsValid():
                continue
            schemas = self._schemas(prim)
            newton = "NewtonMimicAPI" in schemas or "MjcEqualityJointAPI" in schemas
            physx = [s for s in schemas if s.startswith("PhysxMimicJointAPI")]
            if not newton and not physx:
                continue
            if newton:
                enabled = self._attr(prim, "newton:mimicEnabled")
                if enabled is not None and not bool(enabled):
                    continue
                leaders = self._targets(prim, "newton:mimicJoint")
                coef0 = self._attr(prim, "newton:mimicCoef0")
                if coef0 is None:
                    coef0 = float(self._attr(prim, "mjc:coef0") or 0.0)
                elif prim.IsA(px.UsdPhysics.RevoluteJoint):
                    coef0 = float(coef0) * _DEG
                elif prim.IsA(px.UsdPhysics.PrismaticJoint):
                    coef0 = float(coef0) * self.mpu
                coef1 = self._attr(prim, "newton:mimicCoef1")
                if coef1 is None:
                    coef1 = self._attr(prim, "mjc:coef1")
                coef1 = 1.0 if coef1 is None else float(coef1)
                higher = [
                    float(self._attr(prim, f"mjc:coef{k}") or 0.0) for k in (2, 3, 4)
                ]
                if any(higher):
                    self.structural(
                        f"joint {path} follows another joint with a nonlinear polynomial"
                    )
                    continue
                if "MjcEqualityJointAPI" in schemas:
                    solref = self._attr(prim, "mjc:solref")
                    solimp = self._attr(prim, "mjc:solimp")
                    if (solref is not None and tuple(solref) != EQUALITY_SOLREF) or (
                        solimp is not None and tuple(solimp) != EQUALITY_SOLIMP
                    ):
                        self.warn_once(
                            f"equality solver {path}",
                            f"joint equality {path} sets solref or solimp; Newton gives "
                            "mimic joints MuJoCo's defaults",
                        )
                if physx:
                    self.warn_once(
                        f"two mimics {path}",
                        f"joint {path} has NewtonMimicAPI and PhysxMimicJointAPI; the "
                        "Newton one is used",
                    )
                offset, multiplier = float(coef0), coef1
            else:
                axis = physx[0].split(":", 1)[1] if ":" in physx[0] else ""
                leaders = self._targets(prim, f"physxMimicJoint:{axis}:referenceJoint")
                gearing = self._attr(prim, f"physxMimicJoint:{axis}:gearing")
                offset_value = self._attr(prim, f"physxMimicJoint:{axis}:offset")
                gearing = 1.0 if gearing is None else float(gearing)
                offset_value = 0.0 if offset_value is None else float(offset_value)
                # Newton reads the PhysX offset unconverted: radians, or stage lengths.
                scale = 1.0 if ref.angular else self.mpu
                offset, multiplier = -offset_value * scale, -gearing
            if not leaders:
                self.warn_once(
                    f"mimic target {path}",
                    f"joint {path} follows no joint; its mimic is not imported",
                )
                continue
            leader = self.joint_refs.get(leaders[0])
            if (
                leader is None
                or leader.builder is not ref.builder
                or not (ref.single_axis and leader.single_axis)
            ):
                self.structural(
                    f"joint {path} follows {leaders[0]}, which is not a single-axis joint "
                    "of its articulation"
                )
                continue
            ref.builder.add_mimic_joint(
                ref.name, leader.name, multiplier=multiplier, offset=offset
            )

    def _collision_filters(self) -> None:
        """Disable link pairs whose colliders UsdPhysics never collides."""
        px = self.px
        disabled: set[tuple[str, str]] = set()
        for path, desc in self.colliders.items():
            for target in desc.filteredCollisions:
                for other in self._colliders_of(str(target)):
                    disabled.add((path, other))
            body = self.bodies.get(str(desc.rigidBody))
            if body is not None:
                for target in body.desc.filteredCollisions:
                    for other in self._colliders_of(str(target)):
                        disabled.add((path, other))
        for _, desc in self.descs.get("Articulation", []):
            mine = [c for root in desc.rootPrims for c in self._colliders_of(str(root))]
            for target in desc.filteredCollisions:
                for other in self._colliders_of(str(target)):
                    for path in mine:
                        disabled.add((path, other))
        groups = self.descs.get("CollisionGroup", [])
        if groups:
            table = px.UsdPhysics.CollisionGroup.ComputeCollisionGroupTable(self.stage)
            names = [str(g) for g in table.GetGroups()]
            members: dict[str, list[str]] = defaultdict(list)
            for path, desc in self.colliders.items():
                for group in desc.collisionGroups:
                    members[str(group)].append(path)
            for i, first in enumerate(names):
                for j, second in enumerate(names):
                    if j < i or table.IsCollisionEnabled(i, j):
                        continue
                    for a in members.get(first, []):
                        for b in members.get(second, []):
                            if a != b:
                                disabled.add((a, b))
        if not disabled:
            return
        symmetric = disabled | {(b, a) for a, b in disabled}
        link_pairs: dict[tuple[int, str, str], ArticulationBuilder] = {}
        for a, b in symmetric:
            entity_a = self.entity_of_collider.get(a)
            entity_b = self.entity_of_collider.get(b)
            if entity_a is None or entity_b is None or entity_a[0] is entity_b[0]:
                continue
            builder_a = self._articulation_of(entity_a[0])
            builder_b = self._articulation_of(entity_b[0])
            if builder_a is None or builder_a is not builder_b:
                self.warn_once(
                    "cross filter",
                    "collision filters between different articulations or actors are not "
                    "imported",
                )
                continue
            names = sorted((entity_a[1], entity_b[1]))
            link_pairs[(id(builder_a), names[0], names[1])] = builder_a
        for (_, first, second), builder in link_pairs.items():
            links = {link.link_name: link for link in builder.link_builders}
            colliders_a = self._link_colliders(links[first])
            colliders_b = self._link_colliders(links[second])
            if all((a, b) in symmetric for a in colliders_a for b in colliders_b):
                builder.disable_collision_between(first, second)
            else:
                self.warn_once(
                    f"partial filter {first} {second}",
                    f"only some colliders of links {first!r} and {second!r} are filtered; "
                    "MS4 filters whole links, so the filter is not imported",
                )

    def _link_colliders(self, link: LinkBuilder) -> list[str]:
        return [p for p, (b, _) in self.entity_of_collider.items() if b is link]

    def _articulation_of(self, entity: object) -> ArticulationBuilder | None:
        for info in self.articulations:
            if any(link is entity for link in info.builder.link_builders):
                return info.builder
        return None

    def _colliders_of(self, target: str) -> list[str]:
        if target in self.colliders:
            return [target]
        body = self.bodies.get(target)
        if body is not None:
            return list(body.colliders)
        prefix = target.rstrip("/") + "/"
        return [p for p in self.colliders if p.startswith(prefix)]

    def _check_consistency(self, info: _ArticulationInfo) -> None:
        """Warn when the joints place bodies away from the poses written in the file."""
        builder = info.builder
        poses: list[PoseRecord] = []
        worst = (0.0, 0.0, "")
        for link in builder.link_builders:
            record = link.joint_record
            if link.parent is None:
                poses.append(builder.initial_pose)
                continue
            motion = PoseRecord()
            if isinstance(record, MultiAxisJointRecord):
                for axis in record.axes:
                    q = info.builder.initial_joint_positions.get(axis.name, 0.0)
                    if axis.kind == "prismatic":
                        step = PoseRecord(position=_vector(np.asarray(axis.axis) * q))
                    else:
                        step = PoseRecord(
                            orientation=quat_from_axis_angle(axis.axis, q)
                        )
                    motion = compose_poses(motion, step)
            elif isinstance(record, (RevoluteJointRecord, ContinuousJointRecord)):
                q = info.builder.initial_joint_positions.get(record.name, 0.0)
                motion = PoseRecord(
                    orientation=quat_from_axis_angle((1.0, 0.0, 0.0), q)
                )
            elif isinstance(record, PrismaticJointRecord):
                q = info.builder.initial_joint_positions.get(record.name, 0.0)
                motion = PoseRecord(position=(q, 0.0, 0.0))
            poses.append(
                compose_poses(
                    compose_poses(
                        compose_poses(poses[link.parent.index], record.pose_in_parent),
                        motion,
                    ),
                    invert_pose(record.pose_in_child),
                )
            )
        for path, link in info.link_of_body.items():
            distance, angle = _pose_close(poses[link.index], self.bodies[path].pose)
            if distance > worst[0] or angle > worst[1]:
                worst = (max(worst[0], distance), max(worst[1], angle), path)
        if (
            worst[0] > CONSISTENCY_POSITION_TOLERANCE
            or worst[1] > CONSISTENCY_ANGLE_TOLERANCE
        ):
            logger.warning(
                "%s: the joints of %s place its bodies up to %.3g m and %.3g rad away from "
                "the poses written in the file (e.g. %s); the joints are used.",
                self.file,
                builder.name,
                worst[0],
                worst[1],
                worst[2],
            )


def _icosphere(radius: float) -> MeshData:
    import trimesh

    sphere = trimesh.creation.icosphere(  # pyright: ignore[reportUnknownMemberType]
        subdivisions=3, radius=radius
    )
    return MeshData(
        vertices=np.asarray(sphere.vertices, dtype=np.float64),
        faces=np.asarray(sphere.faces, dtype=np.int32),
    )


def _watertight(shape: _Shape) -> bool:
    import trimesh

    assert shape.mesh is not None
    mesh = trimesh.Trimesh(
        vertices=shape.mesh.vertices, faces=shape.mesh.faces, process=True
    )
    return bool(mesh.is_watertight)


__all__ = ["ParsedUSDData", "USDActuator", "USDLoader", "USD_INSTALL_HINT"]
