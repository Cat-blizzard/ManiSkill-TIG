# Defines typed geometry and joint records shared by backend-agnostic builders.

import math
from dataclasses import dataclass, field
from typing import Any, Literal, Mapping, TypeAlias

import numpy as np

Vector3 = tuple[float, float, float]
Quaternion = tuple[float, float, float, float]
JointLimits = tuple[float, float]

UNBOUNDED_LIMITS: JointLimits = (float("-inf"), float("inf"))


@dataclass(frozen=True, slots=True, kw_only=True)
class PoseRecord:
    """Describe a backend-agnostic rigid transform."""

    position: Vector3 = (0.0, 0.0, 0.0)
    orientation: Quaternion = (0.0, 0.0, 0.0, 1.0)


@dataclass(frozen=True, slots=True, kw_only=True)
class PhysicalMaterialRecord:
    """Describe the contact material of a collision shape, as in SAPIEN.

    Backends with a single friction coefficient (MuJoCo) use the static friction.
    """

    static_friction: float = 0.3
    dynamic_friction: float = 0.3
    restitution: float = 0.0


@dataclass(frozen=True, slots=True, kw_only=True)
class VisualMaterialRecord:
    """Describe the appearance of a visual shape, for any backend.

    A visual record's ``material`` may hold one; backends ignore what they cannot show.
    """

    base_color: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    """RGBA, each in [0, 1]."""


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class MeshData:
    """A triangle mesh given by its vertices and faces instead of a file.

    The arrays are copied into read-only float64 vertices of shape ``(N, 3)`` and int32
    faces of shape ``(M, 3)``. Two meshes are equal when their arrays are.
    """

    vertices: np.ndarray[Any, np.dtype[np.float64]]
    faces: np.ndarray[Any, np.dtype[np.int32]]

    def __post_init__(self) -> None:
        vertices = np.array(self.vertices, dtype=np.float64)
        faces = np.array(self.faces, dtype=np.int32)
        if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) == 0:
            raise ValueError(
                f"mesh vertices must have shape (N, 3), not {vertices.shape}"
            )
        if faces.ndim != 2 or faces.shape[1] != 3 or len(faces) == 0:
            raise ValueError(f"mesh faces must have shape (M, 3), not {faces.shape}")
        if not np.isfinite(vertices).all():
            raise ValueError("mesh vertices must be finite")
        if faces.min() < 0 or faces.max() >= len(vertices):
            raise ValueError("mesh faces index missing vertices")
        vertices.setflags(write=False)
        faces.setflags(write=False)
        object.__setattr__(self, "vertices", vertices)
        object.__setattr__(self, "faces", faces)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MeshData):
            return NotImplemented
        return bool(
            np.array_equal(self.vertices, other.vertices)
            and np.array_equal(self.faces, other.faces)
        )

    def __hash__(self) -> int:
        return hash((self.vertices.tobytes(), self.faces.tobytes()))


DEFAULT_COLLISION_BITS = (1, 1)
"""Collision type and affinity of a shape that collides with every default shape."""


def _check_collision_bits(record: Any) -> None:
    """Require collision type and affinity to be 32-bit masks."""
    for name in ("collision_type", "collision_affinity"):
        value = getattr(record, name)
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an int, not {type(value).__name__}")
        if not 0 <= value < 2**32:
            raise ValueError(f"{name} must be a 32-bit mask, not {value}")


def _check_mesh_source(record: Any) -> None:
    """Require exactly one of a mesh file and inline mesh data."""
    if bool(record.filename) == (record.mesh is not None):
        raise ValueError(
            f"{type(record).__name__} needs exactly one of filename and mesh"
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class _CollisionRecordBase:
    """Provide fields shared by every typed collision record.

    ``collision_type`` and ``collision_affinity`` follow MuJoCo's ``contype`` and
    ``conaffinity``: two shapes can collide when the type of either shares a bit with
    the affinity of the other. Other filters (disabled link pairs, parent and child
    links) apply on top. A shape with both masks zero collides with nothing.
    """

    name: str = ""
    pose: PoseRecord = PoseRecord()
    material: object | None = None
    collision_type: int = 1
    collision_affinity: int = 1
    engine_params: Mapping[str, object] = field(
        default_factory=lambda: dict[str, object]()
    )
    """Engine-specific settings by namespaced key, such as ``"mujoco:condim"``. Each
    backend reads the keys of its own namespace and ignores the others."""

    def __post_init__(self) -> None:
        _check_collision_bits(self)


@dataclass(frozen=True, slots=True, kw_only=True)
class PlaneCollisionRecord(_CollisionRecordBase):
    """Describe an infinite plane collision."""


@dataclass(frozen=True, slots=True, kw_only=True)
class BoxCollisionRecord(_CollisionRecordBase):
    """Describe a box collision."""

    half_size: Vector3 = (1.0, 1.0, 1.0)
    density: float = 1000.0


@dataclass(frozen=True, slots=True, kw_only=True)
class CapsuleCollisionRecord(_CollisionRecordBase):
    """Describe a capsule collision."""

    radius: float = 1.0
    half_length: float = 1.0
    density: float = 1000.0


@dataclass(frozen=True, slots=True, kw_only=True)
class CylinderCollisionRecord(_CollisionRecordBase):
    """Describe a cylinder collision."""

    radius: float = 1.0
    half_length: float = 1.0
    density: float = 1000.0


@dataclass(frozen=True, slots=True, kw_only=True)
class SphereCollisionRecord(_CollisionRecordBase):
    """Describe a sphere collision."""

    radius: float = 1.0
    density: float = 1000.0


@dataclass(frozen=True, slots=True, kw_only=True)
class EllipsoidCollisionRecord(_CollisionRecordBase):
    """Describe an ellipsoid collision with semi-axes along the local x, y and z axes."""

    radii: Vector3 = (1.0, 1.0, 1.0)
    density: float = 1000.0


@dataclass(frozen=True, slots=True, kw_only=True)
class ConvexMeshCollisionRecord(_CollisionRecordBase):
    """Describe one convex collision mesh, from a file or inline data."""

    filename: str = ""
    mesh: MeshData | None = None
    scale: Vector3 = (1.0, 1.0, 1.0)
    density: float = 1000.0

    def __post_init__(self) -> None:
        _check_collision_bits(self)
        _check_mesh_source(self)


@dataclass(frozen=True, slots=True, kw_only=True)
class MultipleConvexMeshCollisionRecord(_CollisionRecordBase):
    """Describe multiple convex collision meshes loaded from a file."""

    filename: str
    scale: Vector3 = (1.0, 1.0, 1.0)
    density: float = 1000.0
    decomposition: Literal["none", "coacd"] = "none"
    decomposition_params: Mapping[str, object] | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class NonconvexMeshCollisionRecord(_CollisionRecordBase):
    """Describe one non-convex collision mesh, from a file or inline data."""

    filename: str = ""
    mesh: MeshData | None = None
    scale: Vector3 = (1.0, 1.0, 1.0)
    density: float = 1000.0

    def __post_init__(self) -> None:
        _check_collision_bits(self)
        _check_mesh_source(self)


CollisionRecord: TypeAlias = (
    PlaneCollisionRecord
    | BoxCollisionRecord
    | CapsuleCollisionRecord
    | CylinderCollisionRecord
    | SphereCollisionRecord
    | EllipsoidCollisionRecord
    | ConvexMeshCollisionRecord
    | MultipleConvexMeshCollisionRecord
    | NonconvexMeshCollisionRecord
)


@dataclass(frozen=True, slots=True, kw_only=True)
class _VisualRecordBase:
    """Provide fields shared by every typed visual record."""

    name: str = ""
    pose: PoseRecord = PoseRecord()
    material: object | None = None
    """A ``VisualMaterialRecord``, or a material only one backend understands."""


@dataclass(frozen=True, slots=True, kw_only=True)
class PlaneVisualRecord(_VisualRecordBase):
    """Describe a plane visual."""

    width: float = 10.0
    length: float = 10.0


@dataclass(frozen=True, slots=True, kw_only=True)
class BoxVisualRecord(_VisualRecordBase):
    """Describe a box visual."""

    half_size: Vector3 = (1.0, 1.0, 1.0)


@dataclass(frozen=True, slots=True, kw_only=True)
class CapsuleVisualRecord(_VisualRecordBase):
    """Describe a capsule visual."""

    radius: float = 1.0
    half_length: float = 1.0


@dataclass(frozen=True, slots=True, kw_only=True)
class CylinderVisualRecord(_VisualRecordBase):
    """Describe a cylinder visual."""

    radius: float = 1.0
    half_length: float = 1.0


@dataclass(frozen=True, slots=True, kw_only=True)
class SphereVisualRecord(_VisualRecordBase):
    """Describe a sphere visual."""

    radius: float = 1.0


@dataclass(frozen=True, slots=True, kw_only=True)
class MeshVisualRecord(_VisualRecordBase):
    """Describe a visual mesh, from a file or inline data."""

    filename: str = ""
    mesh: MeshData | None = None
    scale: Vector3 = (1.0, 1.0, 1.0)

    def __post_init__(self) -> None:
        _check_mesh_source(self)


VisualRecord: TypeAlias = (
    PlaneVisualRecord
    | BoxVisualRecord
    | CapsuleVisualRecord
    | CylinderVisualRecord
    | SphereVisualRecord
    | MeshVisualRecord
)


@dataclass(frozen=True, slots=True, kw_only=True)
class MassPropertiesRecord:
    """Describe explicit mass properties of a body.

    The inertia is stored in its principal frame, as SAPIEN does: ``cmass_local_pose``
    places the center of mass and orients the principal axes in the body frame, and
    ``inertia`` holds the principal moments about those axes.
    """

    mass: float
    cmass_local_pose: PoseRecord = PoseRecord()
    inertia: Vector3 = (0.0, 0.0, 0.0)


DriveMode: TypeAlias = Literal[
    "none", "position", "velocity", "position_velocity", "effort"
]
"""How a joint is actuated.

- ``none``: passive joint without a drive.
- ``position``: tracks a position target; the damping acts on the joint velocity.
- ``velocity``: tracks a velocity target.
- ``position_velocity``: tracks a position and a velocity target,
  ``stiffness * (q_target - q) + damping * (qd_target - qd)``.
- ``effort``: driven only by applied joint forces.
"""


@dataclass(frozen=True, slots=True, kw_only=True)
class DriveRecord:
    """Describe the drive of a joint.

    The mode is fixed when the articulation is built because some backends (MuJoCo Warp)
    create their actuators at compile time. Stiffness, damping and the force limit are
    initial values that can be changed after the build.
    """

    mode: DriveMode = "position"
    stiffness: float = 0.0
    damping: float = 0.0
    force_limit: float = float("inf")
    target_position: float = 0.0
    """Initial position target in metres or radians."""
    target_velocity: float = 0.0
    """Initial velocity target in metres/s or radians/s."""


@dataclass(frozen=True, slots=True, kw_only=True)
class JointLimitResponse:
    """Force-space gains for a bound, in newtons/metre or torque/radian.

    Damping is expressed per metre/s or radian/s. Two zeros select the
    backend's native limit response.
    """

    stiffness: float = 0.0
    damping: float = 0.0

    def __post_init__(self) -> None:
        for name in ("stiffness", "damping"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"joint limit {name} must be finite and non-negative")


@dataclass(frozen=True, slots=True, kw_only=True)
class _JointRecordBase:
    """Provide fields shared by every typed articulation joint record.

    Movable joints move along or about the x-axis of the joint frame. The joint frame is
    ``pose_in_parent`` in the parent link frame and ``pose_in_child`` in the child link
    frame; the two coincide when the joint position is zero.
    """

    name: str = ""
    pose_in_parent: PoseRecord = PoseRecord()
    pose_in_child: PoseRecord = PoseRecord()
    friction: float = 0.0
    damping: float = 0.0
    armature: float = 0.0
    velocity_limit: float = float("inf")
    spring_stiffness: float = 0.0
    """Stiffness of a passive spring pulling the joint toward ``spring_rest``."""
    spring_rest: float = 0.0
    """Joint position at which the passive spring exerts no force."""
    limit_response: JointLimitResponse | None = None
    drive: DriveRecord | None = None
    engine_params: Mapping[str, object] = field(
        default_factory=lambda: dict[str, object]()
    )
    """Engine-specific settings by namespaced key, such as ``"mujoco:condim"``. Each
    backend reads the keys of its own namespace and ignores the others."""


@dataclass(frozen=True, slots=True, kw_only=True)
class UndefinedJointRecord(_JointRecordBase):
    """Describe an unspecified root joint."""


@dataclass(frozen=True, slots=True, kw_only=True)
class FixedJointRecord(_JointRecordBase):
    """Describe a fixed joint."""


@dataclass(frozen=True, slots=True, kw_only=True)
class RevoluteJointRecord(_JointRecordBase):
    """Describe a bounded revolute joint."""

    limits: JointLimits = UNBOUNDED_LIMITS


@dataclass(frozen=True, slots=True, kw_only=True)
class RevoluteUnwrappedJointRecord(_JointRecordBase):
    """Describe an unwrapped revolute joint."""

    limits: JointLimits = UNBOUNDED_LIMITS


@dataclass(frozen=True, slots=True, kw_only=True)
class PrismaticJointRecord(_JointRecordBase):
    """Describe a bounded prismatic joint."""

    limits: JointLimits = UNBOUNDED_LIMITS


@dataclass(frozen=True, slots=True, kw_only=True)
class ContinuousJointRecord(_JointRecordBase):
    """Describe a continuous revolute joint."""


JointAxisKind: TypeAlias = Literal["revolute", "prismatic"]
"""Motion of one axis of a multi-axis joint."""


@dataclass(frozen=True, slots=True, kw_only=True)
class JointAxisRecord:
    """Describe one degree of freedom of a multi-axis joint.

    Every axis is a joint of its own in the built articulation: it has a name, a column
    in qpos and its own drive.
    """

    name: str
    kind: JointAxisKind
    axis: Vector3
    """Unit direction of the axis in the joint frame."""
    limits: JointLimits = UNBOUNDED_LIMITS
    friction: float = 0.0
    damping: float = 0.0
    armature: float = 0.0
    velocity_limit: float = float("inf")
    spring_stiffness: float = 0.0
    """Stiffness of a passive spring pulling the joint toward ``spring_rest``."""
    spring_rest: float = 0.0
    """Joint position at which the passive spring exerts no force."""
    limit_response: JointLimitResponse | None = None
    drive: DriveRecord | None = None
    engine_params: Mapping[str, object] = field(
        default_factory=lambda: dict[str, object]()
    )
    """Engine-specific settings by namespaced key, such as ``"mujoco:condim"``. Each
    backend reads the keys of its own namespace and ignores the others."""


@dataclass(frozen=True, slots=True, kw_only=True)
class MultiAxisJointRecord(_JointRecordBase):
    """Describe several degrees of freedom between a link and its parent.

    The axes share the joint frame. The prismatic axes come first and translate the
    child along their directions; then the revolute axes rotate it in order, each about
    its direction in the frame left by the rotations before it. This is how MuJoCo moves
    a body with several joints at one anchor. Revolute axes must be mutually orthogonal
    so that every backend represents the joint exactly.

    The joint-level friction, damping, armature, limits and drive are unused;
    they are set per axis.
    """

    axes: tuple[JointAxisRecord, ...] = ()


JointRecord: TypeAlias = (
    UndefinedJointRecord
    | FixedJointRecord
    | RevoluteJointRecord
    | RevoluteUnwrappedJointRecord
    | PrismaticJointRecord
    | ContinuousJointRecord
    | MultiAxisJointRecord
)


@dataclass(frozen=True, slots=True, kw_only=True)
class MimicJointRecord:
    """Describe a linear mimic relationship between two named joints."""

    joint: str
    mimic: str
    multiplier: float = 1.0
    offset: float = 0.0
