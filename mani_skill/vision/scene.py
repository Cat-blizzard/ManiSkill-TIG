"""Separate the renderable scene and committed pose stream from the physics backend."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Generic, Literal, Protocol, Self, TypeVar

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    import warp as wp

Vec3 = tuple[float, float, float]
Kind = Literal["box", "sphere", "capsule", "cylinder", "plane", "mesh"]


@dataclass(frozen=True, slots=True)
class ColorOverride:
    """Replace the display colour of one untextured rigid instance at bind time.

    Use the exact world number, including -1 for shared geometry. Repeated
    visuals with the same name in that world are one instance.
    """

    world: int
    name: str
    color: Vec3

    def __post_init__(self) -> None:
        """Validate the key and sRGB components independently of the scene."""
        if type(self.world) is not int or self.world < -1 or not self.name:
            raise ValueError("expected a world and non-empty instance name")
        _check_color(self.color)


@dataclass(frozen=True, slots=True)
class Appearance:
    """Renderer-only sRGB textures, directional illumination and shadows."""

    textures: bool = True
    shadows: bool = False
    light_direction: tuple[float, float, float] | None = None
    light_color: tuple[float, float, float] | None = None
    colors: tuple[ColorOverride, ...] = ()

    def __post_init__(self) -> None:
        """Reject nonfinite light settings before launching a rendering kernel."""
        for vector in (self.light_direction, self.light_color):
            if vector is not None and (
                len(vector) != 3 or not np.isfinite(vector).all()
            ):
                raise ValueError("light vectors require three finite values")
        if (
            self.light_direction is not None
            and np.linalg.norm(self.light_direction) < 1e-9
        ):
            raise ValueError("zero light direction")
        if self.light_direction is not None:
            norm = math.hypot(*self.light_direction)
            unit = tuple(float(x) / norm for x in self.light_direction)
            object.__setattr__(self, "light_direction", unit)
        if self.light_color is not None and min(self.light_color) < 0:
            raise ValueError("light radiance must be nonnegative")
        if len({(c.world, c.name) for c in self.colors}) != len(self.colors):
            raise ValueError("duplicate instance colour override")

    def apply(self, scene: Scene) -> Scene:
        """Vary albedo without touching physics, mesh storage, pose rows or identity."""
        if not self.colors:
            return scene
        overrides = {(c.world, c.name): c.color for c in self.colors}
        missing = set(overrides)
        visuals: list[Visual] = []
        for item in scene.visuals:
            key = (item.world, item.name)
            if key in overrides:
                if (
                    self.textures
                    and item.mesh is not None
                    and item.mesh.texture is not None
                ):
                    raise ValueError("disable textures to override a textured instance")
                item = replace(item, color=overrides[key])
                missing.discard(key)
            visuals.append(item)
        if missing:
            raise ValueError(f"unknown visual instances {sorted(missing)}")
        return replace(scene, visuals=tuple(visuals))


def host_poses(buffer: Any) -> NDArray[np.float64]:
    """Convert a packed xyzw pose stream to double-precision homogeneous matrices."""
    from scipy.spatial import transform  # pyright: ignore[reportMissingTypeStubs]

    rows = np.asarray(buffer.numpy(), np.float64)
    result = np.broadcast_to(np.eye(4), (len(rows), 4, 4)).copy()
    if len(rows):
        result[:, :3, :3] = transform.Rotation.from_quat(rows[:, 3:]).as_matrix()
        result[:, :3, 3] = rows[:, :3]
    return result


def _freeze(value: Any, dtype: Any = None) -> NDArray[Any]:
    """Own a contiguous, immutable geometry buffer without changing caller flags."""
    array = np.array(value, dtype=dtype, copy=True, order="C")
    array.setflags(write=False)
    return array


def _check_color(value: Vec3) -> None:
    """Validate normalized display colour before passing it to a renderer."""
    if len(value) != 3 or not all(0.0 <= v <= 1.0 for v in value):
        raise ValueError("expected three sRGB components in [0, 1]")


@dataclass(frozen=True, slots=True, eq=False)
class Mesh:
    """Shared object-space triangles and optional appearance. Treat arrays as read-only."""

    vertices: NDArray[np.float32]
    indices: NDArray[np.int32]
    normals: NDArray[np.float32] | None = None
    uvs: NDArray[np.float32] | None = None
    texture: str | NDArray[Any] | None = None
    texture_transform: NDArray[np.float32] | None = None

    def __post_init__(self) -> None:
        """Validate vertex attributes and index bounds before any device upload."""
        vertices = _freeze(self.vertices, np.float32)
        if (
            vertices.ndim != 2
            or vertices.shape[1] != 3
            or not len(vertices)
            or not np.isfinite(vertices).all()
        ):
            raise ValueError("expected finite mesh vertices of shape (N, 3)")
        faces = np.asarray(self.indices)
        if (
            faces.ndim not in (1, 2)
            or (faces.ndim == 2 and faces.shape[1] != 3)
            or not faces.size
            or faces.size % 3
            or faces.dtype.kind not in "iu"
            or faces.min() < 0
            or faces.max() >= len(vertices)
        ):
            raise ValueError("invalid local mesh triangle indices")
        object.__setattr__(self, "vertices", vertices)
        object.__setattr__(self, "indices", _freeze(faces.reshape(-1), np.int32))
        for key, value, shape in (
            ("normals", self.normals, vertices.shape),
            ("uvs", self.uvs, (len(vertices), 2)),
            ("texture_transform", self.texture_transform, (2, 3)),
        ):
            if value is not None:
                data = _freeze(value, np.float32)
                if data.shape != shape or not np.isfinite(data).all():
                    raise ValueError(f"expected finite {key} of shape {shape}")
                object.__setattr__(self, key, data)
        if self.texture is not None and not isinstance(self.texture, str):
            object.__setattr__(self, "texture", _freeze(self.texture))


@dataclass(frozen=True, slots=True)
class Body:
    """Name and world of a row in the packed rigid transform array."""

    world: int
    name: str


@dataclass(frozen=True, slots=True)
class PartOrigin:
    """Source correspondence within an owner. Filename is local join data only."""

    instance: str
    link: str | None
    part: int
    name: str | None = None
    filename: str | None = None

    def __post_init__(self) -> None:
        """Require a scoped part even when its source carries no authored name."""
        if (
            not self.instance
            or self.link == ""
            or type(self.part) is not int
            or self.part < 0
        ):
            raise ValueError("invalid visual part identity")


@dataclass(frozen=True, slots=True)
class Visual:
    """One visible primitive with a local pose row and optional rigid parent.

    World -1 is shared. Parent -1 means the pose is already in world space.
    Scale is half-extents for boxes, radius and half-length for z-axis round
    solids, width and length for planes (zero means infinite), or mesh scale.
    Colour is sRGB. Multiple shapes may belong to one named instance.
    """

    world: int
    name: str
    kind: Kind
    scale: Vec3
    color: Vec3
    pose_index: int
    parent: int = -1
    mesh: Mesh | None = None
    origin: PartOrigin | None = None

    def __post_init__(self) -> None:
        """Reject invalid shapes without imposing equal topology across worlds."""
        _check_color(self.color)
        if len(self.scale) != 3 or not all(map(math.isfinite, self.scale)):
            raise ValueError("expected a finite three-component shape scale")
        x, y, z = self.scale
        valid = {
            "box": min(x, y, z) > 0,
            "sphere": x > 0,
            "capsule": x > 0 and y >= 0,
            "cylinder": x > 0 and y > 0,
            "plane": x >= 0 and y >= 0,
            "mesh": all(v != 0 for v in self.scale),
        }
        if not valid.get(self.kind, False):
            raise ValueError(f"invalid geometry or scale for {self.kind!r}")
        if (self.kind == "mesh") != (self.mesh is not None):
            raise ValueError("only mesh visuals require triangle data")


@dataclass(frozen=True, slots=True, eq=False)
class Surface:
    """Immutable display topology, independent of particle, tet and rigid solver state."""

    world: int
    name: str
    rest: NDArray[np.float32]
    faces: NDArray[np.int32]
    color: Vec3

    def __post_init__(self) -> None:
        """Require finite rest coordinates and nondegenerate local triangles."""
        _check_color(self.color)
        points = np.array(self.rest, np.float32, copy=True)
        faces = np.array(self.faces, copy=True)
        if (
            points.ndim != 2
            or points.shape[1] != 3
            or not np.isfinite(points).all()
            or faces.ndim != 2
            or faces.shape[1] != 3
            or not len(faces)
            or faces.dtype.kind not in "iu"
            or faces.min() < 0
            or faces.max() >= len(points)
        ):
            raise ValueError("invalid surface vertices or local triangle indices")
        faces = faces.astype(np.int32)
        a, b, c = points[faces].transpose(1, 0, 2)
        if np.any(np.linalg.norm(np.cross(b - a, c - a), axis=-1) <= 1e-12):
            raise ValueError("degenerate rest triangle")
        points.setflags(write=False)
        faces.setflags(write=False)
        object.__setattr__(self, "rest", points)
        object.__setattr__(self, "faces", faces)


@dataclass(frozen=True, slots=True, eq=False)
class Scene:
    """Immutable topology and identity of one compiled scene, including ragged worlds."""

    worlds: int
    bodies: tuple[Body, ...]
    visuals: tuple[Visual, ...]
    pose_count: int
    surfaces: tuple[Surface, ...] = ()
    reserved_labels: tuple[tuple[str, int], ...] = ()

    def __post_init__(self) -> None:
        """Reject invalid packed references before a device kernel sees them."""
        if (
            type(self.worlds) is not int
            or self.worlds < 1
            or type(self.pose_count) is not int
            or self.pose_count < 0
        ):
            raise ValueError("invalid world or pose count")
        reserved = dict(self.reserved_labels)
        if (
            len(reserved) != len(self.reserved_labels)
            or len(set(reserved.values())) != len(reserved)
            or any(
                not name or type(value) is not int or not 0 < value < 2**31
                for name, value in self.reserved_labels
            )
        ):
            raise ValueError("expected unique positive int32 label reservations")
        previous = -1
        for surface in self.surfaces:
            if not previous < surface.world < self.worlds or not surface.name:
                raise ValueError(
                    "use at most one named surface per world in world order"
                )
            previous = surface.world
        for body in self.bodies:
            if not 0 <= body.world < self.worlds or not body.name:
                raise ValueError("invalid body world or name")
        for item in self.visuals:
            if not -1 <= item.world < self.worlds or not item.name:
                raise ValueError("invalid visual world or name")
            if not 0 <= item.pose_index < self.pose_count:
                raise ValueError("invalid visual pose index")
            if not -1 <= item.parent < len(self.bodies):
                raise ValueError("invalid visual parent")
            if item.parent >= 0 and self.bodies[item.parent].world != item.world:
                raise ValueError("a visual cannot follow a body in a different world")

    @property
    def labels(self) -> dict[str, int]:
        """Map instance names to positive IDs shared across replicas. Zero is background."""
        names = {v.name for v in self.visuals} | {v.name for v in self.surfaces}
        table = dict(self.reserved_labels)
        next_id = max(table.values(), default=0) + 1
        for name in sorted(names - table.keys()):
            if next_id >= 2**31:
                raise ValueError("instance label overflow")
            table[name] = next_id
            next_id += 1
        return {name: table[name] for name in sorted(names)}

    def mounts(self, name: str | None) -> NDArray[np.int32]:
        """Find one parent row per world or return -1 for a fixed camera."""
        rows = np.full(self.worlds, -1, dtype=np.int32)
        if name is not None:
            for i, body in enumerate(self.bodies):
                if body.name == name:
                    if rows[body.world] != -1:
                        raise ValueError(
                            f"ambiguous mount {name!r} in world {body.world}"
                        )
                    rows[body.world] = i
            if (rows < 0).any():
                raise ValueError(f"mount {name!r} must exist once in every world")
        return rows


@dataclass(frozen=True, slots=True, eq=False)
class SceneFrame:
    """Borrowed xyzw pose buffers valid until the next physics or scene mutation.

    Shape poses include world-attached statics. Read the current arrays on
    every sample, including when a reset does not advance simulation time.
    """

    scene: Scene
    body_poses: wp.array[wp.transformf]
    shape_poses: wp.array[wp.transformf]
    time: float
    vertices: wp.array[wp.vec3f] | None = None
    """Packed world coordinates in surface order, required whenever surfaces exist."""

    def __post_init__(self) -> None:
        """Check device and size before using the frame's packed indices."""
        import warp as wp

        # Warp stubs omit the device and dimensions of runtime arrays.
        bodies: Any = self.body_poses
        shapes: Any = self.shape_poses
        vertices: Any = self.vertices
        if not math.isfinite(self.time):
            raise ValueError("expected finite simulation time")
        if not all(isinstance(value, wp.array) for value in (bodies, shapes)):
            raise ValueError("expected Warp arrays for the pose stream")
        if self.scene.surfaces:
            count = sum(len(surface.rest) for surface in self.scene.surfaces)
            if (
                not isinstance(self.vertices, wp.array)
                or vertices.shape != (count,)
                or vertices.dtype != wp.vec3f
                or vertices.device != bodies.device
            ):
                raise ValueError(
                    "expected packed world-space surface vertices on the pose device"
                )
        elif vertices is not None:
            raise ValueError("surface vertices need matching topology")
        if (
            bodies.shape != (len(self.scene.bodies),)
            or shapes.shape != (self.scene.pose_count,)
            or self.body_poses.dtype != wp.transformf
            or self.shape_poses.dtype != wp.transformf
            or bodies.device != shapes.device
        ):
            raise ValueError(
                "expected matching packed transform arrays on one source device"
            )


class SceneSource(Protocol):
    """A binding to one compiled scene. The source retains all physics ownership."""

    @property
    def scene(self) -> Scene:
        """Return the topology used by every frame from this binding."""
        ...

    def read(self) -> SceneFrame:
        """Borrow the current committed state, without stepping."""
        ...


T_co = TypeVar("T_co", covariant=True)
T = TypeVar("T")


class Sensor(Protocol[T_co]):
    """Synchronous pull interface shared by cameras and future snapshot sensors."""

    def capture(self, frame: SceneFrame) -> T_co:
        """Evaluate the sensor against a single committed scene state."""
        ...

    def close(self) -> None:
        """Release device resources without closing the scene."""
        ...


class SensorSuite(Generic[T]):
    """Sample named sensors at one boundary. The suite owns the sensors only."""

    def __init__(self, source: SceneSource, sensors: Mapping[str, Sensor[T]]) -> None:
        """Take ownership of distinct sensors after validation."""
        if (
            not sensors
            or not all(sensors)
            or len(set(map(id, sensors.values()))) != len(sensors)
        ):
            raise ValueError("use distinct sensors with non-empty names")
        self.source = source
        self.sensors = MappingProxyType(dict(sensors))
        self._closed = False

    def capture(self) -> dict[str, T]:
        """Read the source once so all sensors see the same state."""
        if self._closed:
            raise RuntimeError("sensor suite is closed")
        frame = self.source.read()
        return {name: sensor.capture(frame) for name, sensor in self.sensors.items()}

    def close(self) -> None:
        """Close all sensors once, including when one of the close methods fails."""
        if self._closed:
            return
        self._closed = True
        failures: list[Exception] = []
        for sensor in reversed(tuple(self.sensors.values())):
            try:
                sensor.close()
            except Exception as error:
                failures.append(error)
        if failures:
            raise ExceptionGroup("failed to close sensors", failures)

    def __enter__(self) -> Self:
        """Enter the resource scope."""
        if self._closed:
            raise RuntimeError("sensor suite is closed")
        return self

    def __exit__(self, *exc: object) -> None:
        """Release the suite at scope exit."""
        self.close()
