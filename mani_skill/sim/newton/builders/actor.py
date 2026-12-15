# Processes backend-neutral actor shape records into Newton model builders.

from __future__ import annotations

import copy
import math
from typing import TYPE_CHECKING, Any, cast

import newton
import numpy as np
import trimesh
import warp as wp

from mani_skill.sim.core.builders.pose_math import (
    compose_poses,
    quat_from_axis_angle,
    quat_to_matrix,
)
from mani_skill.sim.core.builders.records import (
    DEFAULT_COLLISION_BITS,
    BoxCollisionRecord,
    BoxVisualRecord,
    CapsuleCollisionRecord,
    CapsuleVisualRecord,
    CollisionRecord,
    ConvexMeshCollisionRecord,
    CylinderCollisionRecord,
    CylinderVisualRecord,
    EllipsoidCollisionRecord,
    MassPropertiesRecord,
    MeshVisualRecord,
    MultipleConvexMeshCollisionRecord,
    NonconvexMeshCollisionRecord,
    PhysicalMaterialRecord,
    PlaneCollisionRecord,
    PlaneVisualRecord,
    PoseRecord,
    SphereCollisionRecord,
    SphereVisualRecord,
    VisualMaterialRecord,
)
from mani_skill.sim.newton.builders.mujoco_attributes import register_mujoco_attributes

if TYPE_CHECKING:
    from mani_skill.sim.core.builders.actor import ActorBuilder


def pose_record_to_transform(pose: PoseRecord) -> wp.transform:
    """Convert a backend-neutral pose record into a Warp transform.

    Args:
        pose: Pose record to convert.

    Returns:
        The equivalent Warp transform.
    """
    return wp.transform(pose.position, pose.orientation)


_Z_TO_X = PoseRecord(orientation=quat_from_axis_angle((0.0, 1.0, 0.0), 0.5 * math.pi))
"""Rotation that turns Newton's z-aligned capsules and cylinders onto the record x-axis."""


def x_aligned_transform(pose: PoseRecord) -> wp.transform:
    """Return the Newton transform of a capsule or cylinder record.

    Records align capsules and cylinders with their local x-axis, as SAPIEN does, while
    Newton aligns them with the local z-axis.

    Args:
        pose: Pose record of the capsule or cylinder.

    Returns:
        The transform to pass to Newton's capsule and cylinder shape functions.
    """
    return pose_record_to_transform(compose_poses(pose, _Z_TO_X))


def body_mass_kwargs(properties: MassPropertiesRecord | None) -> dict[str, Any]:
    """Newton body arguments for authored mass, COM and principal-axis inertia."""
    if properties is None:
        return {}
    rotation = quat_to_matrix(properties.cmass_local_pose.orientation)
    tensor = rotation @ np.diag(properties.inertia) @ rotation.T
    return {
        "mass": properties.mass,
        "com": wp.vec3(*properties.cmass_local_pose.position),
        "inertia": wp.mat33(*(float(value) for value in tensor.reshape(-1))),
        "lock_inertia": True,
    }


def _collision_config(
    material: object | None,
    density: float,
) -> newton.ModelBuilder.ShapeConfig:
    """Create an invisible Newton collision configuration.

    Args:
        material: Optional backend-agnostic material record or native Newton shape
            configuration.
        density: Shape density used for mass and inertia computation.

    Returns:
        A shape configuration for collision-only geometry.
    """
    # TODO (stao): fix and refactor how we handle multiple backend shape configs
    if material is None:
        material = PhysicalMaterialRecord()
    if isinstance(material, PhysicalMaterialRecord):
        # MuJoCo has one friction coefficient; the static one decides when a grasped
        # object starts to slip.
        cfg = newton.ModelBuilder.ShapeConfig(
            mu=material.static_friction, restitution=material.restitution
        )
    else:
        cfg = cast(newton.ModelBuilder.ShapeConfig, copy.copy(material))
    cfg.density = density
    cfg.is_visible = False
    return cfg


def _visual_config() -> newton.ModelBuilder.ShapeConfig:
    """Create a visible, non-colliding Newton shape configuration.

    Returns:
        A shape configuration for visual-only geometry.
    """
    return newton.ModelBuilder.ShapeConfig(
        density=0.0,
        collision_group=0,
        has_shape_collision=False,
        has_particle_collision=False,
        is_visible=True,
    )


def _load_trimesh(filename: str) -> tuple[trimesh.Trimesh, np.ndarray[Any, Any]]:
    """Load a mesh file as one triangle mesh in file coordinates, with vertex normals.

    The pieces of a scene file are merged like ``trimesh.load_mesh(force="mesh")`` does,
    but the vertex normals stored in the file are kept. Merging drops them, and trimesh
    then recomputes them from the faces, which replaces the normals the mesh was authored
    with and is slow for detailed meshes such as Panda's visual meshes.

    Args:
        filename: Mesh file to load.

    Returns:
        The merged mesh and its unit vertex normals.
    """
    scene = trimesh.load_scene(filename, process=False)  # pyright: ignore[reportUnknownMemberType]
    pieces: list[trimesh.Trimesh] = []
    normals: list[np.ndarray[Any, Any]] = []
    for node_name in scene.graph.nodes_geometry:
        transform, geometry_name = scene.graph[node_name]
        geometry = scene.geometry[geometry_name]  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
        if not isinstance(geometry, trimesh.Trimesh):
            continue
        matrix = np.asarray(transform, dtype=np.float64)[:3, :3]
        # Normals transform with the inverse transpose of the linear part.
        piece_normals = np.asarray(
            geometry.vertex_normals, dtype=np.float64
        ) @ np.linalg.inv(matrix)
        piece_normals /= np.maximum(
            np.linalg.norm(piece_normals, axis=1, keepdims=True), 1e-12
        )
        piece = geometry.copy()  # pyright: ignore[reportUnknownMemberType]
        piece.apply_transform(transform)  # pyright: ignore[reportUnknownMemberType]
        pieces.append(piece)
        normals.append(piece_normals)
    if not pieces:
        raise ValueError(f"{filename} contains no triangle mesh")
    mesh = (
        pieces[0]
        if len(pieces) == 1
        else cast(trimesh.Trimesh, trimesh.util.concatenate(pieces))  # pyright: ignore[reportUnknownMemberType]
    )
    return mesh, np.concatenate(normals)


def _load_mesh(filename: str, *, compute_inertia: bool = True) -> newton.Mesh:
    """Load one triangle mesh and its visual material as Newton geometry.

    Args:
        filename: Mesh file to load.
        compute_inertia: Whether Newton should compute mesh inertia.

    Returns:
        Newton mesh geometry.
    """
    mesh, vertex_normals = _load_trimesh(filename)
    visual = mesh.visual
    material = getattr(visual, "material", None)

    uvs = getattr(visual, "uv", None)
    texture = None
    color = None
    roughness = None
    metallic = None
    if material is not None:
        texture = getattr(material, "baseColorTexture", None)
        if texture is None:
            texture = getattr(material, "image", None)

        base_color = getattr(material, "baseColorFactor", None)
        if base_color is None:
            base_color = getattr(material, "diffuse", None)
        if base_color is not None:
            color_array = np.asarray(base_color, dtype=np.float32).reshape(-1)
            if len(color_array) >= 3:
                color_array = color_array[:3]
                if np.max(color_array) > 1.0:
                    color_array /= 255.0
                color = (
                    float(color_array[0]),
                    float(color_array[1]),
                    float(color_array[2]),
                )

        roughness_factor = getattr(material, "roughnessFactor", None)
        if roughness_factor is not None:
            roughness = float(roughness_factor)
        metallic_factor = getattr(material, "metallicFactor", None)
        if metallic_factor is not None:
            metallic = float(metallic_factor)

    # Textures are multiplied by the mesh color in Newton. Use white when the
    # source material does not specify a base-color factor to avoid palette tinting.
    if texture is not None and color is None:
        color = (1.0, 1.0, 1.0)

    return newton.Mesh(
        np.asarray(mesh.vertices, dtype=np.float32),
        np.asarray(mesh.faces, dtype=np.int32).reshape(-1),
        normals=np.asarray(vertex_normals, dtype=np.float32),
        uvs=None if uvs is None else np.asarray(uvs, dtype=np.float32),
        compute_inertia=compute_inertia,
        color=color,
        roughness=roughness,
        metallic=metallic,
        texture=None if texture is None else np.asarray(texture),
    )


def _record_mesh(
    record: ConvexMeshCollisionRecord | NonconvexMeshCollisionRecord | MeshVisualRecord,
    *,
    compute_inertia: bool = True,
) -> newton.Mesh:
    """Return the Newton geometry of a mesh record, from its file or its inline data."""
    if record.mesh is None:
        return _load_mesh(record.filename, compute_inertia=compute_inertia)
    return newton.Mesh(
        np.asarray(record.mesh.vertices, dtype=np.float32),
        np.asarray(record.mesh.faces, dtype=np.int32).reshape(-1),
        compute_inertia=compute_inertia,
    )


def _load_mesh_pieces(filename: str) -> list[trimesh.Trimesh]:
    """Load each transformed geometry in a mesh file as a separate piece.

    Args:
        filename: Mesh file to load.

    Returns:
        The file's triangle-mesh geometries in scene coordinates.
    """
    scene = trimesh.load_scene(filename, process=False)  # pyright: ignore[reportUnknownMemberType]
    pieces: list[trimesh.Trimesh] = []
    for node_name in scene.graph.nodes_geometry:
        transform, geometry_name = scene.graph[node_name]
        piece = scene.geometry[geometry_name].copy()  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
        piece.apply_transform(transform)  # pyright: ignore[reportUnknownMemberType]
        pieces.append(piece)  # pyright: ignore[reportUnknownArgumentType]
    return pieces


SOLREF_MODE_RAW = 1
"""SolverMuJoCo's ``mujoco:solref_mode`` that forwards a solref verbatim. Newton keeps
it in a private module; a test checks the value."""

SHAPE_CONFIG_PARAMS = {
    "mujoco:margin": "margin",
    "mujoco:gap": "gap",
    "mujoco:friction_torsional": "mu_torsional",
    "mujoco:friction_rolling": "mu_rolling",
}
"""MuJoCo geom settings that are Newton shape settings, by engine parameter key."""

SHAPE_ATTRIBUTE_PARAMS = {
    "mujoco:condim": "mujoco:condim",
    "mujoco:priority": "mujoco:geom_priority",
    "mujoco:solmix": "mujoco:geom_solmix",
    "mujoco:solref": "mujoco:solref",
    "mujoco:solimp": "mujoco:geom_solimp",
}
"""MuJoCo geom settings that are SolverMuJoCo custom attributes, by engine parameter
key."""


def _shape_engine_params(
    model_builder: newton.ModelBuilder,
    cfg: newton.ModelBuilder.ShapeConfig,
    record: CollisionRecord,
) -> dict[str, Any] | None:
    """Apply the ``mujoco:`` engine parameters of a collision record.

    Settings Newton keeps per shape go into ``cfg``; the others are returned as
    SolverMuJoCo custom attributes, registered on ``model_builder`` when first needed.
    A raw ``solref`` is forwarded verbatim, as Newton's MJCF importer does.

    Raises:
        ValueError: On an unknown ``mujoco:`` key or a malformed value.
    """
    params = {
        key: value
        for key, value in record.engine_params.items()
        if key.startswith("mujoco:")
    }
    if not params:
        return None
    unknown = set(params) - set(SHAPE_CONFIG_PARAMS) - set(SHAPE_ATTRIBUTE_PARAMS)
    if unknown:
        raise ValueError(
            f"collision {record.name!r} has unknown MuJoCo parameters {sorted(unknown)}; "
            f"supported: {sorted(SHAPE_CONFIG_PARAMS) + sorted(SHAPE_ATTRIBUTE_PARAMS)}"
        )
    for key, name in SHAPE_CONFIG_PARAMS.items():
        if key in params:
            setattr(cfg, name, engine_param_number(key, params[key]))
    attributes: dict[str, Any] = {}
    if "mujoco:priority" in params:
        priority = params["mujoco:priority"]
        if isinstance(priority, bool) or not isinstance(priority, int):
            raise ValueError(f"mujoco:priority must be an integer, not {priority!r}")
        attributes["mujoco:geom_priority"] = priority
    if "mujoco:solmix" in params:
        attributes["mujoco:geom_solmix"] = engine_param_number(
            "mujoco:solmix", params["mujoco:solmix"]
        )
    if "mujoco:condim" in params:
        condim = params["mujoco:condim"]
        if isinstance(condim, bool) or condim not in (1, 3, 4, 6):
            raise ValueError(f"mujoco:condim must be 1, 3, 4 or 6, not {condim!r}")
        attributes["mujoco:condim"] = condim
    if "mujoco:solref" in params:
        attributes["mujoco:solref"] = engine_param_vector(
            "mujoco:solref", params["mujoco:solref"], 2
        )
        attributes["mujoco:solref_mode"] = SOLREF_MODE_RAW
    if "mujoco:solimp" in params:
        attributes["mujoco:geom_solimp"] = engine_param_vector(
            "mujoco:solimp", params["mujoco:solimp"], 5
        )
    if attributes and "mujoco:condim" not in model_builder.custom_attributes:
        register_mujoco_attributes(model_builder)
    return attributes or None


def engine_param_number(key: str, value: object) -> float:
    """Return a non-negative MuJoCo parameter."""
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0.0
    ):
        raise ValueError(f"{key} must be a finite non-negative number, not {value!r}")
    return float(value)


def engine_param_vector(key: str, value: object, size: int) -> tuple[float, ...]:
    """Return a MuJoCo parameter vector of ``size`` floats."""
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        raise ValueError(f"{key} must be {size} numbers, not {value!r}") from None
    if array.shape != (size,) or not np.isfinite(array).all():
        raise ValueError(f"{key} must be {size} finite numbers, not {value!r}")
    return tuple(float(item) for item in array)


def add_collision_records(
    model_builder: newton.ModelBuilder,
    body_index: int,
    builder: ActorBuilder,
) -> dict[int, tuple[int, int]]:
    """Add every collision record to a Newton body.

    Args:
        model_builder: Newton scene model builder to update.
        body_index: Parent Newton body index.
        builder: Backend-neutral actor description.

    Returns:
        Collision type and affinity of every added shape whose masks are not the
        default, by shape index in ``model_builder``. The scene turns them into
        collision filter pairs once every shape is known.
    """
    collision_bits: dict[int, tuple[int, int]] = {}
    for record in builder.collision_records:
        density = getattr(record, "density", 0.0)
        cfg = _collision_config(record.material, density)
        custom_attributes = _shape_engine_params(model_builder, cfg, record)
        bits = (record.collision_type, record.collision_affinity)
        if bits == (0, 0):
            cfg.has_shape_collision = False
        first_shape = model_builder.shape_count
        xform = pose_record_to_transform(record.pose)

        if isinstance(record, PlaneCollisionRecord):
            model_builder.add_shape_plane(
                body=body_index,
                xform=xform,
                width=0.0,
                length=0.0,
                cfg=cfg,
                label=record.name or None,
                custom_attributes=custom_attributes,
            )
        elif isinstance(record, BoxCollisionRecord):
            model_builder.add_shape_box(
                body_index,
                xform=xform,
                hx=record.half_size[0],
                hy=record.half_size[1],
                hz=record.half_size[2],
                cfg=cfg,
                label=record.name or None,
                custom_attributes=custom_attributes,
            )
        elif isinstance(record, CapsuleCollisionRecord):
            model_builder.add_shape_capsule(
                body_index,
                xform=x_aligned_transform(record.pose),
                radius=record.radius,
                half_height=record.half_length,
                cfg=cfg,
                label=record.name or None,
                custom_attributes=custom_attributes,
            )
        elif isinstance(record, CylinderCollisionRecord):
            model_builder.add_shape_cylinder(
                body_index,
                xform=x_aligned_transform(record.pose),
                radius=record.radius,
                half_height=record.half_length,
                cfg=cfg,
                label=record.name or None,
                custom_attributes=custom_attributes,
            )
        elif isinstance(record, SphereCollisionRecord):
            model_builder.add_shape_sphere(
                body_index,
                xform=xform,
                radius=record.radius,
                cfg=cfg,
                label=record.name or None,
                custom_attributes=custom_attributes,
            )
        elif isinstance(record, EllipsoidCollisionRecord):
            model_builder.add_shape_ellipsoid(
                body_index,
                xform=xform,
                rx=record.radii[0],
                ry=record.radii[1],
                rz=record.radii[2],
                cfg=cfg,
                label=record.name or None,
                custom_attributes=custom_attributes,
            )
        elif isinstance(record, ConvexMeshCollisionRecord):
            model_builder.add_shape_convex_hull(
                body_index,
                xform=xform,
                mesh=_record_mesh(record),
                scale=record.scale,
                cfg=cfg,
                label=record.name or None,
                custom_attributes=custom_attributes,
            )
        elif isinstance(record, MultipleConvexMeshCollisionRecord):
            pieces = _load_mesh_pieces(record.filename)
            if record.decomposition == "coacd":
                raise NotImplementedError(
                    "COACD decomposition is not supported yet for newton"
                )
            if isinstance(pieces, trimesh.Trimesh):
                pieces = [pieces]
            for piece_index, piece in enumerate(pieces):
                geometry = newton.Mesh(
                    np.asarray(piece.vertices, dtype=np.float32),
                    np.asarray(piece.faces, dtype=np.int32).reshape(-1),
                )
                model_builder.add_shape_convex_hull(
                    body_index,
                    xform=xform,
                    mesh=geometry,
                    scale=record.scale,
                    cfg=copy.copy(cfg),
                    label=(f"{record.name}_{piece_index}" if record.name else None),
                    custom_attributes=custom_attributes,
                )
        elif isinstance(record, NonconvexMeshCollisionRecord):  # pyright: ignore[reportUnnecessaryIsInstance]
            model_builder.add_shape_mesh(
                body_index,
                xform=xform,
                mesh=_record_mesh(record),
                scale=record.scale,
                cfg=cfg,
                label=record.name or None,
                custom_attributes=custom_attributes,
            )
        if bits != DEFAULT_COLLISION_BITS:
            for shape in range(first_shape, model_builder.shape_count):
                collision_bits[shape] = bits
    return collision_bits


def add_visual_records(
    model_builder: newton.ModelBuilder,
    body_index: int,
    builder: ActorBuilder,
) -> None:
    """Add every visual record to a Newton body.

    Args:
        model_builder: Newton scene model builder to update.
        body_index: Parent Newton body index.
        builder: Backend-neutral actor description.
    """
    for record in builder.visual_records:
        cfg = _visual_config()
        xform = pose_record_to_transform(record.pose)
        # Without a colour, Newton uses a mesh file's own colour, then its palette.
        color = (
            record.material.base_color[:3]
            if isinstance(record.material, VisualMaterialRecord)
            else None
        )

        if isinstance(record, PlaneVisualRecord):
            model_builder.add_shape_plane(
                body=body_index,
                xform=xform,
                width=record.width,
                length=record.length,
                cfg=cfg,
                color=color,
                label=record.name or None,
            )
        elif isinstance(record, BoxVisualRecord):
            model_builder.add_shape_box(
                body_index,
                xform=xform,
                hx=record.half_size[0],
                hy=record.half_size[1],
                hz=record.half_size[2],
                cfg=cfg,
                color=color,
                label=record.name or None,
            )
        elif isinstance(record, CapsuleVisualRecord):
            model_builder.add_shape_capsule(
                body_index,
                xform=x_aligned_transform(record.pose),
                radius=record.radius,
                half_height=record.half_length,
                cfg=cfg,
                color=color,
                label=record.name or None,
            )
        elif isinstance(record, CylinderVisualRecord):
            model_builder.add_shape_cylinder(
                body_index,
                xform=x_aligned_transform(record.pose),
                radius=record.radius,
                half_height=record.half_length,
                cfg=cfg,
                color=color,
                label=record.name or None,
            )
        elif isinstance(record, SphereVisualRecord):
            model_builder.add_shape_sphere(
                body_index,
                xform=xform,
                radius=record.radius,
                cfg=cfg,
                color=color,
                label=record.name or None,
            )
        elif isinstance(record, MeshVisualRecord):  # pyright: ignore[reportUnnecessaryIsInstance]
            model_builder.add_shape_mesh(
                body_index,
                xform=xform,
                mesh=_record_mesh(record, compute_inertia=False),
                scale=record.scale,
                cfg=cfg,
                color=color,
                label=record.name or None,
            )
