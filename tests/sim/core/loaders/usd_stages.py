# Writes small USD stages with OpenUSD for the USD loader tests. Transforms use double
# precision so expected values can be computed exactly from what is written.

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

Vec = Sequence[float]


def axis_angle(axis: Vec, degrees: float) -> Gf.Quatd:
    """A rotation as a double-precision USD quaternion."""
    half = math.radians(degrees) / 2.0
    norm = math.sqrt(sum(a * a for a in axis))
    s = math.sin(half) / norm
    return Gf.Quatd(math.cos(half), axis[0] * s, axis[1] * s, axis[2] * s)


class StageWriter:
    """A new USD file with a physics scene and a default prim ``/World``."""

    def __init__(
        self,
        path: Path | str,
        *,
        meters_per_unit: float | None = 1.0,
        kilograms_per_unit: float | None = None,
        up: str = "Z",
        world_orient: Gf.Quatd | None = None,
    ) -> None:
        self.path = str(path)
        self.stage = Usd.Stage.CreateNew(self.path)
        UsdGeom.SetStageUpAxis(self.stage, up)
        if meters_per_unit is not None:
            UsdGeom.SetStageMetersPerUnit(self.stage, meters_per_unit)
        if kilograms_per_unit is not None:
            UsdPhysics.SetStageKilogramsPerUnit(self.stage, kilograms_per_unit)
        UsdPhysics.Scene.Define(self.stage, "/physicsScene")
        world = self.xform("/World", orient=world_orient)
        self.stage.SetDefaultPrim(world)

    def save(self) -> str:
        self.stage.GetRootLayer().Save()
        return self.path

    # ------------------------------------------------------------------ #
    # Transforms and bodies
    # ------------------------------------------------------------------ #
    def _ops(
        self,
        xformable: UsdGeom.Xformable,
        translate: Vec | None,
        orient: Gf.Quatd | None,
        scale: Vec | None,
    ) -> None:
        if translate is not None:
            xformable.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(
                Gf.Vec3d(*translate)
            )
        if orient is not None:
            xformable.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(orient)
        if scale is not None:
            xformable.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*scale))

    def xform(
        self,
        path: str,
        *,
        translate: Vec | None = None,
        orient: Gf.Quatd | None = None,
        scale: Vec | None = None,
    ) -> Usd.Prim:
        xform = UsdGeom.Xform.Define(self.stage, path)
        self._ops(xform, translate, orient, scale)
        return xform.GetPrim()

    def body(
        self,
        path: str,
        *,
        translate: Vec | None = None,
        orient: Gf.Quatd | None = None,
        scale: Vec | None = None,
        kinematic: bool = False,
        enabled: bool = True,
        articulation_root: bool = False,
        **mass: Any,
    ) -> Usd.Prim:
        prim = self.xform(path, translate=translate, orient=orient, scale=scale)
        api = UsdPhysics.RigidBodyAPI.Apply(prim)
        if kinematic:
            api.CreateKinematicEnabledAttr(True)
        if not enabled:
            api.CreateRigidBodyEnabledAttr(False)
        if articulation_root:
            UsdPhysics.ArticulationRootAPI.Apply(prim)
        if mass:
            self.mass(prim, **mass)
        return prim

    def mass(
        self,
        prim: Usd.Prim,
        *,
        mass: float | None = None,
        density: float | None = None,
        inertia: Vec | None = None,
        axes: Gf.Quatf | None = None,
        com: Vec | None = None,
    ) -> None:
        api = UsdPhysics.MassAPI.Apply(prim)
        if mass is not None:
            api.CreateMassAttr(mass)
        if density is not None:
            api.CreateDensityAttr(density)
        if inertia is not None:
            api.CreateDiagonalInertiaAttr(Gf.Vec3f(*inertia))
        if axes is not None:
            api.CreatePrincipalAxesAttr(axes)
        if com is not None:
            api.CreateCenterOfMassAttr(Gf.Vec3f(*com))

    # ------------------------------------------------------------------ #
    # Shapes
    # ------------------------------------------------------------------ #
    def _shape(
        self,
        schema: Any,
        path: str,
        collider: bool,
        translate: Vec | None,
        orient: Gf.Quatd | None,
        scale: Vec | None,
    ) -> Any:
        shape = schema.Define(self.stage, path)
        self._ops(shape, translate, orient, scale)
        if collider:
            UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
        return shape

    def cube(
        self,
        path: str,
        size: float = 2.0,
        *,
        collider: bool = True,
        translate: Vec | None = None,
        orient: Gf.Quatd | None = None,
        scale: Vec | None = None,
    ) -> Usd.Prim:
        shape = self._shape(UsdGeom.Cube, path, collider, translate, orient, scale)
        shape.CreateSizeAttr(size)
        return shape.GetPrim()

    def sphere(
        self,
        path: str,
        radius: float = 1.0,
        *,
        collider: bool = True,
        translate: Vec | None = None,
        orient: Gf.Quatd | None = None,
        scale: Vec | None = None,
    ) -> Usd.Prim:
        shape = self._shape(UsdGeom.Sphere, path, collider, translate, orient, scale)
        shape.CreateRadiusAttr(radius)
        return shape.GetPrim()

    def capsule(
        self,
        path: str,
        radius: float,
        height: float,
        axis: str = "Z",
        *,
        collider: bool = True,
        translate: Vec | None = None,
        orient: Gf.Quatd | None = None,
        scale: Vec | None = None,
    ) -> Usd.Prim:
        shape = self._shape(UsdGeom.Capsule, path, collider, translate, orient, scale)
        shape.CreateRadiusAttr(radius)
        shape.CreateHeightAttr(height)
        shape.CreateAxisAttr(axis)
        return shape.GetPrim()

    def cylinder(
        self,
        path: str,
        radius: float,
        height: float,
        axis: str = "Z",
        *,
        collider: bool = True,
        translate: Vec | None = None,
        scale: Vec | None = None,
    ) -> Usd.Prim:
        shape = self._shape(UsdGeom.Cylinder, path, collider, translate, None, scale)
        shape.CreateRadiusAttr(radius)
        shape.CreateHeightAttr(height)
        shape.CreateAxisAttr(axis)
        return shape.GetPrim()

    def cone(
        self,
        path: str,
        radius: float,
        height: float,
        axis: str = "Z",
        *,
        collider: bool = True,
    ) -> Usd.Prim:
        shape = self._shape(UsdGeom.Cone, path, collider, None, None, None)
        shape.CreateRadiusAttr(radius)
        shape.CreateHeightAttr(height)
        shape.CreateAxisAttr(axis)
        return shape.GetPrim()

    def tapered(
        self, schema: Any, path: str, bottom: float, top: float, height: float
    ) -> Usd.Prim:
        """A ``Capsule_1`` or ``Cylinder_1`` along z."""
        shape = self._shape(schema, path, True, None, None, None)
        shape.CreateRadiusBottomAttr(bottom)
        shape.CreateRadiusTopAttr(top)
        shape.CreateHeightAttr(height)
        shape.CreateAxisAttr("Z")
        return shape.GetPrim()

    def plane(
        self,
        path: str,
        width: float,
        length: float,
        axis: str = "Z",
        *,
        collider: bool = True,
    ) -> Usd.Prim:
        shape = self._shape(UsdGeom.Plane, path, collider, None, None, None)
        shape.CreateWidthAttr(width)
        shape.CreateLengthAttr(length)
        shape.CreateAxisAttr(axis)
        return shape.GetPrim()

    def mesh(
        self,
        path: str,
        points: Sequence[Vec],
        counts: Sequence[int],
        indices: Sequence[int],
        *,
        approximation: str | None = None,
        collider: bool = True,
        translate: Vec | None = None,
        scale: Vec | None = None,
    ) -> Usd.Prim:
        mesh = self._shape(UsdGeom.Mesh, path, collider, translate, None, scale)
        mesh.CreatePointsAttr([Gf.Vec3f(*p) for p in points])
        mesh.CreateFaceVertexCountsAttr(list(counts))
        mesh.CreateFaceVertexIndicesAttr(list(indices))
        if approximation is not None:
            api = UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim())
            api.CreateApproximationAttr(approximation)
        return mesh.GetPrim()

    def box_mesh(self, path: str, low: Vec, high: Vec, **kwargs: Any) -> Usd.Prim:
        """An axis-aligned box as a mesh of six quads with outward faces."""
        x0, y0, z0 = low
        x1, y1, z1 = high
        points = [
            (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
            (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1),
        ]  # fmt: skip
        quads = [
            (0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
            (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7),
        ]  # fmt: skip
        return self.mesh(
            path, points, [4] * 6, [i for quad in quads for i in quad], **kwargs
        )

    # ------------------------------------------------------------------ #
    # Joints
    # ------------------------------------------------------------------ #
    def joint(
        self,
        kind: str,
        path: str,
        body0: str | None,
        body1: str | None,
        *,
        axis: str | None = None,
        pos0: Vec = (0.0, 0.0, 0.0),
        rot0: Gf.Quatf | None = None,
        pos1: Vec = (0.0, 0.0, 0.0),
        rot1: Gf.Quatf | None = None,
        lower: float | None = None,
        upper: float | None = None,
    ) -> Usd.Prim:
        """A joint of a UsdPhysics type: Revolute, Prismatic, Fixed, Spherical,
        Distance, or "" for a generic (D6) joint."""
        schema = getattr(UsdPhysics, f"{kind}Joint")
        joint = schema.Define(self.stage, path)
        if body0 is not None:
            joint.CreateBody0Rel().SetTargets([Sdf.Path(body0)])
        if body1 is not None:
            joint.CreateBody1Rel().SetTargets([Sdf.Path(body1)])
        joint.CreateLocalPos0Attr(Gf.Vec3f(*pos0))
        joint.CreateLocalRot0Attr(rot0 if rot0 is not None else Gf.Quatf(1.0))
        joint.CreateLocalPos1Attr(Gf.Vec3f(*pos1))
        joint.CreateLocalRot1Attr(rot1 if rot1 is not None else Gf.Quatf(1.0))
        if axis is not None:
            joint.CreateAxisAttr(axis)
        if lower is not None:
            joint.CreateLowerLimitAttr(lower)
        if upper is not None:
            joint.CreateUpperLimitAttr(upper)
        return joint.GetPrim()

    def limit(self, joint: Usd.Prim, dof: str, lower: float, upper: float) -> None:
        api = UsdPhysics.LimitAPI.Apply(joint, dof)
        api.CreateLowAttr(lower)
        api.CreateHighAttr(upper)

    def drive(
        self,
        joint: Usd.Prim,
        dof: str,
        *,
        stiffness: float = 0.0,
        damping: float = 0.0,
        max_force: float | None = None,
        kind: str | None = None,
    ) -> None:
        api = UsdPhysics.DriveAPI.Apply(joint, dof)
        api.CreateStiffnessAttr(stiffness)
        api.CreateDampingAttr(damping)
        if max_force is not None:
            api.CreateMaxForceAttr(max_force)
        if kind is not None:
            api.CreateTypeAttr(kind)

    # ------------------------------------------------------------------ #
    # Materials and custom attributes
    # ------------------------------------------------------------------ #
    def physics_material(
        self,
        path: str,
        *,
        static_friction: float | None = 0.0,
        dynamic_friction: float = 0.0,
        restitution: float = 0.0,
        density: float | None = None,
    ) -> UsdShade.Material:
        """A physics material; ``static_friction=None`` leaves it unauthored."""
        material = UsdShade.Material.Define(self.stage, path)
        api = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        if static_friction is not None:
            api.CreateStaticFrictionAttr(static_friction)
        api.CreateDynamicFrictionAttr(dynamic_friction)
        api.CreateRestitutionAttr(restitution)
        if density is not None:
            api.CreateDensityAttr(density)
        return material

    def bind_physics(self, prim: Usd.Prim, material: UsdShade.Material) -> None:
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(
            material, UsdShade.Tokens.weakerThanDescendants, "physics"
        )

    def attr(self, prim: Usd.Prim, name: str, value: Any, kind: Any) -> None:
        prim.CreateAttribute(name, kind, custom=True).Set(value)

    def rel(self, prim: Usd.Prim, name: str, target: str) -> None:
        prim.CreateRelationship(name, custom=True).SetTargets([Sdf.Path(target)])

    def api(self, prim: Usd.Prim, schema: str) -> None:
        """Apply an API schema that usd-core does not know, by name."""
        prim.AddAppliedSchema(schema)


DOUBLE = Sdf.ValueTypeNames.Double
FLOAT = Sdf.ValueTypeNames.Float
INT = Sdf.ValueTypeNames.Int
BOOL = Sdf.ValueTypeNames.Bool
TOKEN = Sdf.ValueTypeNames.Token
DOUBLES = Sdf.ValueTypeNames.DoubleArray
