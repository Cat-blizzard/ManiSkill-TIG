"""Layer 1: the model MS4 compiles, against the one ManiSkill 3 builds in PhysX.

Each scene of ``benchmarks/scenes/shapes.py`` is built on both sides, and so is a scene
of ManiSkill 3's four MJCF models, each read by its own side's MJCF loader. Every body, shape
and joint is brought to the world frame at the initial configuration and compared with
the tolerances of ``benchmarks/tolerances.py``. Values that differ by design are pinned
in ``KNOWN_DIFFERENCES``: they are reported with their reason, and
``tests/parity/test_compile_parity.py`` checks they still have exactly those values.
"""

from __future__ import annotations

import itertools
import json
import math
import re
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from benchmarks.common.ms3 import ms3_result
from benchmarks.common.run_info import REPO
from benchmarks.scenes import shapes
from benchmarks.scenes.env import MjcfSpec, ParityEnv, SceneSpec
from benchmarks.tolerances import COMPILE

if TYPE_CHECKING:
    from benchmarks.report import Context, Section

Array = np.ndarray[Any, Any]

INFINITE = 1e30
"""Limits and force limits at or above this are treated as unbounded on both sides."""

NEWTON_JOINT_TYPES = {0: "prismatic", 1: "revolute", 3: "fixed", 4: "free", 6: "d6"}
NEWTON_SHAPE_TYPES = {
    1: "plane",
    3: "sphere",
    4: "capsule",
    6: "cylinder",
    7: "box",
    8: "mesh",
    10: "convex",
}
PHYSX_SHAPE_TYPES = {
    "plane": "plane",
    "box": "box",
    "sphere": "sphere",
    "capsule": "capsule",
    "cylinder": "cylinder",
    "convexmesh": "convex",
    "trianglemesh": "mesh",
}
PHYSX_JOINT_TYPES = {
    "prismatic": "prismatic",
    "revolute": "revolute",
    "revolute_unwrapped": "revolute",
    "fixed": "fixed",
    "free": "free",
    "undefined": "free",
}


def _directions() -> Array:
    """The 26 directions of the support function: every nonzero vector of {-1,0,1}^3."""
    dirs = [d for d in itertools.product((-1, 0, 1), repeat=3) if any(d)]
    a = np.array(dirs, dtype=np.float64)
    return a / np.linalg.norm(a, axis=1, keepdims=True)


DIRECTIONS = _directions()


# ---------------------------------------------------------------------------------- #
# A model in the world frame, the same for both sides
# ---------------------------------------------------------------------------------- #
@dataclass
class Shape:
    kind: str
    center: Array
    rotation: Array
    """World rotation of the shape frame (3x3). Capsules and cylinders are compared by
    their axis end points instead, so the x-axis (SAPIEN) and z-axis (Newton) frames do
    not matter."""
    size: dict[str, float]
    mu: float
    """MS4's friction coefficient, or ManiSkill 3's static friction."""
    restitution: float
    axis: Array | None = None
    """World direction of a capsule's or cylinder's axis."""
    vertices: Array | None = None
    """Convex vertices in the shape frame, scale applied."""


@dataclass
class Body:
    position: Array
    rotation: Array
    dynamic: bool
    mass: float = 0.0
    com: Array = field(default_factory=lambda: np.zeros(3))
    inertia: Array = field(default_factory=lambda: np.zeros((3, 3)))
    """Inertia tensor about the centre of mass, world frame."""
    linear_damping: float = 0.0
    angular_damping: float = 0.0
    gravity: bool = True
    shapes: list[Shape] = field(default_factory=lambda: list[Shape]())
    exact: tuple[Array, Array] | None = None
    """MS4 side, articulation links: the pose forward kinematics gives in float64 from
    the model's (float32) joint frames, axes and coordinates."""


@dataclass
class Joint:
    kind: str
    anchor: Array
    axis: Array | None
    limits: Array | None
    friction: float = 0.0
    damping: float = 0.0
    """Total velocity damping against a zero velocity target: MS4's passive damping plus
    drive damping; PhysX's drive damping (SAPIEN puts the URDF damping there)."""
    passive_damping: float = 0.0
    armature: float = 0.0
    stiffness: float = 0.0
    force_limit: float = math.inf
    exact: tuple[Array, Array | None] | None = None
    """MS4 side: anchor and axis from float64 forward kinematics of the parent."""


@dataclass
class Model:
    bodies: dict[str, Body] = field(default_factory=lambda: dict[str, Body]())
    joints: dict[str, Joint] = field(default_factory=lambda: dict[str, Joint]())


def quat_xyzw_matrix(q: Iterable[float]) -> Array:
    """Rotation matrix of an xyzw quaternion (normalized here)."""
    x, y, z, w = (float(v) for v in q)
    n = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def rotation_angle(a: Array, b: Array) -> float:
    """Angle of the rotation between two rotation matrices, accurate near zero."""
    r = a.T @ b
    s = 0.5 * np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    c = 0.5 * (np.trace(r) - 1.0)
    return float(math.atan2(float(np.linalg.norm(s)), c))


def vector_angle(a: Array, b: Array) -> float:
    """Angle between two vectors, accurate near zero."""
    return float(math.atan2(float(np.linalg.norm(np.cross(a, b))), float(np.dot(a, b))))


def _transform(t: Iterable[float]) -> tuple[Array, Array]:
    """Position and rotation of a Newton transform ``(px, py, pz, qx, qy, qz, qw)``."""
    v = [float(x) for x in t]
    return np.array(v[:3]), quat_xyzw_matrix(v[3:])


def _compose(a: tuple[Array, Array], b: tuple[Array, Array]) -> tuple[Array, Array]:
    return a[0] + a[1] @ b[0], a[1] @ b[1]


def _unit(v: Array) -> Array:
    return np.asarray(v, dtype=np.float64) / float(np.linalg.norm(v))


def _axis_angle(axis: Array, angle: float) -> Array:
    """Rotation matrix of a rotation about an axis (Rodrigues)."""
    u = axis / np.linalg.norm(axis)
    k = np.array([[0.0, -u[2], u[1]], [u[2], 0.0, -u[0]], [-u[1], u[0], 0.0]])
    return np.eye(3) + math.sin(angle) * k + (1.0 - math.cos(angle)) * (k @ k)


# ---------------------------------------------------------------------------------- #
# MS4 side: read the compiled Newton model of world 0
# ---------------------------------------------------------------------------------- #
class _NewtonReader:
    def __init__(self, env: ParityEnv) -> None:
        import newton

        sim: Any = env.scene.physics_sim
        model: Any = sim.model
        state: Any = sim.state
        self.model = model
        self.body_q: Array = state.body_q.numpy().astype(np.float64)
        self.body_com: Array = model.body_com.numpy().astype(np.float64)
        self.body_inertia: Array = model.body_inertia.numpy().astype(np.float64)
        self.body_mass: Array = model.body_mass.numpy().astype(np.float64)
        self.shape_body: Array = model.shape_body.numpy()
        self.shape_transform: Array = model.shape_transform.numpy().astype(np.float64)
        self.shape_type: Array = model.shape_type.numpy()
        self.shape_scale: Array = model.shape_scale.numpy().astype(np.float64)
        self.shape_flags: Array = model.shape_flags.numpy()
        self.shape_mu: Array = model.shape_material_mu.numpy().astype(np.float64)
        self.shape_restitution: Array = model.shape_material_restitution.numpy().astype(
            np.float64
        )
        self.colliding = int(newton.ShapeFlags.COLLIDE_SHAPES)
        self.maxval = float(newton.MAXVAL)
        self.joint_child: Array = model.joint_child.numpy()
        self.joint_parent: Array = model.joint_parent.numpy()
        self.joint_type: Array = model.joint_type.numpy()
        self.joint_x_p: Array = model.joint_X_p.numpy().astype(np.float64)
        self.joint_qd_start: Array = model.joint_qd_start.numpy()
        self.joint_axis: Array = model.joint_axis.numpy().astype(np.float64)
        self.joint_x_c: Array = model.joint_X_c.numpy().astype(np.float64)
        self.joint_q_start: Array = model.joint_q_start.numpy()
        self.joint_q: Array = state.joint_q.numpy().astype(np.float64)
        self.joint_dof_dim: Array = model.joint_dof_dim.numpy()
        self.dof: dict[str, Array] = {
            name: getattr(model, name).numpy().astype(np.float64)
            for name in (
                "joint_limit_lower",
                "joint_limit_upper",
                "joint_friction",
                "joint_armature",
                "joint_target_ke",
                "joint_target_kd",
                "joint_effort_limit",
            )
        }
        damping = getattr(model, "joint_damping", None)
        self.passive_damping: Array = (
            np.zeros(len(self.joint_axis))
            if damping is None
            else damping.numpy().astype(np.float64)
        )
        mujoco = getattr(model, "mujoco", None)
        gravcomp = None if mujoco is None else getattr(mujoco, "gravcomp", None)
        self.gravcomp: Array | None = None if gravcomp is None else gravcomp.numpy()
        self.shapes_of_body: dict[int, list[int]] = {}
        for shape, body in enumerate(self.shape_body):
            if int(self.shape_flags[shape]) & self.colliding:
                self.shapes_of_body.setdefault(int(body), []).append(shape)

    def shape(self, index: int, frame: tuple[Array, Array]) -> Shape:
        p, r = _compose(frame, _transform(self.shape_transform[index]))
        kind = NEWTON_SHAPE_TYPES.get(int(self.shape_type[index]), "other")
        scale = self.shape_scale[index]
        size: dict[str, float] = {}
        axis = None
        vertices = None
        if kind == "box":
            size = {"hx": scale[0], "hy": scale[1], "hz": scale[2]}
        elif kind == "sphere":
            size = {"radius": scale[0]}
        elif kind in ("capsule", "cylinder"):
            size = {"radius": scale[0], "half_length": scale[1]}
            axis = r[:, 2]
        elif kind == "convex":
            source: Any = self.model.shape_source[index]
            vertices = np.asarray(source.vertices, dtype=np.float64) * scale
        return Shape(
            kind=kind,
            center=p,
            rotation=r,
            size={k: float(v) for k, v in size.items()},
            mu=float(self.shape_mu[index]),
            restitution=float(self.shape_restitution[index]),
            axis=axis,
            vertices=vertices,
        )

    def body(self, index: int) -> Body:
        frame = _transform(self.body_q[index])
        p, r = frame
        gravity = True
        if self.gravcomp is not None:
            gravity = float(self.gravcomp[index]) == 0.0
        return Body(
            position=p,
            rotation=r,
            dynamic=True,
            mass=float(self.body_mass[index]),
            com=p + r @ self.body_com[index],
            inertia=r @ self.body_inertia[index] @ r.T,
            gravity=gravity,
            shapes=[self.shape(s, frame) for s in self.shapes_of_body.get(index, [])],
        )

    def static(self, shape_indices: Iterable[int], pose: tuple[Array, Array]) -> Body:
        # A static actor's shapes hang from the world with world transforms.
        identity = (np.zeros(3), np.eye(3))
        return Body(
            position=pose[0],
            rotation=pose[1],
            dynamic=False,
            shapes=[
                self.shape(int(s), identity)
                for s in shape_indices
                if int(self.shape_flags[int(s)]) & self.colliding
            ],
        )

    def exact_poses(self, bodies: Iterable[int]) -> dict[int, tuple[Array, Array]]:
        """Float64 forward kinematics of an articulation's bodies (root first)."""
        out: dict[int, tuple[Array, Array]] = {}
        identity = (np.zeros(3), np.eye(3))
        for body in bodies:
            j = int(np.flatnonzero(self.joint_child == body)[0])
            parent = int(self.joint_parent[j])
            kind = NEWTON_JOINT_TYPES.get(int(self.joint_type[j]), "other")
            q0 = int(self.joint_q_start[j])
            if kind == "free":
                frame = _transform(self.joint_q[q0 : q0 + 7])
            else:
                frame = _compose(
                    out[parent] if parent >= 0 else identity,
                    _transform(self.joint_x_p[j]),
                )
                if kind in ("revolute", "prismatic"):
                    axis = self.joint_axis[int(self.joint_qd_start[j])]
                    q = float(self.joint_q[q0])
                    motion: tuple[Array, Array] = (
                        (np.zeros(3), _axis_angle(axis, q))
                        if kind == "revolute"
                        else (_unit(axis) * q, np.eye(3))
                    )
                    frame = _compose(frame, motion)
                elif kind == "d6":
                    frame = _compose(frame, self._d6_motion(j, len(self.dofs(j))))
            cp, cr = _transform(self.joint_x_c[j])
            out[body] = _compose(frame, (-(cr.T @ cp), cr.T))
        return out

    def dofs(self, joint: int) -> list[str]:
        """The kind of each DOF of a Newton joint, in DOF order."""
        kind = NEWTON_JOINT_TYPES.get(int(self.joint_type[joint]), "other")
        if kind != "d6":
            return [kind] if kind in ("revolute", "prismatic") else []
        linear, angular = (int(n) for n in self.joint_dof_dim[joint])
        return ["prismatic"] * linear + ["revolute"] * angular

    def _d6_motion(self, joint: int, count: int) -> tuple[Array, Array]:
        """The motion of a D6 joint's first ``count`` DOFs at the current coordinates:
        the prismatic DOFs translate, then the revolute DOFs rotate in order, each about
        its axis in the frame the rotations before it leave (as MultiAxisJointRecord)."""
        q0, d0 = int(self.joint_q_start[joint]), int(self.joint_qd_start[joint])
        position, rotation = np.zeros(3), np.eye(3)
        for offset, kind in enumerate(self.dofs(joint)[:count]):
            axis = self.joint_axis[d0 + offset]
            q = float(self.joint_q[q0 + offset])
            if kind == "prismatic":
                position = position + _unit(axis) * q
            else:
                rotation = rotation @ _axis_angle(axis, q)
        return position, rotation

    def joint(
        self, child_body: int, exact: dict[int, tuple[Array, Array]], offset: int = 0
    ) -> Joint:
        """The joint moving ``child_body``; for a D6 joint, its DOF ``offset`` as a
        joint of its own, anchored at the D6 frame and turned by the DOFs before it."""
        index = int(np.flatnonzero(self.joint_child == child_body)[0])
        parent = int(self.joint_parent[index])
        identity = (np.zeros(3), np.eye(3))
        local = _transform(self.joint_x_p[index])
        kind = NEWTON_JOINT_TYPES.get(int(self.joint_type[index]), "other")
        if kind == "d6":
            kind = self.dofs(index)[offset]
            local = _compose(local, (np.zeros(3), self._d6_motion(index, offset)[1]))
        parent_frame = _transform(self.body_q[parent]) if parent >= 0 else identity
        anchor, r = _compose(parent_frame, local)
        exact_anchor, exact_r = _compose(
            exact[parent] if parent >= 0 else identity, local
        )
        if kind not in ("revolute", "prismatic"):
            return Joint(
                kind=kind,
                anchor=anchor,
                axis=None,
                limits=None,
                exact=(exact_anchor, None),
            )
        dof = int(self.joint_qd_start[index]) + offset
        d = {name: float(values[dof]) for name, values in self.dof.items()}
        passive = float(self.passive_damping[dof])
        return Joint(
            kind=kind,
            anchor=anchor,
            axis=r @ self.joint_axis[dof],
            # Newton stores an unbounded limit as -/+MAXVAL (MuJoCo's mjMAXVAL).
            limits=np.array(
                [
                    -math.inf
                    if d["joint_limit_lower"] <= -self.maxval
                    else d["joint_limit_lower"],
                    math.inf
                    if d["joint_limit_upper"] >= self.maxval
                    else d["joint_limit_upper"],
                ]
            ),
            friction=d["joint_friction"],
            damping=passive + d["joint_target_kd"],
            passive_damping=passive,
            armature=d["joint_armature"],
            stiffness=d["joint_target_ke"],
            force_limit=d["joint_effort_limit"],
            exact=(exact_anchor, exact_r @ self.joint_axis[dof]),
        )


def ms4_model(env: ParityEnv) -> Model:
    """World-frame bodies and joints of world 0 of an MS4 scene."""
    reader = _NewtonReader(env)
    out = Model()
    articulations: dict[str, Any] = {}
    if env.agent is not None:
        articulations["robot"] = env.agent.robot
    articulations.update(env.urdf_articulations)
    articulations.update(env.parity_articulations)
    articulations.update(env.mjcf_articulations)
    for name, articulation in articulations.items():
        physical: Any = articulation.physics_articulation
        bodies = [int(b) for b in physical.link_body_indices.numpy()[0]]
        compiled: Any = physical.compiled
        exact = reader.exact_poses(bodies)
        links: dict[str, Body] = {}
        for link_name, body in zip(compiled.link_names, bodies):
            links[link_name] = reader.body(body)
            links[link_name].exact = exact[body]
        # A multi-axis joint is one Newton D6 joint and one compiled joint per axis.
        first_dof: dict[int, int] = {}
        for joint in compiled.joints:
            first_dof.setdefault(joint.joint, joint.dof)
        joints: list[tuple[str, str | None, str, Joint]] = []
        for joint in compiled.joints:
            if joint.parent_link >= 0:
                joints.append(
                    (
                        joint.name,
                        compiled.link_names[joint.parent_link],
                        compiled.link_names[joint.link],
                        reader.joint(
                            bodies[int(joint.link)],
                            exact,
                            joint.dof - first_dof[joint.joint],
                        ),
                    )
                )
        if name in env.mjcf_articulations:
            _add_mjcf_view(out, name, links, joints, _ms4_mjcf_body)
        else:
            out.bodies.update({f"{name}/{link}": body for link, body in links.items()})
            out.joints.update({f"{name}/{joint}": j for joint, _, _, j in joints})
    for name, actor in env.parity_actors.items():
        physical = cast(Any, actor.physics_actor)
        if physical.is_static:
            pose = physical.builder.initial_pose
            frame = (
                np.array(pose.position, dtype=np.float64),
                quat_xyzw_matrix(pose.orientation),
            )
            shape_indices = physical._shape_indices.numpy()[0]
            out.bodies[name] = reader.static(shape_indices, frame)
        else:
            body = reader.body(int(physical._body_indices.numpy()[0]))
            body.dynamic = physical.builder.body_type == "dynamic"
            out.bodies[name] = body
    return out


# ---------------------------------------------------------------------------------- #
# ManiSkill 3 side: the PhysX values benchmarks/ms3/dump.py wrote
# ---------------------------------------------------------------------------------- #
def _sapien_pose(d: dict[str, Any]) -> tuple[Array, Array]:
    w, x, y, z = d["q"]
    return np.array(d["p"], dtype=np.float64), quat_xyzw_matrix((x, y, z, w))


def _physx_shape(d: dict[str, Any], frame: tuple[Array, Array]) -> Shape:
    p, r = _compose(frame, _sapien_pose(d["local_pose"]))
    kind = PHYSX_SHAPE_TYPES.get(d["type"], "other")
    size: dict[str, float] = {}
    axis = None
    vertices = None
    if kind == "box":
        hx, hy, hz = d["half_size"]
        size = {"hx": hx, "hy": hy, "hz": hz}
    elif kind == "sphere":
        size = {"radius": d["radius"]}
    elif kind in ("capsule", "cylinder"):
        size = {"radius": d["radius"], "half_length": d["half_length"]}
        axis = r[:, 0]
    elif kind == "convex":
        vertices = np.array(d["vertices"], dtype=np.float64)
    return Shape(
        kind=kind,
        center=p,
        rotation=r,
        size={k: float(v) for k, v in size.items()},
        mu=float(d["static_friction"]),
        restitution=float(d["restitution"]),
        axis=axis,
        vertices=vertices,
    )


def _physx_body(d: dict[str, Any], body_type: str = "dynamic") -> Body:
    frame = _sapien_pose(d["pose"])
    p, r = frame
    body = Body(
        position=p,
        rotation=r,
        dynamic=body_type == "dynamic",
        shapes=[_physx_shape(s, frame) for s in d["shapes"]],
    )
    if "mass" in d and body_type != "static":
        cp, cr = _compose(frame, _sapien_pose(d["cmass_local_pose"]))
        body.mass = float(d["mass"])
        body.com = cp
        body.inertia = cr @ np.diag(np.array(d["inertia"], dtype=np.float64)) @ cr.T
        body.linear_damping = float(d["linear_damping"])
        body.angular_damping = float(d["angular_damping"])
        body.gravity = not d["disable_gravity"]
    return body


def ms3_model(data: dict[str, Any], mjcfs: Iterable[str] = ()) -> Model:
    """World-frame bodies and joints from a ManiSkill 3 compile dump. The articulations
    named in ``mjcfs`` came from ManiSkill 3's MJCF loader."""
    out = Model()
    mjcf = set(mjcfs)
    for name, articulation in data["articulations"].items():
        links = {
            link_name: _physx_body(link)
            for link_name, link in articulation["links"].items()
        }
        joints: list[tuple[str, str | None, str, Joint]] = []
        physx_prefix = f"scene-0-{name}_"
        for joint_name, j in articulation["joints"].items():
            if j["parent"] is None:
                continue
            joints.append(
                (
                    joint_name,
                    j["parent"].removeprefix(physx_prefix),
                    j["child"].removeprefix(physx_prefix),
                    _physx_joint(j),
                )
            )
        if name in mjcf:
            body_of = _ms3_mjcf_body(articulation, physx_prefix)
            helpers = {link for link in links if body_of(link) not in (link, "world")}
            _add_mjcf_view(
                out, name, links, joints, body_of, helper=helpers.__contains__
            )
        else:
            out.bodies.update({f"{name}/{link}": body for link, body in links.items()})
            out.joints.update({f"{name}/{joint}": j for joint, _, _, j in joints})
    for name, actor in data["actors"].items():
        out.bodies[name] = _physx_body(actor, actor["body_type"])
    return out


def _physx_joint(j: dict[str, Any]) -> Joint:
    anchor, r = _sapien_pose(j["parent_frame"])
    kind = PHYSX_JOINT_TYPES.get(j["type"].split(".")[-1].lower(), "other")
    if kind not in ("revolute", "prismatic"):
        return Joint(kind=kind, anchor=anchor, axis=None, limits=None)
    return Joint(
        kind=kind,
        anchor=anchor,
        axis=r[:, 0],
        limits=np.array(j["limits"], dtype=np.float64),
        friction=float(j["friction"]),
        damping=float(j["damping"]),
        armature=float(j["armature"]),
        stiffness=float(j["stiffness"]),
        force_limit=float(j["force_limit"]),
    )


# ---------------------------------------------------------------------------------- #
# MJCF articulations: one body per MJCF body, one joint per MJCF joint
# ---------------------------------------------------------------------------------- #
MS3_HELPER = re.compile(r"^(?P<body>.+)_dummy_\d+$")
MS3_ROOT = re.compile(r"^dummy_root_\d+$")


def _ms4_mjcf_body(link: str) -> str:
    """The MJCF body of an MS4 link: an intermediate link ``<body>__<joint>`` belongs to
    its body. The fixed root link of a jointed top-level body is ``world``."""
    return link.split("__", 1)[0]


HELPER_LINKS = "(helper links)"
"""The pseudo-body of an MJCF articulation holding ManiSkill 3's helper links."""


def _ms3_mjcf_body(articulation: dict[str, Any], prefix: str) -> Callable[[str], str]:
    """The MJCF body of a ManiSkill 3 link. Its MJCF loader gives a body with several
    joints a helper link ``<body>_dummy_<i>`` per joint but the last, and every
    articulation a root link ``dummy_root_<i>``: fixed to the world (as MS4's ``world``)
    unless the top-level body has a free joint, and then welded to that body.

    Helper links belong to their body for the joints; their masses go to the
    pseudo-body ``HELPER_LINKS`` (see ``_add_mjcf_view``)."""

    def kind(j: dict[str, Any]) -> str:
        return j["type"].split(".")[-1].lower()

    floating = any(
        j["parent"] is None and kind(j) != "fixed"
        for j in articulation["joints"].values()
    )
    welded = {
        j["parent"].removeprefix(prefix): j["child"].removeprefix(prefix)
        for j in articulation["joints"].values()
        if j["parent"] is not None and kind(j) == "fixed"
    }

    def body(link: str) -> str:
        if MS3_ROOT.match(link):
            return body(welded[link]) if floating and link in welded else "world"
        match = MS3_HELPER.match(link)
        return match["body"] if match else link

    return body


def _merge_bodies(bodies: list[Body]) -> Body:
    """Links that move as one body at the initial configuration, as that body: the
    frame, shapes and damping of the first, the mass of all."""
    main = bodies[0]
    if len(bodies) == 1:
        return main
    mass = sum(b.mass for b in bodies)
    if mass <= 0.0:
        return main
    com = sum((b.mass * b.com for b in bodies), np.zeros(3)) / mass
    inertia = np.zeros((3, 3))
    for b in bodies:
        d = b.com - com
        inertia += b.inertia + b.mass * (float(d @ d) * np.eye(3) - np.outer(d, d))
    return Body(
        position=main.position,
        rotation=main.rotation,
        dynamic=main.dynamic,
        mass=mass,
        com=com,
        inertia=inertia,
        linear_damping=main.linear_damping,
        angular_damping=main.angular_damping,
        gravity=main.gravity,
        shapes=[shape for b in bodies for shape in b.shapes],
        exact=main.exact,
    )


def _add_mjcf_view(
    out: Model,
    name: str,
    links: dict[str, Body],
    joints: list[tuple[str, str | None, str, Joint]],
    body_of: Callable[[str], str],
    helper: Callable[[str], bool] = lambda _: False,
) -> None:
    """Add an MJCF articulation as MJCF bodies and joints.

    The links of one body are merged; the link named as the body comes first. MS4's
    intermediate links hold a share of their body's mass and merge back into it
    exactly. ``helper`` links (ManiSkill 3's) add mass of their own: they are merged
    into the pseudo-body ``HELPER_LINKS`` instead, which every MJCF articulation has on
    both sides. Joints are keyed by their MJCF names; a weld between two bodies is
    ``fixed <child body>`` (ManiSkill 3 leaves it unnamed, MS4 names it after the
    body), and a weld inside one body (ManiSkill 3's floating root) is left out.
    """
    groups: dict[str, list[str]] = {}
    helpers: list[Body] = []
    for link in links:
        if helper(link):
            helpers.append(links[link])
        else:
            groups.setdefault(body_of(link), []).append(link)
    for body, members in groups.items():
        members.sort(key=lambda link: link != body)
        out.bodies[f"{name}/{body}"] = _merge_bodies([links[m] for m in members])
    out.bodies[f"{name}/{HELPER_LINKS}"] = _merge_bodies(
        [Body(position=np.zeros(3), rotation=np.eye(3), dynamic=True), *helpers]
    )
    for joint_name, parent, child, joint in joints:
        parent_body = None if parent is None else body_of(parent)
        child_body = body_of(child)
        if joint.kind == "fixed" and parent_body == child_body:
            continue
        key = f"fixed {child_body}" if joint.kind == "fixed" else joint_name
        out.joints[f"{name}/{key}"] = joint


# ---------------------------------------------------------------------------------- #
# Comparison
# ---------------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Row:
    """One compared value."""

    quantity: str
    """Key of ``COMPILE`` in benchmarks/tolerances.py, or ``structure``."""
    item: str
    deviation: float
    ms4: str = ""
    ms3: str = ""
    a: tuple[float, ...] = ()
    """Numbers behind ``ms4`` that known differences test, such as principal moments."""
    b: tuple[float, ...] = ()
    """Numbers behind ``ms3``."""


def _relative(a: float, b: float) -> float:
    if a >= INFINITE and b >= INFINITE:
        return 0.0
    if a == b:
        return 0.0
    return abs(a - b) / max(abs(a), abs(b))


def _limits_deviation(a: Array, b: Array) -> float:
    worst = 0.0
    for x, y in zip(a, b):
        if abs(x) >= INFINITE and abs(y) >= INFINITE and np.sign(x) == np.sign(y):
            continue
        worst = max(worst, abs(float(x) - float(y)))
    return worst


def support(shape: Shape) -> Array:
    """Support distances of a convex shape along ``DIRECTIONS``, world frame."""
    assert shape.vertices is not None
    world = shape.vertices @ shape.rotation.T + shape.center
    return (world @ DIRECTIONS.T).max(axis=0)


def convex_hull(vertices: Array) -> tuple[float, int]:
    """Volume and vertex count of the convex hull of points."""
    from scipy.spatial import (  # pyright: ignore[reportMissingTypeStubs]
        ConvexHull,
    )

    hull: Any = ConvexHull(vertices)
    return float(hull.volume), len(hull.vertices)


def _fmt(x: float) -> str:
    return f"{x:.9g}"


def _fmts(values: Iterable[float]) -> str:
    return " ".join(_fmt(float(x)) for x in values)


@dataclass(frozen=True)
class _Exact:
    """How far each side's frame is from float64 forward kinematics: position (m) and
    rotation (rad), MS4 then ManiSkill 3."""

    position: tuple[float, float]
    rotation: tuple[float, float]

    def strings(self, index: int) -> tuple[str, str]:
        return tuple(  # pyright: ignore[reportReturnType]
            f"{(self.position, self.rotation)[index][side]:.3g} from exact kinematics"
            for side in (0, 1)
        )


def compare_shapes(item: str, a: Shape, b: Shape, exact: _Exact | None) -> list[Row]:
    """Rows for one shape pair (MS4 ``a``, ManiSkill 3 ``b``). ``exact`` is the parent
    link's distance from exact kinematics, which the shape frames inherit."""
    rows = [
        Row("structure", f"{item} kind", float(a.kind != b.kind), a.kind, b.kind),
        Row("friction", item, abs(a.mu - b.mu), _fmt(a.mu), _fmt(b.mu)),
        Row(
            "restitution",
            item,
            abs(a.restitution - b.restitution),
            _fmt(a.restitution),
            _fmt(b.restitution),
        ),
    ]
    if a.kind != b.kind:
        return rows
    if a.kind in ("capsule", "cylinder"):
        assert a.axis is not None and b.axis is not None
        ends_a = [a.center + s * a.size["half_length"] * a.axis for s in (-1, 1)]
        ends_b = [b.center + s * b.size["half_length"] * b.axis for s in (-1, 1)]
        # The two end points are unordered.
        straight = max(float(np.linalg.norm(x - y)) for x, y in zip(ends_a, ends_b))
        crossed = max(
            float(np.linalg.norm(x - y)) for x, y in zip(ends_a, reversed(ends_b))
        )
        rows.append(Row("capsule_ends", item, min(straight, crossed)))
        rows.append(
            Row(
                "shape_size",
                f"{item} radius",
                abs(a.size["radius"] - b.size["radius"]),
                _fmt(a.size["radius"]),
                _fmt(b.size["radius"]),
            )
        )
        return rows
    if a.kind == "convex":
        assert a.vertices is not None and b.vertices is not None
        va, ha = convex_hull(a.vertices)
        vb, hb = convex_hull(b.vertices)
        counts = (
            f"{len(a.vertices)} vertices, hull {ha}",
            f"{len(b.vertices)} vertices, hull {hb}",
        )
        rows.append(
            Row(
                "convex_support",
                item,
                float(np.abs(support(a) - support(b)).max()),
                *counts,
                a=(float(ha),),
                b=(float(hb),),
            )
        )
        rows.append(
            Row(
                "convex_volume",
                item,
                _relative(va, vb),
                f"{_fmt(va)} ({counts[0]})",
                f"{_fmt(vb)} ({counts[1]})",
                a=(va, float(ha)),
                b=(vb, float(hb)),
            )
        )
        return rows
    position = exact.strings(0) if exact else ("", "")
    rows.append(
        Row(
            "shape_pose_position",
            item,
            float(np.linalg.norm(a.center - b.center)),
            *position,
            a=(exact.position[0],) if exact else (),
            b=(exact.position[1],) if exact else (),
        )
    )
    if a.kind == "box":
        rotation = exact.strings(1) if exact else ("", "")
        rows.append(
            Row(
                "shape_pose_rotation",
                item,
                rotation_angle(a.rotation, b.rotation),
                *rotation,
                a=(exact.rotation[0],) if exact else (),
                b=(exact.rotation[1],) if exact else (),
            )
        )
    for key in a.size:
        rows.append(
            Row(
                "shape_size",
                f"{item} {key}",
                abs(a.size[key] - b.size.get(key, math.nan)),
                _fmt(a.size[key]),
                _fmt(b.size.get(key, math.nan)),
            )
        )
    return rows


def compare_bodies(item: str, a: Body, b: Body) -> list[Row]:
    """Rows for one body pair (MS4 ``a``, ManiSkill 3 ``b``)."""
    exact = None
    if a.exact is not None:
        p, r = a.exact
        exact = _Exact(
            position=(
                float(np.linalg.norm(a.position - p)),
                float(np.linalg.norm(b.position - p)),
            ),
            rotation=(rotation_angle(a.rotation, r), rotation_angle(b.rotation, r)),
        )
    position = exact.strings(0) if exact else ("", "")
    rotation = exact.strings(1) if exact else ("", "")
    rows = [
        Row(
            "link_pose_position",
            item,
            float(np.linalg.norm(a.position - b.position)),
            *position,
            a=(exact.position[0],) if exact else (),
            b=(exact.position[1],) if exact else (),
        ),
        Row(
            "link_pose_rotation",
            item,
            rotation_angle(a.rotation, b.rotation),
            *rotation,
            a=(exact.rotation[0],) if exact else (),
            b=(exact.rotation[1],) if exact else (),
        ),
    ]
    if a.dynamic and b.dynamic:
        moments_a = tuple(float(x) for x in np.linalg.eigvalsh(a.inertia))
        moments_b = tuple(float(x) for x in np.linalg.eigvalsh(b.inertia))
        scale = max(moments_b[-1], 1e-30)
        rows += [
            Row(
                "mass",
                item,
                _relative(a.mass, b.mass),
                _fmt(a.mass),
                _fmt(b.mass),
                a=(a.mass,),
                b=(b.mass,),
            ),
            Row(
                "com",
                item,
                float(np.linalg.norm(a.com - b.com)),
                _fmts(a.com),
                _fmts(b.com),
            ),
            Row(
                "inertia",
                item,
                float(np.abs(a.inertia - b.inertia).max()) / scale,
                _fmts(moments_a),
                _fmts(moments_b),
                a=moments_a,
                b=moments_b,
            ),
            Row(
                "link_damping",
                f"{item} linear",
                abs(a.linear_damping - b.linear_damping),
                _fmt(a.linear_damping),
                _fmt(b.linear_damping),
            ),
            Row(
                "link_damping",
                f"{item} angular",
                abs(a.angular_damping - b.angular_damping),
                _fmt(a.angular_damping),
                _fmt(b.angular_damping),
            ),
            Row(
                "structure",
                f"{item} gravity",
                float(a.gravity != b.gravity),
                str(a.gravity),
                str(b.gravity),
            ),
        ]
    rows.append(
        Row(
            "structure",
            f"{item} shape count",
            float(len(a.shapes) != len(b.shapes)),
            str(len(a.shapes)),
            str(len(b.shapes)),
        )
    )
    for i, (sa, sb) in enumerate(zip(a.shapes, b.shapes)):
        rows += compare_shapes(f"{item} shape {i}", sa, sb, exact)
    return rows


def compare_joints(item: str, a: Joint, b: Joint) -> list[Row]:
    """Rows for one joint pair (MS4 ``a``, ManiSkill 3 ``b``)."""
    anchor_exact: tuple[tuple[float, ...], tuple[float, ...]] = ((), ())
    axis_exact: tuple[tuple[float, ...], tuple[float, ...]] = ((), ())
    if a.exact is not None:
        anchor, axis = a.exact
        anchor_exact = (
            (float(np.linalg.norm(a.anchor - anchor)),),
            (float(np.linalg.norm(b.anchor - anchor)),),
        )
        if axis is not None and a.axis is not None and b.axis is not None:
            axis_exact = ((vector_angle(a.axis, axis),), (vector_angle(b.axis, axis),))
    rows = [
        Row("structure", f"{item} type", float(a.kind != b.kind), a.kind, b.kind),
        Row(
            "joint_anchor",
            item,
            float(np.linalg.norm(a.anchor - b.anchor)),
            _fmts(a.anchor),
            _fmts(b.anchor),
            *anchor_exact,
        ),
    ]
    if a.axis is None or b.axis is None or a.limits is None or b.limits is None:
        return rows
    rows += [
        Row(
            "joint_axis",
            item,
            vector_angle(a.axis, b.axis),
            _fmts(a.axis),
            _fmts(b.axis),
            *axis_exact,
        ),
        Row(
            "joint_limits",
            item,
            _limits_deviation(a.limits, b.limits),
            _fmts(a.limits),
            _fmts(b.limits),
        ),
        Row(
            "joint_friction",
            item,
            abs(a.friction - b.friction),
            _fmt(a.friction),
            _fmt(b.friction),
            a=(a.friction,),
            b=(b.friction,),
        ),
        Row(
            "joint_damping",
            item,
            abs(a.damping - b.damping),
            f"{_fmt(a.damping)} (passive {_fmt(a.passive_damping)})",
            _fmt(b.damping),
            a=(a.damping, a.passive_damping),
            b=(b.damping,),
        ),
        Row(
            "joint_armature",
            item,
            abs(a.armature - b.armature),
            _fmt(a.armature),
            _fmt(b.armature),
            a=(a.armature,),
            b=(b.armature,),
        ),
        Row(
            "drive",
            f"{item} stiffness",
            _relative(a.stiffness, b.stiffness),
            _fmt(a.stiffness),
            _fmt(b.stiffness),
            a=(a.stiffness,),
            b=(b.stiffness,),
        ),
        Row(
            "drive",
            f"{item} force limit",
            _relative(a.force_limit, b.force_limit),
            _fmt(a.force_limit),
            _fmt(b.force_limit),
            a=(a.force_limit,),
            b=(b.force_limit,),
        ),
    ]
    return rows


def compare(a: Model, b: Model) -> list[Row]:
    """Every row of two world-frame models (MS4 ``a``, ManiSkill 3 ``b``)."""
    rows: list[Row] = []
    for kind, ours, theirs in (
        ("body", set(a.bodies), set(b.bodies)),
        ("joint", set(a.joints), set(b.joints)),
    ):
        for missing in sorted(ours ^ theirs):
            side = "ManiSkill 3" if missing in ours else "MS4"
            rows.append(
                Row("structure", f"{kind} {missing}", 1.0, "", f"not in {side}")
            )
    for key in sorted(set(a.bodies) & set(b.bodies)):
        rows += compare_bodies(key, a.bodies[key], b.bodies[key])
    for key in sorted(set(a.joints) & set(b.joints)):
        rows += compare_joints(key, a.joints[key], b.joints[key])
    return rows


# ---------------------------------------------------------------------------------- #
# Known differences
# ---------------------------------------------------------------------------------- #
@dataclass(frozen=True)
class KnownDifference:
    """Values that differ for a stated reason. A row over its tolerance is explained
    when its quantity is listed and ``holds`` is true of it; ``holds`` checks exact
    values or the condition the reason states, never a wider tolerance."""

    key: str
    quantities: tuple[str, ...]
    holds: Callable[[Row], bool]
    reason: str
    defect: bool = False
    """True for a defect of MS4 found here, left for a decision instead of fixed."""
    mjcf: bool | None = False
    """Which rows it may explain: those of the other scenes (False), of ManiSkill 3's
    MJCF models (True), or both (None)."""


MJCF_MODELS = ("ant", "cartpole", "hopper", "humanoid")
"""ManiSkill 3's MJCF models, by articulation name in the MJCF scene."""


def _mjcf_row(row: Row) -> bool:
    """Whether a row belongs to an articulation of ManiSkill 3's MJCF models."""
    return any(
        word.startswith(f"{model}/")
        for word in row.item.split()
        for model in MJCF_MODELS
    )


def _exactly(ms4: str, ms3: str) -> Callable[[Row], bool]:
    return lambda row: row.ms4 == ms4 and row.ms3 == ms3


def _physx_kinematics(row: Row) -> bool:
    # MS4 is within tolerance of float64 kinematics and ManiSkill 3 is not.
    limit = COMPILE[row.quantity].value
    return bool(row.a) and bool(row.b) and row.a[0] <= limit < row.b[0]


def _physx_hull(row: Row) -> bool:
    # PhysX's hull has fewer vertices than the exact hull of the mesh's vertices.
    return row.b[-1] < row.a[-1]


def _inertia_corrected(row: Row) -> bool:
    # ManiSkill 3's principal moments break I1 + I2 >= I3; MS4's are the same moments
    # each raised by one amount, after which they satisfy it.
    a, b = row.a, row.b
    shifts = [x - y for x, y in zip(a, b)]
    return (
        b[0] + b[1] < b[2]
        and min(shifts) > 0
        and max(shifts) - min(shifts) <= 1e-6 * b[2]
        and a[0] + a[1] >= a[2] * (1 - 1e-6)
    )


def _prism_values(sides: int) -> tuple[float, float, float]:
    """Mass, axial and transverse moment of the scene's cylinder made a prism with
    ``sides`` sides inscribed in it (``sides = 0``: the exact cylinder)."""
    r, h = shapes.CYLINDER_RADIUS, shapes.CYLINDER_HALF_LENGTH
    rho = shapes.CYLINDER_DENSITY
    if sides == 0:
        area, polar = math.pi * r * r, math.pi * r**4 / 2
    else:
        t = 2 * math.pi / sides
        area = sides * r * r * math.sin(t) / 2
        polar = sides * r**4 * math.sin(t) * (2 + math.cos(t)) / 12
    mass = rho * area * 2 * h
    axial = rho * 2 * h * polar
    return mass, axial, axial / 2 + mass * (2 * h) ** 2 / 12


def _sapien_cylinder(row: Row) -> bool:
    # MS4 has the cylinder's mass and inertia, ManiSkill 3 those of a 32-sided prism.
    if not row.item == "cylinder":
        return False

    def close(values: tuple[float, ...], expected: tuple[float, ...]) -> bool:
        return all(abs(v - e) <= 1e-6 * abs(e) for v, e in zip(values, expected))

    exact, prism = _prism_values(0), _prism_values(32)
    if row.quantity == "mass":
        return close(row.a, exact[:1]) and close(row.b, prism[:1])
    return close(row.a, (exact[1], exact[2], exact[2])) and close(
        row.b, (prism[1], prism[2], prism[2])
    )


def _urdf_damping(row: Row) -> bool:
    # MS4's drive damping equals ManiSkill 3's; the rest is the URDF's passive damping.
    total, passive = row.a
    return passive > 0 and abs(total - passive - row.b[0]) <= 1e-6 * max(1.0, row.b[0])


def _ms3_helper_links(row: Row) -> bool:
    # MS4 has none; on ManiSkill 3's side every helper link has SAPIEN's 1e-6.
    if not row.item.endswith(HELPER_LINKS):
        return False
    if row.quantity != "mass":
        return row.ms4 == "0 0 0"
    count = row.b[0] / 1e-6
    return row.a[0] == 0.0 and round(count) >= 1 and abs(count - round(count)) < 1e-6


def _undriven_effort(row: Row) -> bool:
    return row.item.endswith("force limit") and row.a[0] < INFINITE <= row.b[0]


KNOWN_DIFFERENCES: list[KnownDifference] = [
    KnownDifference(
        "default-friction",
        ("friction",),
        _exactly("1", "0.300000012"),
        "A shape added without a material (every URDF link shape without a material in "
        "the robot's config) gets Newton's ShapeConfig default friction 1.0 in MS4 "
        "(`_collision_config` in mani_skill/sim/newton/builders/actor.py); ManiSkill 3 "
        "gives it the scene default material, static friction 0.3, the same default "
        "MS4's own PhysicalMaterialRecord has.",
        defect=True,
    ),
    KnownDifference(
        "actor-mass-ignored",
        ("mass", "com", "inertia"),
        lambda row: (
            row.item == "explicit_mass"
            and (row.ms4, row.ms3)
            in {
                ("0.511999965", "2"),
                (
                    "1.20000005 0.200000003 0.300000012",
                    "1.20700999 0.204848407 0.292764428",
                ),
                (
                    "0.000546133262 0.000546133262 0.000546133262",
                    "0.00999999978 0.0199999996 0.0299999975",
                ),
            }
        ),
        "MS4's Newton actor builder never reads `ActorBuilder.mass_properties`, so "
        "`set_mass_and_inertia` has no effect on an actor (articulation links do use "
        "it): the actor gets the mass of its shapes' density. ManiSkill 3 uses the "
        "values set.",
        defect=True,
    ),
    KnownDifference(
        "physx-body-damping",
        ("link_damping",),
        _exactly("0", "0.0500000007"),
        "PhysX gives articulation links linear and angular damping 0.05 and rigid "
        "dynamic actors angular damping 0.05 by default; MuJoCo has no body damping "
        "and MS4 sets none (M1 report 3.4 measured its effect on the drawer).",
        mjcf=None,
    ),
    KnownDifference(
        "physx-joint-friction",
        ("joint_friction",),
        _exactly("0", "0.0500000007"),
        "A joint no controller configures keeps SAPIEN's default friction 0.05 in "
        "ManiSkill 3 (its controllers set 0); the URDF has none and MS4 uses 0. PhysX's "
        "joint friction is a coefficient on the constraint force, MuJoCo's frictionloss "
        "a force.",
    ),
    KnownDifference(
        "urdf-passive-damping",
        ("joint_damping",),
        _urdf_damping,
        "MS4 keeps the URDF's joint damping as passive damping (MuJoCo dof_damping) "
        "next to the controller's drive damping; SAPIEN loads the URDF damping into the "
        "joint drive, which ManiSkill 3's controller then overwrites. The drive damping "
        "is the same on both sides.",
    ),
    KnownDifference(
        "undriven-effort-limit",
        ("drive",),
        _undriven_effort,
        "No controller drives this joint and both drive gains are 0, so no limit acts. "
        "MS4 stores the URDF's effort as the joint's effort limit; SAPIEN's URDF loader "
        "leaves the drive force limit unbounded.",
    ),
    KnownDifference(
        "massless-links",
        ("mass", "inertia"),
        lambda row: (
            (row.ms4, row.ms3)
            in {
                ("0", "9.99999997e-07"),
                ("0 0 0", "9.99999997e-07 9.99999997e-07 9.99999997e-07"),
            }
        ),
        "A link without an inertial in the URDF (a frame such as panda_hand_tcp, "
        "welded by a fixed joint) gets mass and inertia 1e-6 from SAPIEN; MS4 keeps it "
        "massless.",
    ),
    KnownDifference(
        "urdf-inertia-corrected",
        ("inertia",),
        _inertia_corrected,
        "The URDF inertia of this link breaks the triangle inequality of principal "
        "moments (I1 + I2 < I3). Newton's model finalize corrects it by raising every "
        "principal moment by the same amount (its warning 'Inertia validation corrected "
        "2 bodies'); PhysX uses the URDF values as they are.",
    ),
    KnownDifference(
        "physx-kinematics-rounding",
        (
            "link_pose_rotation",
            "link_pose_position",
            "shape_pose_rotation",
            "shape_pose_position",
            "joint_axis",
            "joint_anchor",
        ),
        _physx_kinematics,
        "PhysX's float32 link poses drift from exact kinematics along the chain (up to "
        "about 1.1e-6 rad at the Panda's hand), and the frames of shapes and joints on "
        "those links with them; MS4's stay within the tolerance of float64 forward "
        "kinematics of the same joint frames and coordinates.",
    ),
    KnownDifference(
        "physx-hull-simplified",
        ("convex_support", "convex_volume"),
        _physx_hull,
        "PhysX cooks a hull with fewer vertices than the exact convex hull of the "
        "mesh's vertices (its cooking simplifies); Newton's collision support function "
        "runs over all the mesh's vertices, so MS4 collides with the exact hull.",
    ),
    KnownDifference(
        "sapien-cylinder-prism",
        ("mass", "inertia"),
        _sapien_cylinder,
        "SAPIEN gives a cylinder the mass and inertia of a 32-sided prism inscribed in "
        "it (both sides checked against the closed forms to 1e-6); MS4 those of the "
        "cylinder.",
    ),
    # ManiSkill 3's MJCF models: MS4's loader follows MuJoCo's compiler; ManiSkill 3's
    # parses the XML itself.
    KnownDifference(
        "mjcf-helper-links",
        ("mass", "com", "inertia"),
        _ms3_helper_links,
        "ManiSkill 3's MJCF loader gives a body with several joints a helper link for "
        "every joint but the last, and welds a floating top-level body to a helper "
        "root link; SAPIEN gives each mass and moments 1e-6. MS4 has no such links: a "
        "multi-axis joint, or intermediate links that take a share of their body's "
        "mass, which is merged back here.",
        mjcf=True,
    ),
    KnownDifference(
        "mjcf-world-link",
        ("mass", "inertia"),
        lambda row: (
            row.item.endswith("/world")
            and (row.ms4, row.ms3)
            in {
                ("0", "9.99999997e-07"),
                ("0 0 0", "9.99999997e-07 9.99999997e-07 9.99999997e-07"),
            }
        ),
        "A top-level body with hinge or slide joints hangs from a root link fixed to "
        "the world: MS4's `world` is massless, ManiSkill 3's `dummy_root_0` gets "
        "SAPIEN's 1e-6. Fixed to the world, its mass moves nothing.",
        mjcf=True,
    ),
    KnownDifference(
        "mjcf-geom-mass",
        ("mass", "inertia"),
        lambda row: (
            (row.item, row.ms4, row.ms3)
            in {
                ("cartpole/cart", "1", "24.0000019"),
                (
                    "cartpole/cart",
                    "0.0108333332 0.0166666675 0.020833334",
                    "0.26000002 0.400000036 0.5",
                ),
                ("cartpole/pole_1", "0.100000001", "6.74342966"),
                (
                    "cartpole/pole_1",
                    "0.000100103774 0.00942459237 0.00942459237",
                    "0.00675042951 0.635540724 0.635540843",
                ),
            }
        ),
        "cartpole.xml gives the cart's geom mass 1 and the pole's mass 0.1. MS4 takes "
        "MuJoCo's masses; ManiSkill 3's MJCF loader ignores a geom's mass attribute and "
        "uses density 1000 (24 kg and 6.74 kg).",
        mjcf=True,
    ),
    KnownDifference(
        "mjcf-default-friction",
        ("friction",),
        _exactly("1", "0.300000012"),
        "A geom without a friction attribute has MuJoCo's default sliding friction 1, "
        "which MS4 keeps; ManiSkill 3's MJCF loader gives it 0.3.",
        mjcf=True,
    ),
    KnownDifference(
        "mjcf-condim-1",
        ("friction",),
        _exactly("0.699999988", "0"),
        "The humanoid's geoms have friction 0.7 and condim 1, frictionless contacts in "
        "MuJoCo. MS4 keeps the friction and passes condim 1 to MuJoCo (mujoco:condim), "
        "which then ignores it; ManiSkill 3 gives the shapes friction 0.",
        mjcf=True,
    ),
    KnownDifference(
        "mjcf-armature",
        ("joint_armature",),
        lambda row: row.b[0] == 0.0 < row.a[0],
        "ManiSkill 3's MJCF loader does not read armature; MS4 does.",
        mjcf=True,
    ),
    KnownDifference(
        "mjcf-joint-friction",
        ("joint_friction",),
        _exactly("0", "0.0500000007"),
        "These joints have no frictionloss and MS4 gives them none; the PhysX joints "
        "ManiSkill 3 builds from these files have SAPIEN's default friction 0.05.",
        mjcf=True,
    ),
    KnownDifference(
        "mjcf-motor-effort",
        ("drive",),
        _undriven_effort,
        "MS4 stores a motor's force range (gear times control range) as its joint's "
        "effort limit, and a joint without a motor keeps Newton's default 1e6; "
        "ManiSkill 3's MJCF loader does not read actuators and leaves the drive force "
        "limit unbounded (its control tasks set gains and limits in their "
        "controllers). Both drive gains are 0, so no limit acts here.",
        mjcf=True,
    ),
]


def known(row: Row) -> KnownDifference | None:
    """The known difference explaining a row over its tolerance, if any."""
    mjcf = _mjcf_row(row)
    for difference in KNOWN_DIFFERENCES:
        if difference.mjcf is not None and difference.mjcf != mjcf:
            continue
        if row.quantity in difference.quantities and difference.holds(row):
            return difference
    return None


def tolerance(quantity: str) -> float:
    """Tolerance of a quantity; structure rows must match exactly."""
    return 0.0 if quantity == "structure" else COMPILE[quantity].value


# ---------------------------------------------------------------------------------- #
# Scenes and the report section
# ---------------------------------------------------------------------------------- #
MS3_MJCF = REPO / "tests" / "assets" / "mjcf" / "ms3"


def _mjcf_path(model: str) -> str:
    return str(MS3_MJCF / f"{model}.xml")


def mjcf_scene() -> SceneSpec:
    """ManiSkill 3's four MJCF models, each read by its own side's MJCF loader. MS4
    reads the hopper without ManiSkill 3's ``type="fixed"`` joint, which MuJoCo does not
    compile."""
    return SceneSpec(
        name="compile_mjcf",
        ground=False,
        mjcfs=tuple(
            MjcfSpec(
                model,
                _mjcf_path(model),
                ms4_path=_mjcf_path("hopper_mujoco") if model == "hopper" else None,
            )
            for model in MJCF_MODELS
        ),
    )


def scenes(work_dir: Path) -> list[SceneSpec]:
    """The layer 1 scenes: three robots, the generated drawer, the shape actors and
    ManiSkill 3's MJCF models."""
    return [
        *(shapes.robot_scene(uid) for uid in shapes.ROBOTS),
        shapes.drawer_scene(work_dir),
        shapes.shapes_scene(),
        mjcf_scene(),
    ]


def ms4_scene_model(spec: SceneSpec) -> Model:
    """Build a scene with MS4 on the CPU and read world 0."""
    env = ParityEnv(spec, num_envs=1, device="cpu")
    try:
        return ms4_model(env)
    finally:
        env.close()


def ms3_scene_model(context: Context, spec: SceneSpec) -> Model:
    """The ManiSkill 3 model of a scene: run live or read from the reference data."""
    data = spec.to_json()
    data["run"] = {"backend": "physx_cpu", "num_envs": 1}
    path = ms3_result(
        context,
        "compile",
        data,
        f"compile/{spec.name}.json",
        f"PhysX model of the {spec.name} scene (benchmarks/ms3/dump.py)",
    )
    return ms3_model(
        json.loads(path.read_text()), mjcfs=(mjcf.name for mjcf in spec.mjcfs)
    )


@dataclass
class SceneResult:
    """The compared rows of one scene and how long each side took."""

    name: str
    rows: list[Row]
    ms4_seconds: float
    ms3_seconds: float

    def over(self) -> list[tuple[Row, KnownDifference | None]]:
        """Rows over their tolerance, each with the known difference explaining it."""
        return [
            (row, known(row))
            for row in self.rows
            if not row.deviation <= tolerance(row.quantity)
        ]


def compare_scenes(context: Context) -> list[SceneResult]:
    """Build every layer 1 scene on both sides and compare them."""
    results: list[SceneResult] = []
    for spec in scenes(context.work_dir):
        start = time.perf_counter()
        ms4 = ms4_scene_model(spec)
        middle = time.perf_counter()
        ms3 = ms3_scene_model(context, spec)
        end = time.perf_counter()
        results.append(
            SceneResult(spec.name, compare(ms4, ms3), middle - start, end - middle)
        )
    return results


def _table(result: SceneResult) -> list[str]:
    by_quantity: dict[str, list[Row]] = {}
    for row in result.rows:
        by_quantity.setdefault(row.quantity, []).append(row)
    lines = [
        "| Quantity | Items | Worst | Tolerance | Within | Known | Unexplained |",
        "|---|---|---|---|---|---|---|",
    ]
    for quantity, group in sorted(by_quantity.items()):
        limit = tolerance(quantity)
        over = [r for r in group if not r.deviation <= limit]
        explained = sum(known(r) is not None for r in over)
        worst = max(
            group, key=lambda r: math.inf if math.isnan(r.deviation) else r.deviation
        )
        lines.append(
            f"| {quantity} | {len(group)} | {worst.deviation:.3g} ({worst.item}) | "
            f"{limit:g} | {len(group) - len(over)} | {explained} | "
            f"{len(over) - explained} |"
        )
    return lines


def run(context: Context) -> Section:
    from benchmarks.report import Check, Section

    results = compare_scenes(context)
    checks: list[Check] = []
    lines = [
        "Each scene is built by MS4 (Newton, CPU) and ManiSkill 3 (PhysX CPU); bodies, "
        "shapes and joints are compared in the world frame at the initial "
        "configuration (a joint by its frame on the parent's side). Tolerances: "
        "`COMPILE` in `benchmarks/tolerances.py`. A row over its tolerance counts as "
        "known only if a known difference below states why and its condition holds.",
        "",
    ]
    used: dict[str, list[tuple[str, Row]]] = {}
    unexplained: list[tuple[str, Row]] = []
    for result in results:
        over = result.over()
        for row, difference in over:
            if difference is None:
                unexplained.append((result.name, row))
            else:
                used.setdefault(difference.key, []).append((result.name, row))
        missing = [row for row, difference in over if difference is None]
        defects = {d.key for _, d in over if d is not None and d.defect}
        lines += [
            f"### {result.name}",
            "",
            f"MS4 {result.ms4_seconds:.1f} s, ManiSkill 3 {result.ms3_seconds:.1f} s.",
            "",
            *_table(result),
            "",
        ]
        detail = f"{len(result.rows)} values, {len(over)} over tolerance"
        if over:
            detail += f" ({len(over) - len(missing)} known"
            detail += (
                f", of them MS4 defects: {', '.join(sorted(defects))})"
                if defects
                else ")"
            )
        checks.append(
            Check(
                name=result.name,
                status="exceeds" if over else "pass",
                detail=detail,
                explained_by="" if missing else "Layer 1 known differences",
            )
        )
    lines += ["### Known differences", ""]
    for difference in KNOWN_DIFFERENCES:
        rows = used.get(difference.key, [])
        label = "MS4 defect" if difference.defect else "by design"
        scenes_hit = sorted({name for name, _ in rows})
        lines.append(
            f"- **{difference.key}** ({label}; {len(rows)} values in "
            f"{', '.join(scenes_hit) or 'no scene'}): {difference.reason}"
        )
        if rows:
            name, row = rows[0]
            lines.append(
                f"  Example: {name} {row.quantity} {row.item}: MS4 {row.ms4 or '-'}, "
                f"ManiSkill 3 {row.ms3 or '-'}."
            )
    lines.append("")
    if unexplained:
        lines += [
            "### Unexplained values",
            "",
            "| Scene | Quantity | Item | Deviation | MS4 | ManiSkill 3 |",
            "|---|---|---|---|---|---|",
            *(
                f"| {name} | {row.quantity} | {row.item} | {row.deviation:.3g} | "
                f"{row.ms4} | {row.ms3} |"
                for name, row in unexplained
            ),
            "",
        ]
    return Section(
        title="Layer 1: compiled model", checks=checks, markdown="\n".join(lines)
    )
