"""USD import: the consistency check and oracle 2 of the USD import design (section 5).

- Consistency: on every file, MS4's Newton model at the file's initial joint positions
  places each body where the file does (``USD_IMPORT["consistency"]``).
- Oracle 2: thirteen USD files of the Newton package, imported by MS4 and by Newton's
  own ``ModelBuilder.add_usd`` (with its Newton, PhysX and MuJoCo schema resolvers, in
  MS4's order of precedence), compared as Newton models: structure, masses, joint and
  drive settings, collision shapes, which shapes may touch, and forward kinematics at
  random joint positions. Every difference is either listed in ``KNOWN`` with which
  importer is right, by the USD specification and the synthetic stages of oracle 1, or a
  loader bug.

Bodies are matched by prim path: a Newton body's label is its prim path, an MS4 link's
name the shortest distinguishing tail of it. A body MS4 splits into a chain of links (a
pair of bodies joined by joints with different anchors) is compared as the whole chain.
Degrees of freedom are matched by kind and world axis at the reference configuration
(every joint at zero), so differing joint frame conventions do not count. Collision
shapes are matched by prim name within their body.
"""

from __future__ import annotations

import fnmatch
import importlib
import math
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from benchmarks.layers.mjcf_import import newton_asset
from benchmarks.tolerances import IMPORT_MODEL, USD_IMPORT

if TYPE_CHECKING:
    from benchmarks.report import Check, Context, Section, Suite
    from mani_skill.sim.core.loaders.usd import ParsedUSDData

Array = np.ndarray[Any, Any]

FK_SAMPLES = {"quick": 200, "full": 2000, "menagerie": 200}
"""Random joint positions per file for the forward kinematics."""
AXIS_MATCH = 1e-6
"""Two degrees of freedom are the same axis when their world directions' dot product is
within this of ±1."""
LENGTH_FLOOR = 1e-3
"""Positions and centres of mass are compared relative to the larger norm, but at least
this many meters."""


@dataclass(frozen=True)
class UsdFile:
    """A USD file of the installed newton package."""

    name: str
    relative: str

    def path(self) -> Path:
        return newton_asset(self.relative)


NEWTON_FILES: list[UsdFile] = [
    UsdFile("cartpole", "examples/assets/cartpole.usda"),
    UsdFile("ant", "examples/assets/ant.usda"),
    UsdFile("humanoid", "examples/assets/humanoid.usda"),
    UsdFile("pendulum_revolute_vs_d6", "tests/assets/pendulum_revolute_vs_d6.usda"),
    UsdFile("revolute_articulation", "tests/assets/revolute_articulation.usda"),
    UsdFile(
        "four_link_chain_articulation",
        "tests/assets/four_link_chain_articulation.usda",
    ),
    UsdFile(
        "simple_articulation_with_mesh",
        "tests/assets/simple_articulation_with_mesh.usda",
    ),
    UsdFile("cube_cylinder", "tests/assets/cube_cylinder.usda"),
    UsdFile("cartpole_mjc", "tests/assets/cartpole_mjc.usda"),
    UsdFile("humanoid_mjc", "tests/assets/humanoid_mjc.usda"),
    UsdFile("boxes_hinged", "tests/assets/kamino/basics/boxes_hinged.usda"),
    UsdFile("test_geom_box", "tests/assets/kamino/testing/geoms/test_geom_box.usda"),
    UsdFile(
        "test_geom_capsule", "tests/assets/kamino/testing/geoms/test_geom_capsule.usda"
    ),
]
"""The files of oracle 2 (design section 4): rigid-body files with units of 1."""


@dataclass(frozen=True)
class Known:
    """An explained difference between the importers, matched by fnmatch patterns."""

    key: str
    right: str
    """Which importer follows the USD specification: ``MS4``, ``add_usd``, or ``both``
    when the two models are equivalent."""
    model: str
    element: str
    quantity: str
    reason: str
    values: tuple[str, str] = ("*", "*")
    """Patterns of the values (MS4, add_usd) as the differences print them."""


_MJC_ACTUATOR = (
    "MS4 turns an MjcActuator into its joint's drive, as the MJCF loader does (a motor "
    "becomes an effort drive whose force limit is gear times the control range); "
    "add_usd keeps it as a separate MuJoCo actuator for SolverMuJoCo and leaves the "
    "joint without a drive. The same actuator either way"
)
KNOWN: list[Known] = [
    Known(
        "physx-soft-limit",
        "add_usd",
        "*",
        "joint *",
        "limit *",
        "add_usd reads PhysX soft joint limits (physxLimit:<axis>:stiffness, damping) "
        "into joint_limit_ke and joint_limit_kd, which SolverMuJoCo uses for the "
        "limits; MS4 does not import them (it warns; design 3.5) and keeps Newton's "
        "default limit gains. MS4's joint records have no limit stiffness yet",
    ),
    Known(
        "unlimited-effort",
        "both",
        "*",
        "joint *",
        "effort limit",
        "A joint without a drive force limit: MS4's Newton backend writes Newton's "
        "unlimited value 1e6, add_usd writes inf",
        values=("1e+06", "inf"),
    ),
    Known("mjc-actuator", "both", "*_mjc", "joint *", "effort limit", _MJC_ACTUATOR),
    Known("mjc-actuator", "both", "*_mjc", "joint *", "drive mode", _MJC_ACTUATOR),
    Known(
        "mjc-default-gap",
        "MS4",
        "*_mjc",
        "shape *",
        "gap",
        "The collider applies MjcCollisionAPI without writing mjc:gap, so its gap is "
        "the schema's fallback, MuJoCo's default 0, which MS4 uses (as its MJCF loader "
        "does for an MJCF geom); add_usd keeps Newton's default gap of 0.1 m",
        values=("0", "0.1"),
    ),
    Known(
        "world-link",
        "both",
        "*",
        "body */world",
        "matched",
        "A root jointed to the world by a moving joint: MS4 gives the articulation a "
        "fixed, massless root link named world; add_usd attaches the joint to the world "
        "directly. The same mechanism",
    ),
    Known(
        "merged-axis-order",
        "MS4",
        "humanoid_mjc",
        "body *",
        "pose (forward kinematics)",
        "add_usd merges the joints between two bodies into one D6 joint with its axes "
        "in x, y, z order; MS4 keeps the file's order (abdomen_z before abdomen_y; hips "
        "x, z, y; ankles y, x), which is MuJoCo's order in the original model. With "
        "one axis of each merged joint moving at a time the two agree (pinned in "
        "tests/parity/test_usd_import.py)",
    ),
    Known(
        "d6-axes-without-limits",
        "MS4",
        "pendulum_revolute_vs_d6",
        "joint *",
        "degree of freedom",
        "The generic joint applies LimitAPI to rotX only and writes limit attributes "
        "for the other axes without applying their LimitAPI. UsdPhysics reads an axis "
        "without LimitAPI as free, as MS4 does; add_usd makes degrees of freedom only "
        "for the axes with limits, which locks the others, as the file's author meant",
    ),
    Known(
        "mesh-simplification",
        "MS4",
        "cube_cylinder",
        "shape *",
        "type",
        "meshSimplification asks for a simplified triangle mesh; MS4 keeps the full "
        "triangle mesh (it warns), add_usd falls back to a bounding box without "
        "fast_simplification",
        values=("8", "7"),
    ),
    Known(
        "actor-inertia",
        "add_usd",
        "test_geom_*",
        "body *",
        "inertia (world)",
        "A lone rigid body becomes an MS4 actor, and MS4's Newton backend ignores an "
        "actor's mass properties (M2a report, section 11 item 3, open); the loader "
        "gives the colliders densities that make the authored mass, so the inertia is "
        "the colliders' instead of the authored one (it warns)",
    ),
    Known(
        "add-usd-orphan-joint",
        "MS4",
        "boxes_hinged",
        "file",
        "add_usd",
        "The file has no ArticulationRootAPI; add_usd raises for its joint outside any "
        "articulation, MS4 builds the jointed bodies into an articulation and warns "
        "(design 3)",
    ),
]
"""Differences between MS4's and add_usd's models, with their reasons."""


@dataclass
class Difference:
    """One compared quantity outside its tolerance."""

    model: str
    element: str
    quantity: str
    ms4: str
    add_usd: str
    error: float
    tolerance: float
    known: Known | None = None


def _known(difference: Difference) -> Known | None:
    for known in KNOWN:
        if (
            fnmatch.fnmatchcase(difference.model, known.model)
            and fnmatch.fnmatchcase(difference.element, known.element)
            and fnmatch.fnmatchcase(difference.quantity, known.quantity)
            and fnmatch.fnmatchcase(difference.ms4, known.values[0])
            and fnmatch.fnmatchcase(difference.add_usd, known.values[1])
        ):
            return known
    return None


# --------------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------------- #
def _rotation() -> Any:
    from scipy.spatial.transform import (  # pyright: ignore[reportMissingTypeStubs]
        Rotation,
    )

    return Rotation


def _pxr() -> tuple[Any, Any, Any]:
    """usd-core's Usd, UsdGeom and UsdPhysics, untyped (its stubs are incomplete)."""
    from pxr import Usd, UsdGeom, UsdPhysics  # pyright: ignore[reportMissingTypeStubs]

    return Usd, UsdGeom, UsdPhysics


def relative(a: Any, b: Any, floor: float = 0.0) -> float:
    """Difference of two numbers, vectors or matrices relative to the larger norm (at
    least ``floor``); 0 when both are equal, also when both are infinite."""
    x: Array = np.asarray(a, dtype=np.float64)
    y: Array = np.asarray(b, dtype=np.float64)
    if x.shape != y.shape:
        return math.inf
    if np.array_equal(x, y):
        return 0.0
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        return math.inf
    scale = max(float(np.linalg.norm(x)), float(np.linalg.norm(y)), floor, 1e-300)
    return float(np.linalg.norm(x - y)) / scale


def _fmt(values: Any) -> str:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    return " ".join(f"{v:.6g}" for v in array)


def _frame(pose: Array) -> tuple[Array, Any]:
    """A Newton transform (position, xyzw quaternion) as a position and a rotation."""
    return np.asarray(pose[:3], dtype=np.float64), _rotation().from_quat(pose[3:7])


def _mul(a: tuple[Array, Any], b: tuple[Array, Any]) -> tuple[Array, Any]:
    return a[0] + a[1].apply(b[0]), a[1] * b[1]


def _pose_error(a: Array, b: Array) -> float:
    pa, ra = _frame(a)
    pb, rb = _frame(b)
    return max(float(np.abs(pa - pb).max()), float((ra.inv() * rb).magnitude()))


def _numpy(array: Any) -> Array:
    return np.asarray(array.numpy())


def _tail(label: str) -> str:
    """The link or actor name of an MS4 Newton label (``articulation/link``)."""
    return label.split("/", 1)[1] if "/" in label else label


def _suffix(name: str) -> str:
    """The prim path tail an MS4 name stands for (names join path elements with __)."""
    return "/" + name.replace("__", "/")


# --------------------------------------------------------------------------------- #
# Building the two models
# --------------------------------------------------------------------------------- #
@dataclass
class Ms4Model:
    model: Any
    parsed: ParsedUSDData
    sim: Any


def build_ms4(path: Path, strict: bool = True) -> Ms4Model:
    """Import a file with MS4's loader into a Newton model on the CPU."""
    from mani_skill.envs.scene import ManiSkillScene
    from mani_skill.sim.newton.sim import NewtonSim

    sim = NewtonSim(physics_device="cpu")
    scene = ManiSkillScene(physics_sim=sim, render_sim=sim)
    loader = scene.create_usd_loader()
    loader.strict = strict
    parsed = loader.parse(str(path))
    for builder in parsed["articulation_builders"]:
        builder.build()
    for builder in parsed["actor_builders"]:
        builder.build(builder.name)
    for builder in parsed["kinematic_actor_builders"]:
        builder.build_kinematic(builder.name)
    for builder in parsed["static_actor_builders"]:
        builder.build_static(builder.name)
    sim.compile_physical_scene()
    return Ms4Model(model=sim.model, parsed=parsed, sim=sim)


def build_add_usd(path: Path) -> Any:
    """Import a file with Newton's ``add_usd`` into a Newton model on the CPU."""
    import newton
    from newton import usd

    builder = newton.ModelBuilder()
    newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
    resolvers: list[Any] = [
        usd.SchemaResolverNewton(),
        usd.SchemaResolverPhysx(),
        usd.SchemaResolverMjc(),
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        builder.add_usd(  # pyright: ignore[reportUnknownMemberType]
            str(path), schema_resolvers=resolvers
        )
        return builder.finalize(device="cpu")


def forward(model: Any, joint_q: Array) -> Array:
    """Body poses of a Newton model for the coordinates ``joint_q``, in float64."""
    import newton
    import warp

    wp: Any = warp
    if model.joint_count == 0:
        return np.asarray(model.body_q.numpy(), dtype=np.float64).reshape(-1, 7)
    state = model.state()
    qd = wp.zeros(model.joint_dof_count, dtype=wp.float32, device="cpu")
    q = wp.array(np.asarray(joint_q, dtype=np.float32), dtype=wp.float32, device="cpu")
    newton.eval_fk(model, q, qd, state)
    return np.asarray(state.body_q.numpy(), dtype=np.float64).reshape(-1, 7)


def _is_free(model: Any, joint: int) -> bool:
    import newton

    return int(_numpy(model.joint_type)[joint]) == int(newton.JointType.FREE)


def reference_q(model: Any) -> Array:
    """The model's coordinates with every joint at zero except the free joints, which
    keep their initial poses."""
    q = np.asarray(model.joint_q.numpy(), dtype=np.float64).copy()
    starts = _numpy(model.joint_q_start)
    for joint in range(model.joint_count):
        if not _is_free(model, joint):
            q[int(starts[joint]) : int(starts[joint + 1])] = 0.0
    return q


# --------------------------------------------------------------------------------- #
# Matching
# --------------------------------------------------------------------------------- #
@dataclass
class Dof:
    coordinate: int
    """Index into joint_q (and, for these joints, joint_qd's offset is the same)."""
    dof: int
    """Index into the per-degree-of-freedom arrays."""
    linear: bool
    axis: Array
    """World direction at the reference configuration."""


@dataclass
class Match:
    """MS4's model matched to add_usd's: add_usd index to MS4 indices."""

    bodies: dict[int, list[int]] = field(default_factory=lambda: dict[int, list[int]]())
    """add_usd body: MS4 bodies whose sum it is; the last is the link it matches."""
    joints: dict[int, list[int]] = field(default_factory=lambda: dict[int, list[int]]())
    dofs: dict[int, tuple[Dof, Dof, float]] = field(
        default_factory=lambda: dict[int, tuple[Dof, Dof, float]]()
    )
    """add_usd dof index: its Dof, MS4's Dof and the sign between their coordinates."""
    free: list[tuple[int, int]] = field(default_factory=lambda: list[tuple[int, int]]())
    """Coordinate starts of matched free joints (add_usd, MS4)."""
    shapes: dict[int, int] = field(default_factory=lambda: dict[int, int]())


def _joint_of_child(model: Any) -> dict[int, int]:
    return {int(child): joint for joint, child in enumerate(_numpy(model.joint_child))}


def dofs_of(model: Any, joint: int, body_q: Array) -> list[Dof]:
    """A joint's degrees of freedom with their world axes at ``body_q``."""
    parent = int(_numpy(model.joint_parent)[joint])
    frame = (
        _frame(body_q[parent]) if parent >= 0 else (np.zeros(3), _rotation().identity())
    )
    frame = _mul(frame, _frame(_numpy(model.joint_X_p)[joint]))
    linear, angular = (int(v) for v in _numpy(model.joint_dof_dim)[joint])
    q_start = int(_numpy(model.joint_q_start)[joint])
    qd_start = int(_numpy(model.joint_qd_start)[joint])
    axes = _numpy(model.joint_axis)
    return [
        Dof(
            coordinate=q_start + i,
            dof=qd_start + i,
            linear=i < linear,
            axis=frame[1].apply(np.asarray(axes[qd_start + i], dtype=np.float64)),
        )
        for i in range(linear + angular)
    ]


def _shape_name(label: str) -> str:
    return label.rsplit("/", 1)[-1]


def _collision_shapes(model: Any) -> list[int]:
    import newton

    flags = _numpy(model.shape_flags)
    collide = int(newton.ShapeFlags.COLLIDE_SHAPES)
    return [s for s in range(model.shape_count) if int(flags[s]) & collide]


def match(
    name: str,
    ms4: Any,
    ms4_q: Array,
    other: Any,
    other_q: Array,
    differences: list[Difference],
) -> Match:
    """Match MS4's model to add_usd's; what does not match becomes a difference."""
    result = Match()
    labels = [str(label) for label in ms4.body_label]
    paths = [str(label) for label in other.body_label]
    for body, path in enumerate(paths):
        best: list[int] = []
        best_length = 0
        for candidate, label in enumerate(labels):
            suffix = _suffix(_tail(label))
            if path.endswith(suffix) or path == suffix[1:]:
                length = suffix.count("/")
                if length > best_length:
                    best, best_length = [candidate], length
                elif length == best_length:
                    best.append(candidate)
        if len(best) == 1:
            result.bodies[body] = best
        else:
            differences.append(
                Difference(name, f"body {path}", "matched", "", path, math.inf, 0.0)
            )
    matched = {chain[-1] for chain in result.bodies.values()}
    for body, label in enumerate(labels):
        if body not in matched and label != "__root__" and "__" not in _tail(label):
            differences.append(
                Difference(name, f"body {label}", "matched", label, "", math.inf, 0.0)
            )
    # Chains: an MS4 link's unmatched parents named <link>__<joint> belong to it.
    ms4_joint = _joint_of_child(ms4)
    ms4_parent = _numpy(ms4.joint_parent)
    for chain in result.bodies.values():
        while True:
            joint = ms4_joint.get(chain[0])
            if joint is None:
                break
            parent = int(ms4_parent[joint])
            if parent < 0 or parent in matched or "__" not in _tail(labels[parent]):
                break
            chain.insert(0, parent)
    ms4_body_q = forward(ms4, ms4_q)
    other_body_q = forward(other, other_q)
    other_joint = _joint_of_child(other)
    for body, chain in result.bodies.items():
        joint = other_joint.get(body)
        joints = [ms4_joint[b] for b in chain if b in ms4_joint]
        if joint is None:
            if joints:
                differences.append(
                    Difference(
                        name, f"body {paths[body]}", "joint", "jointed", "", math.inf, 0
                    )
                )
            continue
        result.joints[joint] = joints
        element = f"joint {other.joint_label[joint]}"
        if _is_free(other, joint) or any(_is_free(ms4, j) for j in joints):
            if len(joints) == 1 and _is_free(other, joint) and _is_free(ms4, joints[0]):
                result.free.append(
                    (
                        int(_numpy(other.joint_q_start)[joint]),
                        int(_numpy(ms4.joint_q_start)[joints[0]]),
                    )
                )
            else:
                differences.append(
                    Difference(name, element, "type (free)", "", "", math.inf, 0.0)
                )
            continue
        theirs = dofs_of(other, joint, other_body_q)
        ours = [d for j in joints for d in dofs_of(ms4, j, ms4_body_q)]
        used: set[int] = set()
        for dof in theirs:
            found = None
            for index, candidate in enumerate(ours):
                dot = float(np.dot(dof.axis, candidate.axis))
                if (
                    index not in used
                    and candidate.linear == dof.linear
                    and abs(abs(dot) - 1.0) <= AXIS_MATCH
                ):
                    found = (index, candidate, math.copysign(1.0, dot))
                    break
            if found is None:
                differences.append(
                    Difference(
                        name,
                        element,
                        "degree of freedom",
                        "",
                        f"{'linear' if dof.linear else 'angular'} {_fmt(dof.axis)}",
                        math.inf,
                        0.0,
                    )
                )
                continue
            used.add(found[0])
            result.dofs[dof.dof] = (dof, found[1], found[2])
        for index, candidate in enumerate(ours):
            if index not in used:
                kind = "linear" if candidate.linear else "angular"
                differences.append(
                    Difference(
                        name,
                        element,
                        "degree of freedom",
                        f"{kind} {_fmt(candidate.axis)}",
                        "",
                        math.inf,
                        0.0,
                    )
                )
    _match_shapes(name, ms4, other, result, differences)
    return result


def _match_shapes(
    name: str, ms4: Any, other: Any, result: Match, differences: list[Difference]
) -> None:
    """Match collision shapes by prim name within their (matched) body, in order."""
    ms4_owner = {b: theirs for theirs, chain in result.bodies.items() for b in chain}
    ms4_body = _numpy(ms4.shape_body)
    ours: dict[tuple[int, str], list[int]] = {}
    for shape in _collision_shapes(ms4):
        body = int(ms4_body[shape])
        owner = ms4_owner.get(body, -2) if body >= 0 else -1
        key = (owner, _shape_name(str(ms4.shape_label[shape])))
        ours.setdefault(key, []).append(shape)
    other_body = _numpy(other.shape_body)
    for shape in _collision_shapes(other):
        label = str(other.shape_label[shape])
        key = (int(other_body[shape]), _shape_name(label))
        candidates = ours.get(key, [])
        if candidates:
            result.shapes[shape] = candidates.pop(0)
        else:
            differences.append(
                Difference(name, f"shape {label}", "matched", "", label, math.inf, 0.0)
            )
    for (_, shape_name), shapes in ours.items():
        for _shape in shapes:
            differences.append(
                Difference(
                    name, f"shape {shape_name}", "matched", shape_name, "", math.inf, 0
                )
            )


# --------------------------------------------------------------------------------- #
# Comparisons
# --------------------------------------------------------------------------------- #
class _Comparer:
    def __init__(self, name: str, differences: list[Difference]) -> None:
        self.name = name
        self.differences = differences

    def check(
        self,
        element: str,
        quantity: str,
        ms4: Any,
        other: Any,
        error: float,
        tolerance: float,
    ) -> None:
        if error > tolerance:
            self.differences.append(
                Difference(
                    self.name,
                    element,
                    quantity,
                    _fmt(ms4),
                    _fmt(other),
                    error,
                    tolerance,
                )
            )


def _world_mass(
    model: Any, bodies: list[int], body_q: Array
) -> tuple[float, Array, Array]:
    """Mass, world centre of mass and world inertia about it of a set of bodies."""
    masses = _numpy(model.body_mass)
    coms = _numpy(model.body_com)
    inertias = _numpy(model.body_inertia)
    total = 0.0
    weighted = np.zeros(3)
    parts: list[tuple[float, Array, Array]] = []
    for body in bodies:
        position, rotation = _frame(body_q[body])
        mass = float(masses[body])
        centre = position + rotation.apply(np.asarray(coms[body], dtype=np.float64))
        matrix = rotation.as_matrix()
        inertia = matrix @ np.asarray(inertias[body], dtype=np.float64) @ matrix.T
        parts.append((mass, centre, inertia))
        total += mass
        weighted += mass * centre
    centre = weighted / total if total > 0 else np.zeros(3)
    inertia = np.zeros((3, 3))
    for mass, part_centre, part_inertia in parts:
        d = part_centre - centre
        inertia += part_inertia + mass * (float(d @ d) * np.eye(3) - np.outer(d, d))
    return total, centre, inertia


JOINT_ARRAYS = (
    ("limit lower", "joint_limit_lower"),
    ("limit upper", "joint_limit_upper"),
    ("limit stiffness", "joint_limit_ke"),
    ("limit damping", "joint_limit_kd"),
    ("armature", "joint_armature"),
    ("damping", "joint_damping"),
    ("friction", "joint_friction"),
    ("velocity limit", "joint_velocity_limit"),
    ("effort limit", "joint_effort_limit"),
    ("drive stiffness", "joint_target_ke"),
    ("drive damping", "joint_target_kd"),
    ("drive mode", "joint_target_mode"),
    ("spring stiffness", "joint_stiffness"),
    ("spring rest", "joint_rest_q"),
)


def compare_parameters(
    name: str,
    ms4: Any,
    ms4_q: Array,
    other: Any,
    other_q: Array,
    matched: Match,
    differences: list[Difference],
) -> None:
    """Masses, joint and drive settings, collision shapes and shape pairs."""
    compare = _Comparer(name, differences)
    parameter = IMPORT_MODEL["parameter"].value
    shape_tolerance = USD_IMPORT["shape"].value
    ms4_body_q = forward(ms4, ms4_q)
    other_body_q = forward(other, other_q)
    for body, chain in matched.bodies.items():
        element = f"body {other.body_label[body]}"
        mass, centre, inertia = _world_mass(other, [body], other_body_q)
        mass4, centre4, inertia4 = _world_mass(ms4, chain, ms4_body_q)
        compare.check(element, "mass", mass4, mass, relative(mass4, mass), parameter)
        compare.check(
            element,
            "centre of mass (world)",
            centre4,
            centre,
            relative(centre4, centre, LENGTH_FLOOR),
            parameter,
        )
        compare.check(
            element,
            "inertia (world)",
            inertia4,
            inertia,
            relative(inertia4, inertia),
            parameter,
        )
    arrays = {
        a: (_numpy(getattr(ms4, a)), _numpy(getattr(other, a))) for _, a in JOINT_ARRAYS
    }
    for dof, (theirs, ours, sign) in matched.dofs.items():
        joint = (
            int(np.searchsorted(_numpy(other.joint_qd_start), dof, side="right")) - 1
        )
        kind = "linear" if theirs.linear else "angular"
        element = (
            f"joint {other.joint_label[joint]} {kind} {_fmt(np.round(theirs.axis, 6))}"
        )
        for quantity, array_name in JOINT_ARRAYS:
            ours_array, theirs_array = arrays[array_name]
            # joint_rest_q has one entry per coordinate, the others one per dof.
            per_coordinate = array_name == "joint_rest_q"
            value = float(ours_array[ours.coordinate if per_coordinate else ours.dof])
            expected = float(
                theirs_array[theirs.coordinate if per_coordinate else theirs.dof]
            )
            if sign < 0 and array_name in ("joint_limit_lower", "joint_limit_upper"):
                other_name = (
                    "joint_limit_upper"
                    if array_name == "joint_limit_lower"
                    else "joint_limit_lower"
                )
                value = -float(arrays[other_name][0][ours.dof])
            if sign < 0 and array_name == "joint_rest_q":
                value = -value
            compare.check(
                element, quantity, value, expected, relative(value, expected), parameter
            )
    _compare_shapes(compare, ms4, other, matched, shape_tolerance, parameter)
    _compare_pairs(compare, ms4, other, matched)


SHAPE_MATERIALS = (
    ("friction", "shape_material_mu"),
    ("torsional friction", "shape_material_mu_torsional"),
    ("rolling friction", "shape_material_mu_rolling"),
    ("restitution", "shape_material_restitution"),
    ("margin", "shape_margin"),
    ("gap", "shape_gap"),
)


def _mesh_points(model: Any, shape: int) -> Array:
    """A mesh shape's vertices in its body's frame."""
    source = model.shape_source[shape]
    vertices = np.asarray(source.vertices, dtype=np.float64)
    vertices = vertices * np.asarray(_numpy(model.shape_scale)[shape], dtype=np.float64)
    position, rotation = _frame(_numpy(model.shape_transform)[shape])
    return position + rotation.apply(vertices)


def _box_corners(model: Any, shape: int) -> Array:
    half = np.asarray(_numpy(model.shape_scale)[shape], dtype=np.float64)
    signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
    position, rotation = _frame(_numpy(model.shape_transform)[shape])
    return position + rotation.apply(signs * half)


def _hausdorff(a: Array, b: Array) -> float:
    spatial: Any = importlib.import_module("scipy.spatial")
    tree = spatial.cKDTree
    return max(
        float(tree(b).query(a)[0].max(initial=0.0)),
        float(tree(a).query(b)[0].max(initial=0.0)),
    )


def _compare_shapes(
    compare: _Comparer,
    ms4: Any,
    other: Any,
    matched: Match,
    shape_tolerance: float,
    parameter: float,
) -> None:
    import newton

    geo = newton.GeoType
    ms4_types = _numpy(ms4.shape_type)
    other_types = _numpy(other.shape_type)
    ms4_scale = _numpy(ms4.shape_scale)
    other_scale = _numpy(other.shape_scale)
    ms4_pose = _numpy(ms4.shape_transform)
    other_pose = _numpy(other.shape_transform)
    materials = {
        a: (_numpy(getattr(ms4, a)), _numpy(getattr(other, a)))
        for _, a in SHAPE_MATERIALS
    }
    meshes = (int(geo.MESH), int(geo.CONVEX_MESH))
    for theirs, ours in matched.shapes.items():
        element = f"shape {other.shape_label[theirs]}"
        kind, kind4 = int(other_types[theirs]), int(ms4_types[ours])
        if kind != kind4:
            compare.check(
                element,
                "type",
                kind4,
                kind,
                math.inf,
                0.0,
            )
        elif kind in meshes:
            error = _hausdorff(_mesh_points(ms4, ours), _mesh_points(other, theirs))
            compare.check(element, "mesh vertices", "", "", error, shape_tolerance)
        elif kind == int(geo.BOX):
            compare.check(
                element,
                "size",
                np.sort(ms4_scale[ours]),
                np.sort(other_scale[theirs]),
                relative(np.sort(ms4_scale[ours]), np.sort(other_scale[theirs])),
                shape_tolerance,
            )
            error = _hausdorff(_box_corners(ms4, ours), _box_corners(other, theirs))
            compare.check(element, "corners", "", "", error, shape_tolerance)
        else:
            sizes = {int(geo.SPHERE): 1, int(geo.PLANE): 2}.get(kind, 2)
            if kind == int(geo.ELLIPSOID):
                sizes = 3
            compare.check(
                element,
                "size",
                ms4_scale[ours][:sizes],
                other_scale[theirs][:sizes],
                relative(ms4_scale[ours][:sizes], other_scale[theirs][:sizes]),
                shape_tolerance,
            )
            position, rotation = _frame(ms4_pose[ours])
            position0, rotation0 = _frame(other_pose[theirs])
            compare.check(
                element,
                "position",
                position,
                position0,
                float(np.abs(position - position0).max()),
                shape_tolerance,
            )
            if kind != int(geo.SPHERE):
                # Capsules, cylinders, cones and planes are symmetric about local z.
                axis, axis0 = rotation.apply([0, 0, 1]), rotation0.apply([0, 0, 1])
                if kind == int(geo.ELLIPSOID):
                    error = float((rotation.inv() * rotation0).magnitude())
                else:
                    error = float(np.arccos(np.clip(axis @ axis0, -1.0, 1.0)))
                compare.check(element, "axis", axis, axis0, error, shape_tolerance)
        for quantity, array_name in SHAPE_MATERIALS:
            ours_array, theirs_array = materials[array_name]
            value, expected = float(ours_array[ours]), float(theirs_array[theirs])
            compare.check(
                element, quantity, value, expected, relative(value, expected), parameter
            )


def _pairs(model: Any) -> set[frozenset[int]]:
    pairs = model.shape_contact_pairs
    if pairs is None:
        return set()
    return {frozenset(int(v) for v in pair) for pair in _numpy(pairs)}


def _compare_pairs(compare: _Comparer, ms4: Any, other: Any, matched: Match) -> None:
    """Whether each pair of matched collision shapes may touch."""
    to_ms4 = matched.shapes
    ms4_pairs = _pairs(ms4)
    other_pairs = _pairs(other)
    shapes = sorted(to_ms4)
    labels = [str(label) for label in other.shape_label]
    for i, a in enumerate(shapes):
        for b in shapes[i + 1 :]:
            theirs = frozenset((a, b)) in other_pairs
            ours = frozenset((to_ms4[a], to_ms4[b])) in ms4_pairs
            if theirs != ours:
                compare.differences.append(
                    Difference(
                        compare.name,
                        f"pair {labels[a]} {labels[b]}",
                        "collides",
                        str(ours),
                        str(theirs),
                        math.inf,
                        0.0,
                    )
                )


def compare_fk(
    name: str,
    ms4: Any,
    ms4_q: Array,
    other: Any,
    other_q: Array,
    matched: Match,
    samples: int,
    differences: list[Difference],
    one_per_joint: bool = False,
) -> float:
    """Largest difference of the matched links' world poses at random joint positions
    (within the limits add_usd reads, ±π or ±0.5 m when unlimited, and random poses of
    free joints); each body over the tolerance is a difference. With
    ``one_per_joint``, only one degree of freedom of each add_usd joint moves at a
    time, which leaves out the order of a joint's axes."""
    rng = np.random.default_rng(2)
    Rotation = _rotation()
    lower = _numpy(other.joint_limit_lower)
    upper = _numpy(other.joint_limit_upper)
    starts = _numpy(other.joint_qd_start)
    tolerance = IMPORT_MODEL["pose"].value
    worst: dict[int, float] = {}
    for _ in range(samples):
        q = other_q.copy()
        q4 = ms4_q.copy()
        moving = set(matched.dofs)
        if one_per_joint:
            joints: dict[int, list[int]] = {}
            for dof in matched.dofs:
                joint = int(np.searchsorted(starts, dof, side="right")) - 1
                joints.setdefault(joint, []).append(dof)
            moving = {int(rng.choice(dofs)) for dofs in joints.values()}
        for dof, (theirs, ours, sign) in matched.dofs.items():
            if dof not in moving:
                continue
            low, high = float(lower[dof]), float(upper[dof])
            if not (math.isfinite(low) and math.isfinite(high)) or high - low > 1e5:
                low, high = (-0.5, 0.5) if theirs.linear else (-math.pi, math.pi)
            value = float(rng.uniform(low, high))
            q[theirs.coordinate] = value
            q4[ours.coordinate] = sign * value
        for start, start4 in matched.free:
            pose = np.concatenate(
                [rng.uniform(-1.0, 1.0, 3), Rotation.random(random_state=rng).as_quat()]
            )
            q[start : start + 7] = pose
            q4[start4 : start4 + 7] = pose
        body_q = forward(other, q)
        body_q4 = forward(ms4, q4)
        for body, chain in matched.bodies.items():
            error = _pose_error(body_q4[chain[-1]], body_q[body])
            worst[body] = max(worst.get(body, 0.0), error)
    for body, error in worst.items():
        if error > tolerance:
            differences.append(
                Difference(
                    name,
                    f"body {other.body_label[body]}",
                    "pose (forward kinematics)",
                    "",
                    "",
                    error,
                    tolerance,
                )
            )
    return max(worst.values(), default=0.0)


# --------------------------------------------------------------------------------- #
# Consistency with the file
# --------------------------------------------------------------------------------- #
def file_poses(path: Path) -> dict[str, Array]:
    """World pose (position, xyzw quaternion; Z up) of every rigid body in the file."""
    Usd, UsdGeom, UsdPhysics = _pxr()
    Rotation = _rotation()
    stage: Any = Usd.Stage.Open(str(path))
    cache: Any = UsdGeom.XformCache()
    up = (
        Rotation.from_euler("x", 90, degrees=True)
        if str(UsdGeom.GetStageUpAxis(stage)) == "Y"
        else Rotation.identity()
    )
    mpu = float(UsdGeom.GetStageMetersPerUnit(stage)) or 1.0
    poses: dict[str, Array] = {}
    for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        matrix = np.array(cache.GetLocalToWorldTransform(prim), dtype=np.float64).T
        linear = matrix[:3, :3] / np.linalg.norm(matrix[:3, :3], axis=0)
        if np.linalg.det(linear) < 0:
            linear[:, 2] *= -1
        rotation = up * Rotation.from_matrix(linear)
        position = up.apply(matrix[:3, 3] * mpu)
        poses[str(prim.GetPath())] = np.concatenate([position, rotation.as_quat()])
    return poses


def file_joint_mismatch(path: Path) -> float:
    """How far apart, in the file itself, the two frames of a joint are at rest: body0's
    pose times localPos0 and localRot0 against body1's times localPos1 and localRot1
    (meters or radians). A file whose joints do not meet cannot be consistent with any
    importer at zero joint positions."""
    Usd, UsdGeom, UsdPhysics = _pxr()
    Rotation = _rotation()
    stage: Any = Usd.Stage.Open(str(path))
    cache: Any = UsdGeom.XformCache()
    mpu = float(UsdGeom.GetStageMetersPerUnit(stage)) or 1.0
    worst = 0.0
    for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdPhysics.Joint):
            continue
        joint: Any = UsdPhysics.Joint(prim)
        ends: list[Array] = []
        rotations: list[Any] = []
        for relationship, attribute, orientation in (
            (joint.GetBody0Rel(), joint.GetLocalPos0Attr(), joint.GetLocalRot0Attr()),
            (joint.GetBody1Rel(), joint.GetLocalPos1Attr(), joint.GetLocalRot1Attr()),
        ):
            matrix = np.eye(4)
            targets = relationship.GetTargets()
            if targets:
                target = stage.GetPrimAtPath(targets[0])
                if target.IsValid() and target.IsA(UsdGeom.Xformable):
                    matrix = np.array(
                        cache.GetLocalToWorldTransform(target), dtype=np.float64
                    ).T
            local = attribute.Get()
            point = np.append(np.asarray(local if local is not None else (0, 0, 0)), 1)
            ends.append((matrix @ point)[:3] * mpu)
            linear = matrix[:3, :3] / np.linalg.norm(matrix[:3, :3], axis=0)
            if np.linalg.det(linear) < 0:
                linear[:, 2] *= -1
            quaternion = orientation.Get()
            local_rotation = (
                Rotation.from_quat([*quaternion.GetImaginary(), quaternion.GetReal()])
                if quaternion is not None
                else Rotation.identity()
            )
            rotations.append(Rotation.from_matrix(linear) * local_rotation)
        worst = max(
            worst,
            float(np.linalg.norm(ends[0] - ends[1])),
            float((rotations[0].inv() * rotations[1]).magnitude()),
        )
    return worst


def initial_q(built: Ms4Model) -> Array:
    """MS4's coordinates at the file's initial joint positions."""
    model = built.model
    q = np.asarray(model.joint_q.numpy(), dtype=np.float64).copy()
    starts = _numpy(model.joint_q_start)
    positions: dict[str, float] = {}
    for values in built.parsed["initial_joint_positions"].values():
        positions.update(values)
    for joint, label in enumerate(model.joint_label):
        if "/" not in str(label) or _is_free(model, joint):
            continue
        names = str(label).split("/", 1)[1].split("+")
        start = int(starts[joint])
        for index, joint_name in enumerate(names):
            if joint_name in positions and start + index < int(starts[joint + 1]):
                q[start + index] = positions[joint_name]
    return q


def consistency(path: Path, built: Ms4Model) -> tuple[float, str]:
    """Largest distance between where MS4's model puts a link at the file's initial
    joint positions and where the file puts its body, and that body."""
    poses = file_poses(path)
    body_q = forward(built.model, initial_q(built))
    worst, where = 0.0, ""
    for body, label in enumerate(built.model.body_label):
        suffix = _suffix(_tail(str(label)))
        paths = [p for p in poses if p.endswith(suffix)]
        if len(paths) != 1:
            continue
        error = _pose_error(body_q[body], poses[paths[0]])
        if error > worst:
            worst, where = error, paths[0]
    return worst, where


# --------------------------------------------------------------------------------- #
# Oracle 2
# --------------------------------------------------------------------------------- #
@dataclass
class FileResult:
    file: UsdFile
    structure: dict[str, tuple[int, int]]
    """Counts (MS4, add_usd): bodies, joints, coordinates, collision shapes."""
    fk: float
    fk_one_per_joint: float
    """FK with one degree of freedom of each joint moving at a time."""
    consistency: float
    consistency_body: str
    file_mismatch: float
    """The file's own largest joint mismatch (``file_joint_mismatch``)."""
    differences: list[Difference]
    seconds: float


def _counts(model: Any) -> tuple[int, int, int, int]:
    root = sum(1 for label in model.body_label if str(label) == "__root__")
    return (
        model.body_count - root,
        model.joint_count - root,
        model.joint_coord_count,
        len(_collision_shapes(model)),
    )


def check_file(file: UsdFile, suite: Suite = "quick") -> FileResult:
    start = time.perf_counter()
    path = file.path()
    built = build_ms4(path)
    ms4 = built.model
    differences: list[Difference] = []
    worst, body = consistency(path, built)
    fk = fk_one = 0.0
    try:
        other = build_add_usd(path)
    except ValueError as error:
        message = f"{type(error).__name__}: {error}"
        differences.append(
            Difference(file.name, "file", "add_usd", "", message[:100], math.inf, 0.0)
        )
        other = None
    if other is not None:
        ms4_q, other_q = reference_q(ms4), reference_q(other)
        matched = match(file.name, ms4, ms4_q, other, other_q, differences)
        compare_parameters(file.name, ms4, ms4_q, other, other_q, matched, differences)
        fk = compare_fk(
            file.name,
            ms4,
            ms4_q,
            other,
            other_q,
            matched,
            FK_SAMPLES[suite],
            differences,
        )
        fk_one = compare_fk(
            file.name,
            ms4,
            ms4_q,
            other,
            other_q,
            matched,
            FK_SAMPLES[suite],
            [],
            one_per_joint=True,
        )
    for difference in differences:
        difference.known = _known(difference)
    theirs = _counts(other) if other is not None else (0, 0, 0, 0)
    structure: dict[str, tuple[int, int]] = dict(
        zip(
            ("bodies", "joints", "coordinates", "collision shapes"),
            zip(_counts(ms4), theirs, strict=True),
            strict=True,
        )
    )
    built.sim.close()
    return FileResult(
        file=file,
        structure=structure,
        fk=fk,
        fk_one_per_joint=fk_one,
        consistency=worst,
        consistency_body=body,
        file_mismatch=file_joint_mismatch(path),
        differences=differences,
        seconds=time.perf_counter() - start,
    )


def run(context: Context) -> Section:
    from benchmarks.report import Check, Section

    results = [check_file(file, context.suite) for file in NEWTON_FILES]
    checks: list[Check] = []
    tolerance = USD_IMPORT["consistency"].value
    worst = max(results, key=lambda r: r.consistency)
    over = [r for r in results if r.consistency > tolerance]
    # A file whose own joints do not meet explains its inconsistency.
    unexplained = [r for r in over if r.file_mismatch <= tolerance]
    detail = (
        f"{len(results)} files; worst {worst.consistency:.3g} m or rad "
        f"({worst.file.name} {worst.consistency_body}; tolerance {tolerance:g})"
    )
    if over:
        detail += f"; {len(over)} over, {len(unexplained)} with joints that meet"
    checks.append(
        Check(
            name="USD consistency with the file",
            status="exceeds" if over else "pass",
            detail=detail,
            explained_by=EXPLAINED if over and not unexplained else "",
        )
    )
    found = [d for r in results for d in r.differences]
    unknown = [d for d in found if d.known is None]
    detail = f"{len(found)} differences, {len(unknown)} unexplained"
    if unknown:
        detail += ": " + "; ".join(
            f"{d.model} {d.element} {d.quantity}" for d in unknown[:5]
        )
    checks.append(
        Check(
            name="USD oracle 2: MS4 against add_usd",
            status="exceeds" if found else "pass",
            detail=detail,
            explained_by=EXPLAINED if found and not unknown else "",
        )
    )
    # The forward kinematics differences are all the order of merged joints' axes:
    # with one axis of each joint moving, every matched link agrees.
    pose = IMPORT_MODEL["pose"].value
    one = max(results, key=lambda r: r.fk_one_per_joint)
    checks.append(
        Check(
            name="USD forward kinematics, one axis of each joint moving",
            status="pass" if one.fk_one_per_joint <= pose else "exceeds",
            detail=f"worst {one.fk_one_per_joint:.3g} ({one.file.name}; "
            f"tolerance {pose:g})",
        )
    )
    return Section(
        title="USD import", checks=checks, markdown=_markdown(results, context.suite)
    )


EXPLAINED = "USD import, known differences"


def _markdown(results: list[FileResult], suite: Suite) -> str:
    lines = [
        (__doc__ or "").strip(),
        "",
        f"Forward kinematics: {FK_SAMPLES[suite]} random joint positions per file. "
        "Counts are MS4 / add_usd.",
        "",
        "| File | Bodies | Joints | Coordinates | Collision shapes | FK | FK, one axis "
        "per joint | Consistency | File's joint mismatch | Differences | Seconds |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for result in results:
        counts = [f"{a} / {b}" for a, b in result.structure.values()]
        keys: dict[str, int] = {}
        for difference in result.differences:
            key = difference.known.key if difference.known else "unexplained"
            keys[key] = keys.get(key, 0) + 1
        summary = ", ".join(f"{k} {n}" for k, n in sorted(keys.items())) or "none"
        lines.append(
            f"| {result.file.name} | {' | '.join(counts)} | {result.fk:.3g} | "
            f"{result.fk_one_per_joint:.3g} | "
            f"{result.consistency:.3g} | {result.file_mismatch:.3g} | {summary} | "
            f"{result.seconds:.1f} |"
        )
    tolerance = USD_IMPORT["consistency"].value
    over = [r for r in results if r.consistency > tolerance]
    if over:
        mismatches = ", ".join(
            f"{r.file.name} {r.consistency:.3g} (its joints {r.file_mismatch:.3g})"
            for r in over
        )
        lines += [
            "",
            f"Consistency over its tolerance: {mismatches}. A file's joint mismatch is "
            "how far apart, in the file, each joint's two frames are at rest (meters "
            "or radians); where they do not meet, no importer can place every body "
            "where the file does.",
        ]
    lines += [
        "",
        f"### {EXPLAINED}",
        "",
        "| Key | Right | File | Element | Quantity | Values (MS4, add_usd) | Reason |",
        "|---|---|---|---|---|---|---|",
    ]
    for known in KNOWN:
        values = ", ".join(known.values)
        lines.append(
            f"| {known.key} | {known.right} | {known.model} | {known.element} | "
            f"{known.quantity} | {values} | {known.reason} |"
        )
    unknown = [d for r in results for d in r.differences if d.known is None]
    if unknown:
        lines += [
            "",
            "### Unexplained differences",
            "",
            "| File | Element | Quantity | MS4 | add_usd | Error | Tolerance |",
            "|---|---|---|---|---|---|---|",
        ]
        for d in unknown:
            lines.append(
                f"| {d.model} | {d.element} | {d.quantity} | {d.ms4} | {d.add_usd} | "
                f"{d.error:.3g} | {d.tolerance:g} |"
            )
    return "\n".join(lines) + "\n"
