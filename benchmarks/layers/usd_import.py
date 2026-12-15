"""USD import: the consistency check and oracles 2 and 3 of the USD import design
(section 5).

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

- Oracle 3: robots MS4 loads from URDF or MJCF (A), converted to USD by Newton's
  converters and loaded by MS4's USD loader (B). Both are built on Newton and compared
  as the MjModels SolverMuJoCo steps, with the MJCF import's comparison: structure,
  masses, joints, geoms, which shapes may touch; and MuJoCo trajectories under the same
  joint forces, held to the MJCF import's float32 control group. Every difference is in
  ``CROSS_KNOWN``, with whether A or B is the faithful model, or a loader bug.
"""

from __future__ import annotations

import copy
import fnmatch
import importlib
import math
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

import numpy as np

from benchmarks.common.model_scores import parameter_scores, trajectory_scores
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
    condition: str = ""
    """Oracle 3 only: a check of ``CONDITIONS`` the difference must also pass, the
    evidence for the reason."""


_MJC_ACTUATOR = (
    "MS4 turns an MjcActuator into its joint's drive, as the MJCF loader does (a motor "
    "becomes an effort drive whose force limit is gear times the control range); "
    "add_usd keeps it as a separate MuJoCo actuator for SolverMuJoCo and leaves the "
    "joint without a drive. The same actuator either way"
)
KNOWN: list[Known] = [
    Known(
        "unbound-friction",
        "both",
        "*",
        "shape *",
        "friction",
        "Without a bound physics material, MS4 uses its default friction of 0.3 "
        "and add_usd uses Newton's default of 1. The USD has no material to import.",
        values=("0.3", "1"),
    ),
    Known(
        "physx-limit-damping-only",
        "MS4",
        "ant",
        "joint *",
        "limit stiffness",
        "Ant authors positive PhysX limit damping only, so the unauthored limit "
        "stiffness takes the PhysxLimitAPI default of zero. add_usd inserts Newton's "
        "default joint_limit_ke of 10000. Both import the angular damping in SI units.",
        values=("0", "10000"),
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
        "add_usd merges the joints between two bodies into one D6 joint in the order "
        "UsdPhysics' parser lists them, sorted by prim path (abdomen_y before "
        "abdomen_z; hips x, y, z; ankles x, y); MS4 keeps the order of the prims on "
        "the stage (abdomen_z before abdomen_y; hips x, z, y; ankles y, x), which is "
        "MuJoCo's order in the original model. With one axis of each merged joint "
        "moving at a time the two agree (pinned in tests/parity/test_usd_import.py)",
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


def _known(difference: Difference, stage: Any) -> Known | None:
    for known in KNOWN:
        if (
            fnmatch.fnmatchcase(difference.model, known.model)
            and fnmatch.fnmatchcase(difference.element, known.element)
            and fnmatch.fnmatchcase(difference.quantity, known.quantity)
            and fnmatch.fnmatchcase(difference.ms4, known.values[0])
            and fnmatch.fnmatchcase(difference.add_usd, known.values[1])
        ):
            if known.key == "unbound-friction":
                shade: Any = importlib.import_module("pxr.UsdShade")

                prim = stage.GetPrimAtPath(difference.element.removeprefix("shape "))
                if (
                    not prim
                    or shade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")[0]
                ):
                    continue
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


def consistency(path: Path, built: Ms4Model) -> tuple[float, str]:
    """Largest distance between where MS4's model puts a link at the file's initial
    joint positions and where the file puts its body, and that body."""
    poses = file_poses(path)
    body_q = forward(built.model, _numpy(built.model.joint_q))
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
    Usd, _, _ = _pxr()
    stage = Usd.Stage.Open(str(path))
    for difference in differences:
        difference.known = _known(difference, stage)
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


# --------------------------------------------------------------------------------- #
# Oracle 3: the same robot read from URDF or MJCF and from USD
# --------------------------------------------------------------------------------- #
REPO = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class CrossFormatModel:
    """A robot in its own format and converted to USD by Newton's converters
    (``benchmarks/usd-convert-env``)."""

    name: str
    source: str
    usd: str
    contact: bool
    """Whether the robot also runs a trajectory on the ground."""


CROSS_FORMAT = [
    CrossFormatModel(
        "panda",
        "mani_skill/assets/robots/panda/panda_v2.urdf",
        "tests/assets/usd/converted/panda/panda.usda",
        contact=False,
    ),
    CrossFormatModel(
        "ant",
        "tests/assets/mjcf/ms3/ant.xml",
        "tests/assets/usd/converted/ant/ant.usda",
        contact=True,
    ),
    CrossFormatModel(
        "humanoid",
        "tests/assets/mjcf/ms3/humanoid.xml",
        "tests/assets/usd/converted/humanoid/humanoid.usda",
        contact=True,
    ),
]

_FLOAT_ORIENT = (
    "mujoco-usd-converter writes orientations as float quaternions (quatf), and USD "
    "turns a quaternion into a rotation by the arccosine of its real part: rounding "
    "the real part 0.999998 of the humanoid's 0.004 rad lower waist and pelvis tilts to "
    "float makes them 0.0040265 rad, 2.6e-5 rad more (the converter's joint frames "
    "follow the rounded bodies, so the file is consistent). MS4 reads the transforms "
    "as USD evaluates them, as add_usd does. The difference goes away when B gets A's "
    "body and joint frames"
)
_EMPTY_LINKS = (
    "The URDF's links without mass, inertia or geometry (frames for the hand's tool "
    "center point, flange and finger pads) are plain Xforms in the converted file, "
    "not rigid bodies, so the USD has no such bodies, and the hand hangs from link 7"
)
_SRDF = (
    "MS4's URDF loader also reads the robot's SRDF, whose disable_collisions pairs "
    "urdf-usd-converter does not convert; every such pair is in the SRDF"
)
_WELDS = (
    "MuJoCo never collides a body with its parent, counting welded bodies as one: the "
    "hand, welded to the lower arm, never touches the upper arm, nor the head, welded "
    "to the torso, the torso's children; MS4's MJCF loader does the same. The "
    "converter writes the welds as fixed joints, and UsdPhysics filters only the two "
    "bodies of a joint"
)
_NAMES = "Names only: the converter names the joint differently"
CROSS_KNOWN: list[Known] = [
    *(
        Known(
            "converter-float-orient",
            "A",
            "humanoid",
            "*",
            quantity,
            _FLOAT_ORIENT,
            condition="frames",
        )
        for quantity in ("* (world)", "centre of mass")
    ),
    *(
        Known(
            "converter-empty-links",
            "A",
            "panda",
            f"* *{link}",
            "present",
            _EMPTY_LINKS,
            ("yes", "no"),
        )
        for link in ("panda_link8", "panda_hand_tcp", "panda_*finger_pad")
    ),
    Known(
        "converter-empty-links",
        "A",
        "panda",
        "link panda_hand",
        "parent",
        _EMPTY_LINKS,
        ("panda_link8", "panda_link7"),
    ),
    Known(
        "converter-srdf",
        "A",
        "panda",
        "pair *",
        "collides",
        _SRDF,
        ("no", "yes"),
        condition="srdf",
    ),
    Known(
        "converter-urdf-effort",
        "A",
        "panda",
        "joint *",
        "actuator (velocity)",
        "urdf-usd-converter writes a joint's URDF effort limit as urdf:limit:effort, "
        "without a PhysicsDriveAPI, so the converted joint has no drive; MS4's URDF "
        "loader gives it a velocity drive with zero gains limited to the effort, which "
        "applies no force until a controller sets gains",
        ("yes", "none"),
    ),
    Known(
        "converter-weld-filter",
        "A",
        "humanoid",
        "pair *",
        "collides",
        _WELDS,
        ("no", "yes"),
    ),
    Known(
        "converter-names",
        "both",
        "panda",
        "link panda_link0",
        "joint name",
        "urdf-usd-converter names the fixed joint to the world root_joint; MS4's URDF "
        "loader names it after the root link",
        ("panda_link0_root_joint", "root_joint"),
    ),
    Known(
        "converter-names",
        "both",
        "*",
        "link torso",
        "joint name",
        "mujoco-usd-converter writes no joint for a free body, and MS4 names the free "
        "joint it adds <body>_root; MS4's MJCF loader keeps the MJCF's name",
        ("root", "torso_root"),
    ),
    Known(
        "converter-names",
        "both",
        "humanoid",
        "link *",
        "joint name",
        _NAMES,
        ("*_knee", "*_knee_1"),
    ),
    Known(
        "converter-names",
        "both",
        "humanoid",
        "link *",
        "joint name",
        _NAMES,
        ("*_fixed", "*__PhysicsFixedJoint"),
    ),
]


@dataclass
class Built:
    """A file built by MS4 on Newton, with the MjModel SolverMuJoCo steps."""

    sim: Any
    solver: Any
    model: Any
    mj: Any
    links: list[str]
    """Link (or actor) name of every Newton body."""


def build_file(path: Path) -> Built:
    """Build a URDF, MJCF or USD file with MS4's loader on Newton, on the CPU."""
    from mani_skill.envs.scene import ManiSkillScene
    from mani_skill.sim.newton.sim import NewtonSim

    sim = NewtonSim(physics_device="cpu")
    scene = ManiSkillScene(physics_sim=sim, render_sim=sim)
    if path.suffix == ".urdf":
        loader: Any = scene.create_urdf_loader()
    elif path.suffix == ".xml":
        loader = scene.create_mjcf_loader()
    else:
        loader = scene.create_usd_loader()
    parsed: Any = loader.parse(str(path))
    for builder in parsed["articulation_builders"]:
        builder.build()
    for builder in parsed.get("actor_builders", []):
        builder.build(builder.name)
    for builder in parsed.get("kinematic_actor_builders", []):
        builder.build_kinematic(builder.name)
    for builder in parsed.get("static_actor_builders", []):
        builder.build_static(builder.name)
    sim.compile_physical_scene()
    solver: Any = sim._solver  # pyright: ignore[reportPrivateUsage]
    m = solver.mj_model
    # SolverMuJoCo zeroes margins in its CPU MjModel for MuJoCo's native CCD and
    # restores them in the MuJoCo Warp model it steps; compare what it steps (as the
    # MJCF import checks do).
    for name in ("geom_margin", "geom_gap", "jnt_margin"):
        runtime = np.asarray(getattr(solver.mjw_model, name).numpy(), dtype=np.float64)
        getattr(m, name)[:] = runtime.reshape(-1, len(getattr(m, name)))[0]
    links = [_tail(str(label)) for label in sim.model.body_label]
    return Built(sim=sim, solver=solver, model=sim.model, mj=m, links=links)


def _mj_keys(built: Built) -> tuple[dict[str, int], dict[tuple[str, int], int]]:
    """MjModel bodies by link name and joints by (child link, axis)."""
    m, model = built.mj, built.model
    body_to_newton = _numpy(built.solver.mjc_body_to_newton)[0]
    bodies: dict[str, int] = {}
    for body in range(1, m.nbody):
        newton_body = int(body_to_newton[body])
        if newton_body >= 0:
            bodies[built.links[newton_body]] = body
    joint_to_dof = _numpy(built.solver.mjc_jnt_to_newton_dof)[0]
    qd_start = _numpy(model.joint_qd_start)
    child = _numpy(model.joint_child)
    joints: dict[tuple[str, int], int] = {}
    for joint in range(m.njnt):
        dof = int(joint_to_dof[joint])
        if dof < 0:
            continue
        newton_joint = int(np.searchsorted(qd_start, dof, side="right")) - 1
        # The map gives a free joint's last degree of freedom.
        axis = 0 if int(m.jnt_type[joint]) == 0 else dof - int(qd_start[newton_joint])
        joints[(built.links[int(child[newton_joint])], axis)] = joint
    return bodies, joints


def _owned_geoms(built: Built) -> dict[str, list[int]]:
    """MjModel geoms by the link (or "" for the world) whose shape they are."""
    geom_to_shape = _numpy(built.solver.mjc_geom_to_newton_shape)[0]
    shape_body = _numpy(built.model.shape_body)
    owned: dict[str, list[int]] = {}
    for geom in range(built.mj.ngeom):
        shape = int(geom_to_shape[geom])
        body = int(shape_body[shape]) if shape >= 0 else -1
        owned.setdefault(built.links[body] if body >= 0 else "", []).append(geom)
    return owned


def cross_match(a: Built, b: Built) -> Any:
    """``mjcf_import.Converted`` of B's MjModel matched to A's: bodies by link name,
    joints by their child link and axis, geoms on each link by type and position."""
    from benchmarks.layers import mjcf_import

    mujoco = mjcf_import._mujoco()  # pyright: ignore[reportPrivateUsage]
    converted = mjcf_import.Converted(importer="USD", model=b.mj, newton_model=b.model)
    bodies_a, joints_a = _mj_keys(a)
    bodies_b, joints_b = _mj_keys(b)
    body_to_newton = _numpy(b.solver.mjc_body_to_newton)[0]
    for name, body in bodies_a.items():
        if name in bodies_b:
            converted.bodies[body] = [bodies_b[name]]
            converted.newton_bodies[body] = int(body_to_newton[bodies_b[name]])
    for key, joint in joints_a.items():
        if key in joints_b:
            converted.joints[joint] = joints_b[key]
    data: list[Any] = []
    for built in (a, b):
        d = mujoco.MjData(built.mj)
        d.qpos[:] = built.mj.qpos0
        mujoco.mj_kinematics(built.mj, d)
        data.append(d)
    geoms_b = _owned_geoms(b)
    geom_to_shape = _numpy(b.solver.mjc_geom_to_newton_shape)[0]
    for owner, geoms in _owned_geoms(a).items():
        free = list(geoms_b.get(owner, []))
        for geom in geoms:
            if not free:
                break

            def distance(other: int, geom: int = geom) -> tuple[bool, float]:
                same = int(a.mj.geom_type[geom]) == int(b.mj.geom_type[other])
                gap = float(
                    np.linalg.norm(
                        np.asarray(data[0].geom_xpos[geom])
                        - np.asarray(data[1].geom_xpos[other])
                    )
                )
                return (not same, gap)

            best = min(free, key=distance)
            free.remove(best)
            converted.geoms[geom] = best
            converted.newton_shapes[geom] = int(geom_to_shape[best])
    return converted


def cross_structure(name: str, a: Built, b: Built) -> list[Any]:
    """Links, their parents, joints and the order of the coordinates, which must be the
    same in both models."""
    from benchmarks.layers import mjcf_import

    found: list[Any] = []

    def add(element: str, quantity: str, ours: str, theirs: str) -> None:
        found.append(
            mjcf_import.Difference(
                "USD", name, element, quantity, ours, theirs, math.inf, 0.0
            )
        )

    def tree(built: Built) -> dict[str, tuple[str, str, int, int]]:
        """Link: (parent link, joint name, joint type, coordinates)."""
        model = built.model
        parent, child = _numpy(model.joint_parent), _numpy(model.joint_child)
        types, starts = _numpy(model.joint_type), _numpy(model.joint_q_start)
        links: dict[str, tuple[str, str, int, int]] = {}
        for joint in range(model.joint_count):
            link = built.links[int(child[joint])]
            if link == "__root__":
                continue
            up = built.links[int(parent[joint])] if int(parent[joint]) >= 0 else ""
            width = int(starts[joint + 1]) - int(starts[joint])
            label = _tail(str(model.joint_label[joint]))
            links[link] = (up, label, int(types[joint]), width)
        return links

    tree_a, tree_b = tree(a), tree(b)
    for link in tree_a.keys() | tree_b.keys():
        if link not in tree_b or link not in tree_a:
            add(
                f"link {link}",
                "present",
                *(("yes", "no") if link in tree_a else ("no", "yes")),
            )
            continue
        for index, quantity in enumerate(
            ("parent", "joint name", "joint type", "coordinates")
        ):
            ours, theirs = tree_a[link][index], tree_b[link][index]
            if ours != theirs:
                add(f"link {link}", quantity, str(ours), str(theirs))
    common = [link for link in tree_a if link in tree_b]
    order_b = [link for link in tree_b if link in tree_a]
    if common != order_b:
        add("links", "order", " ".join(common), " ".join(order_b))
    return found


def cross_compare(name: str, a: Built, b: Built, converted: Any) -> list[Any]:
    """mjcf_import's MjModel comparison of B against A, held to the cross-format
    tolerance, with the contact pairs compared as Newton's of the two models and the
    velocity limits, which only Newton's models have."""
    from benchmarks.layers import mjcf_import

    base: Any = mjcf_import._Comparer  # pyright: ignore[reportPrivateUsage]
    tolerance = USD_IMPORT["cross-format"].value

    class Comparer(base):
        parameter_tolerance = tolerance
        pose_tolerance = tolerance

        def pairs(self) -> None:
            _cross_pairs(self, a, b, converted)

    comparer: Any = Comparer(name, a.mj, converted)
    found: list[Any] = comparer.run()
    _velocity_limits(comparer, a, b, converted)
    # A capsule turned end over end, or a box by a half turn about one of its axes, is
    # the same shape: compare orientations up to the shape's symmetry.
    geoms = {f"geom {mjcf_import.geom_label(a.mj, g)}": g for g in range(a.mj.ngeom)}
    kept: list[Any] = []
    for difference in found:
        geom = geoms.get(difference.element)
        if difference.quantity == "orientation (world)" and geom is not None:
            error = _symmetric_orientation(
                int(a.mj.geom_type[geom]),
                np.asarray(comparer.d0.geom_xmat[geom]).reshape(3, 3),
                np.asarray(comparer.d.geom_xmat[converted.geoms[geom]]).reshape(3, 3),
            )
            if error <= tolerance:
                continue
            difference.error = error
        kept.append(difference)
    return kept


MJ_PLANE, MJ_CAPSULE, MJ_ELLIPSOID, MJ_CYLINDER, MJ_BOX = 0, 3, 4, 5, 6
_HALF_TURNS = [np.diag(d) for d in ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1))]


def _symmetric_orientation(kind: int, a: Array, b: Array) -> float:
    """The largest difference of two world orientations (rotation matrices) of a geom
    up to its shape's symmetry: a plane's normal, a capsule's or cylinder's axis either
    way round, a box's or ellipsoid's axes up to half turns about them."""
    if kind == MJ_PLANE:
        return float(np.abs(a[:, 2] - b[:, 2]).max())
    if kind in (MJ_CAPSULE, MJ_CYLINDER):
        return min(
            float(np.abs(a[:, 2] - b[:, 2]).max()),
            float(np.abs(a[:, 2] + b[:, 2]).max()),
        )
    if kind in (MJ_BOX, MJ_ELLIPSOID):
        return min(float(np.abs(a @ turn - b).max()) for turn in _HALF_TURNS)
    return float(np.abs(a - b).max())


def _shape_names(built: Built) -> list[str]:
    return [_tail(str(label)) for label in built.model.shape_label]


def _cross_pairs(comparer: Any, a: Built, b: Built, converted: Any) -> None:
    """Which collision shapes may touch, as Newton's contact pairs say."""
    to_shape_a = _numpy(a.solver.mjc_geom_to_newton_shape)[0]
    shapes = {
        int(to_shape_a[geom]): shape for geom, shape in converted.newton_shapes.items()
    }
    shape_body = _numpy(a.model.shape_body)
    names = [
        f"{a.links[int(shape_body[shape])] if int(shape_body[shape]) >= 0 else ''}/{name}"
        for shape, name in enumerate(_shape_names(a))
    ]

    def pairs(model: Any) -> set[frozenset[int]]:
        raw = model.shape_contact_pairs
        if raw is None:
            return set()
        return {frozenset(int(s) for s in pair) for pair in _numpy(raw)}

    ours = {
        frozenset(shapes[s] for s in pair)
        for pair in pairs(a.model)
        if all(s in shapes for s in pair)
    }
    theirs = {pair for pair in pairs(b.model) if pair <= set(shapes.values())}
    back = {shape: original for original, shape in shapes.items()}
    for pair in sorted(ours ^ theirs, key=lambda p: sorted(p)):
        label = " / ".join(sorted(names[back[s]] for s in pair))
        collides = pair in ours
        comparer.add(
            f"pair {label}",
            "collides",
            "yes" if collides else "no",
            "no" if collides else "yes",
            math.inf,
            0.0,
        )


def _velocity_limits(comparer: Any, a: Built, b: Built, converted: Any) -> None:
    """Joint velocity limits, which only Newton's model has."""
    from benchmarks.layers import mjcf_import

    dof_a = _numpy(a.solver.mjc_jnt_to_newton_dof)[0]
    dof_b = _numpy(b.solver.mjc_jnt_to_newton_dof)[0]
    limit_a = _numpy(a.model.joint_velocity_limit)
    limit_b = _numpy(b.model.joint_velocity_limit)
    for joint, other in converted.joints.items():
        if int(a.mj.jnt_type[joint]) == 0:
            continue
        comparer.number(
            f"joint {mjcf_import.joint_label(a.mj, joint)}",
            "velocity limit",
            float(limit_a[int(dof_a[joint])]),
            float(limit_b[int(dof_b[other])]),
        )


@dataclass
class CrossTrajectory:
    contact: bool
    seconds: float
    deviation: float
    control: float
    tolerance: float
    adjusted: float
    """Deviation of B with A's kinematic frames (``cross_adjusted``)."""


@dataclass
class CrossResult:
    model: CrossFormatModel
    structure: list[Any]
    differences: list[Any]
    """Structure and parameter differences (``mjcf_import.Difference``)."""
    trajectories: list[CrossTrajectory]
    seconds: float


def cross_trajectories(
    model: CrossFormatModel, a: Built, converted: Any, suite: Suite
) -> list[CrossTrajectory]:
    """MuJoCo trajectories (float64, MuJoCo C) of the two MjModels under the same
    joint forces, with mjcf_import's float32 control group as the tolerance."""
    from benchmarks.layers import mjcf_import
    from benchmarks.tolerances import IMPORT_TRAJECTORY_FACTOR, IMPORT_TRAJECTORY_FLOOR

    mj: Any = mjcf_import
    m0 = a.mj
    qpos0 = np.array(m0.qpos0, dtype=np.float64)
    original = mj._own_run(m0)
    rounded = mj._own_run(mj._rounded(m0))
    run = mj._converted_run(m0, converted)
    adjusted_converted = copy.copy(converted)
    adjusted_converted.model = cross_adjusted(a.mj, converted)
    adjusted_run = mj._converted_run(m0, adjusted_converted)
    results: list[CrossTrajectory] = []
    for contact, seconds in (
        (False, mj.FREE_SECONDS[suite]),
        (True, mj.CONTACT_SECONDS[suite]),
    ):
        if contact and not model.contact:
            continue
        forces = mj.applied_forces(m0, round(seconds / float(m0.opt.timestep)))
        reference = mj._trajectory(original, m0, qpos0, forces, contact)
        control = mj._deviation(
            reference, mj._trajectory(rounded, m0, qpos0, forces, contact)
        )
        tolerance = max(
            IMPORT_TRAJECTORY_FACTOR * control, IMPORT_TRAJECTORY_FLOOR.value
        )
        deviation = mj._deviation(
            reference, mj._trajectory(run, m0, qpos0, forces, contact, converted), run
        )
        adjusted = mj._deviation(
            reference,
            mj._trajectory(
                adjusted_run, m0, qpos0, forces, contact, adjusted_converted
            ),
            adjusted_run,
        )
        results.append(
            CrossTrajectory(contact, seconds, deviation, control, tolerance, adjusted)
        )
    return results


def cross_adjusted(m0: Any, converted: Any) -> Any:
    """B's MjModel with A's kinematic frames: the pose of every body in its parent
    (where both have the same parent) and every joint's anchor and axis. This undoes
    ``converter-float-orient``, so what is left of a trajectory's deviation comes from
    everything else."""
    m = copy.deepcopy(converted.model)
    for body, parts in converted.bodies.items():
        parent = int(m0.body_parentid[body])
        mapped = converted.bodies.get(parent, [0])[-1] if parent else 0
        if int(m.body_parentid[parts[-1]]) != mapped:
            continue
        m.body_pos[parts[-1]] = m0.body_pos[body]
        m.body_quat[parts[-1]] = m0.body_quat[body]
    for joint, other in converted.joints.items():
        m.jnt_pos[other] = m0.jnt_pos[joint]
        m.jnt_axis[other] = m0.jnt_axis[joint]
    return m


def _cross_known(
    difference: Any, conditions: dict[str, Callable[[Any], bool]]
) -> Known | None:
    for known in CROSS_KNOWN:
        if known.condition and not conditions[known.condition](difference):
            continue
        if (
            fnmatch.fnmatchcase(difference.model, known.model)
            and fnmatch.fnmatchcase(difference.element, known.element)
            and fnmatch.fnmatchcase(difference.quantity, known.quantity)
            and fnmatch.fnmatchcase(difference.original, known.values[0])
            and fnmatch.fnmatchcase(difference.converted, known.values[1])
        ):
            return known
    return None


CONDITIONS = {
    "": "-",
    "frames": "goes away when B gets A's body and joint frames",
    "srdf": "the pair's links are a disable_collisions pair of the SRDF",
}
"""What each ``Known.condition`` checks."""


def srdf_pairs(path: Path) -> set[frozenset[str]]:
    """The link pairs a URDF's SRDF (beside it, same name) never collides."""
    import xml.etree.ElementTree as ElementTree

    srdf = path.with_suffix(".srdf")
    if path.suffix != ".urdf" or not srdf.exists():
        return set()
    return {
        frozenset((pair.get("link1", ""), pair.get("link2", "")))
        for pair in ElementTree.parse(srdf).getroot().iter("disable_collisions")
    }


def _pair_links(element: str) -> frozenset[str]:
    """The links of a ``pair <link>/<shape> / <link>/<shape>`` element."""
    sides = element.removeprefix("pair ").split(" / ")
    return frozenset(side.split("/")[0] for side in sides)


def check_cross_format(model: CrossFormatModel, suite: Suite = "quick") -> CrossResult:
    start = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = build_file(REPO / model.source)
        b = build_file(REPO / model.usd)
    converted = cross_match(a, b)
    structure = cross_structure(model.name, a, b)
    differences = structure + cross_compare(model.name, a, b, converted)
    adjusted = copy.copy(converted)
    adjusted.model = cross_adjusted(a.mj, converted)
    remaining = {
        (d.element, d.quantity) for d in cross_compare(model.name, a, b, adjusted)
    }
    excluded = srdf_pairs(REPO / model.source)
    conditions: dict[str, Callable[[Any], bool]] = {
        "frames": lambda d: (d.element, d.quantity) not in remaining,
        "srdf": lambda d: _pair_links(d.element) in excluded,
    }
    for difference in differences:
        difference.known = _cross_known(difference, conditions)
    trajectories = cross_trajectories(model, a, converted, suite)
    a.sim.close()
    b.sim.close()
    return CrossResult(
        model=model,
        structure=structure,
        differences=differences,
        trajectories=trajectories,
        seconds=time.perf_counter() - start,
    )


def run(context: Context) -> Section:
    from benchmarks.report import Check, Metric, Section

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
            metrics=[
                Metric(
                    r.file.name,
                    "file consistency",
                    "m or rad",
                    r.consistency,
                    tolerance,
                    "max",
                )
                for r in results
            ],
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
            metrics=[
                score
                for r in results
                for score in parameter_scores(
                    r.file.name,
                    (
                        (d.error, d.tolerance, d.known is not None)
                        for d in r.differences
                    ),
                )
            ],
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
            metrics=[
                Metric(
                    r.file.name, "FK pose", "m or rad", r.fk_one_per_joint, pose, "max"
                )
                for r in results
            ],
            status="pass" if one.fk_one_per_joint <= pose else "exceeds",
            detail=f"worst {one.fk_one_per_joint:.3g} ({one.file.name}; "
            f"tolerance {pose:g})",
        )
    )
    cross = [check_cross_format(model, context.suite) for model in CROSS_FORMAT]
    checks += _cross_checks(cross)
    return Section(
        title="USD import",
        checks=checks,
        markdown=_markdown(results, context.suite) + _cross_markdown(cross),
    )


EXPLAINED = "USD import, known differences"
CROSS_EXPLAINED = "USD import, converted robots' known differences"


def _float_orient(result: CrossResult) -> bool:
    return any(
        d.known is not None and d.known.key == "converter-float-orient"
        for d in result.differences
    )


def _cross_checks(cross: list[CrossResult]) -> list[Check]:
    from benchmarks.report import Check

    found = [d for r in cross for d in r.differences]
    unknown = [d for d in found if d.known is None]
    detail = (
        f"{len(cross)} robots, {len(found)} differences, {len(unknown)} unexplained"
    )
    if unknown:
        detail += ": " + "; ".join(
            f"{d.model} {d.element} {d.quantity}" for d in unknown[:5]
        )
    checks = [
        Check(
            name="USD oracle 3: converted robots against their URDF or MJCF",
            metrics=[
                score
                for r in cross
                for score in parameter_scores(
                    r.model.name,
                    (
                        (d.error, d.tolerance, d.known is not None)
                        for d in r.differences
                    ),
                )
            ],
            status="exceeds" if found else "pass",
            detail=detail,
            explained_by=CROSS_EXPLAINED if found and not unknown else "",
        )
    ]
    runs = [(r, t) for r in cross for t in r.trajectories]
    over = [(r, t) for r, t in runs if t.deviation > t.tolerance]
    # Over its tolerance, a trajectory is explained when the converter's rounded
    # orientations are in the model and, with A's frames, it is within the tolerance.
    explained = all(_float_orient(r) and t.adjusted <= t.tolerance for r, t in over)
    worst = max(runs, key=lambda rt: rt[1].deviation / rt[1].tolerance)
    detail = (
        f"{len(runs)} trajectories; worst {worst[1].deviation:.3g} "
        f"({worst[0].model.name}, {'contact' if worst[1].contact else 'free'}; "
        f"tolerance {worst[1].tolerance:.3g})"
    )
    if over:
        detail += f"; {len(over)} over, " + ", ".join(
            f"{r.model.name} {'contact' if t.contact else 'free'} "
            f"{t.adjusted:.3g} with A's frames"
            for r, t in over
        )
    checks.append(
        Check(
            name="USD oracle 3: converted robots' trajectories",
            metrics=[
                score
                for r, t in runs
                for score in trajectory_scores(
                    r.model.name, t.contact, t.deviation, t.tolerance
                )
            ],
            status="exceeds" if over else "pass",
            detail=detail,
            explained_by=CROSS_EXPLAINED if over and explained else "",
        )
    )
    return checks


def _cross_markdown(cross: list[CrossResult]) -> str:
    def trajectory(result: CrossResult, contact: bool) -> str:
        for t in result.trajectories:
            if t.contact == contact:
                return (
                    f"{t.deviation:.3g} / {t.tolerance:.3g} ({t.adjusted:.3g} with A's "
                    "frames)"
                )
        return "-"

    lines = [
        "",
        "### Oracle 3: converted robots",
        "",
        "A is the robot loaded from its URDF or MJCF, B its USD conversion "
        "(``benchmarks/usd-convert-env``) loaded by the USD loader; both on Newton, "
        "compared as SolverMuJoCo's MjModels. Trajectories: deviation of B from A / "
        "tolerance (ten times the float32 control group's deviation); in brackets B "
        "with A's body and joint frames.",
        "",
        "| Robot | Source | Differences | Free trajectory | Contact trajectory | "
        "Seconds |",
        "|---|---|---|---|---|---|",
    ]
    for result in cross:
        keys: dict[str, int] = {}
        for difference in result.differences:
            key = difference.known.key if difference.known else "unexplained"
            keys[key] = keys.get(key, 0) + 1
        summary = ", ".join(f"{k} {n}" for k, n in sorted(keys.items())) or "none"
        lines.append(
            f"| {result.model.name} | {result.model.source} | {summary} | "
            f"{trajectory(result, False)} | {trajectory(result, True)} | "
            f"{result.seconds:.1f} |"
        )
    lines += [
        "",
        f"### {CROSS_EXPLAINED}",
        "",
        "Right: which model is faithful to the robot (A, B, or both when they are "
        "equivalent).",
        "",
        "| Key | Right | Robot | Element | Quantity | Values (A, B) | Evidence | "
        "Reason |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for known in CROSS_KNOWN:
        values = ", ".join(known.values)
        lines.append(
            f"| {known.key} | {known.right} | {known.model} | {known.element} | "
            f"{known.quantity} | {values} | {CONDITIONS[known.condition]} | "
            f"{known.reason} |"
        )
    unknown = [d for r in cross for d in r.differences if d.known is None]
    if unknown:
        lines += [
            "",
            "### Unexplained differences of the converted robots",
            "",
            "| Robot | Element | Quantity | A | B | Error | Tolerance |",
            "|---|---|---|---|---|---|---|",
        ]
        for d in unknown:
            lines.append(
                f"| {d.model} | {d.element} | {d.quantity} | {d.original} | "
                f"{d.converted} | {d.error:.3g} | {d.tolerance:g} |"
            )
    return "\n".join(lines) + "\n"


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
