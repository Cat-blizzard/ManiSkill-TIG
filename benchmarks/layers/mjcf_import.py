"""MJCF import: oracles 1 to 3 of the import design (section 5).

For every import model:

- Oracle 1: the loader's records against the MjModel MuJoCo compiles from the file:
  forward kinematics of every link at random joint positions, and the initial pose of
  every actor, in float64.
- Oracle 2: the MjModel that SolverMuJoCo builds from MS4's Newton model against the
  original: masses and inertias, joint, actuator, coupling and contact settings, and the
  world frames of bodies, joints and geoms at qpos0; Newton's forward kinematics at
  random joint positions; and MuJoCo C trajectories of both models, without contact
  and with contact. The trajectories run with the original's ``<option>``, without
  actuators, under the same applied joint forces (sums of sines from a fixed seed).
  Their tolerance is ten times the deviation of the original with every float
  parameter rounded to float32, and at least ``IMPORT_TRAJECTORY_FLOOR``.
- Oracle 3: the same comparisons for Newton's own importer (``ModelBuilder.add_mjcf``),
  and the structure of both Newton models: bodies, joints, coordinates and degrees of
  freedom. Where the importers differ, the one that matches MuJoCo is right.

The bodies, joints and geoms of a converted model are matched to the original's by name,
and unnamed geoms by their order on a body. A body that MS4 splits into a chain of links
is compared as the sum of the chain. Every parameter outside its tolerance is either
listed in ``KNOWN`` with its reason or a loader bug.
"""

from __future__ import annotations

import copy
import fnmatch
import importlib.util
import math
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from benchmarks.common.menagerie import menagerie_dir
from benchmarks.common.model_scores import parameter_scores, trajectory_scores
from benchmarks.common.run_info import REPO
from benchmarks.tolerances import (
    IMPORT_MODEL,
    IMPORT_RECORDS,
    IMPORT_TRAJECTORY_FACTOR,
    IMPORT_TRAJECTORY_FLOOR,
)

if TYPE_CHECKING:
    from benchmarks.report import Check, Context, Section, Suite
    from mani_skill.sim.core.builders.articulation import ArticulationBuilder
    from mani_skill.sim.core.loaders.mjcf import ParsedMJCFData

Array = np.ndarray[Any, Any]

FK_SAMPLES = {"quick": 200, "full": 2000, "menagerie": 200}
"""Random joint positions of the forward kinematics checks, per model."""
FREE_SECONDS = {"quick": 1.0, "full": 5.0, "menagerie": 1.0}
"""Length of the trajectories without contact."""
CONTACT_SECONDS = {"quick": 0.5, "full": 5.0, "menagerie": 0.5}
"""Length of the trajectories with contact."""
FORCE_SEED = 0
FORCE_TERMS = 3
"""Sines summed into the force on each degree of freedom."""
FORCE_FREQUENCIES = (0.5, 3.0)
"""Range of their frequencies [Hz]."""
FORCE_ACCELERATION = 2.0
"""Amplitude of each force, as the acceleration it gives the degree of freedom alone at
qpos0 (force times ``dof_invweight0``) [m/s² or rad/s²]."""

MJ_FREE, MJ_BALL, MJ_SLIDE, MJ_HINGE = 0, 1, 2, 3
MJ_SPHERE, MJ_ELLIPSOID, MJ_MESH = 2, 4, 7
MJ_EQ_JOINT = 2
NEWTON_UNLIMITED = 1e6
"""Newton's default effort limit, which it writes for drives without a force limit."""


def newton_asset(relative: str) -> Path:
    """A file shipped in the installed newton package, without importing newton."""
    spec = importlib.util.find_spec("newton")
    if spec is None or spec.origin is None:
        raise ModuleNotFoundError("newton")
    return Path(spec.origin).parent / relative


@dataclass(frozen=True)
class ImportModel:
    """An MJCF file the import is checked on."""

    name: str
    path: Callable[[], Path]
    keyframe: str | None = None
    """Keyframe the trajectories start from; None starts from qpos0."""
    strict: bool = True
    trajectories: bool = True
    """False when the loader skips an element that changes the mechanism."""


MODELS: list[ImportModel] = [
    ImportModel(
        "features", lambda: REPO / "tests" / "assets" / "mjcf" / "features.xml", "home"
    ),
    ImportModel(
        "newton tabletop", lambda: newton_asset("examples/assets/tabletop.xml")
    ),
    ImportModel("newton nv_ant", lambda: newton_asset("examples/assets/nv_ant.xml")),
    ImportModel(
        "newton nv_humanoid", lambda: newton_asset("examples/assets/nv_humanoid.xml")
    ),
    ImportModel(
        "newton exclude", lambda: newton_asset("tests/assets/mjcf_exclude_test.xml")
    ),
    ImportModel(
        "newton exclude hyphen",
        lambda: newton_asset("tests/assets/mjcf_exclude_hyphen_test.xml"),
    ),
    *(
        ImportModel(
            f"ms3 {model.removesuffix('_mujoco')}",
            lambda model=model: (
                REPO / "tests" / "assets" / "mjcf" / "ms3" / f"{model}.xml"
            ),
        )
        for model in ("ant", "cartpole", "hopper_mujoco", "humanoid")
    ),
    # Its connect and weld equalities are skipped, so the mechanism differs.
    ImportModel(
        "newton constraints",
        lambda: newton_asset("tests/assets/constraints.xml"),
        strict=False,
        trajectories=False,
    ),
]
"""The models of the quick and full suites."""

MENAGERIE_MODELS: list[ImportModel] = [
    ImportModel(
        "menagerie panda",
        lambda: menagerie_dir("franka_emika_panda") / "panda.xml",
        "home",
    ),
    ImportModel(
        "menagerie ur5e",
        lambda: menagerie_dir("universal_robots_ur5e") / "ur5e.xml",
        "home",
    ),
]
"""The models of the menagerie suite, downloaded at ``menagerie.COMMIT``."""


@dataclass(frozen=True)
class Known:
    """A difference that is explained, matched by fnmatch patterns."""

    key: str
    importer: str
    """``MS4``, ``add_mjcf`` or ``*``."""
    model: str
    element: str
    quantity: str
    reason: str
    original: str = "*"


KNOWN: list[Known] = [
    Known(
        "effort-drive",
        "MS4",
        "*",
        "joint *",
        "actuator (effort)",
        "SolverMuJoCo makes no MuJoCo actuator for an effort drive: Newton applies "
        "the drive's force as a joint force, the same force a motor actuator applies",
    ),
    Known(
        "merged-joints",
        "add_mjcf",
        "*",
        "joint *",
        "anchor (world)",
        "add_mjcf merges the joints of a body into one D6 joint with a single anchor; "
        "this is exact only when every joint of the body has the same anchor",
    ),
    Known(
        "default-gap",
        "add_mjcf",
        "*",
        "geom *",
        "gap",
        "add_mjcf leaves a geom without a gap attribute at ModelBuilder.rigid_gap "
        "(0.1); MuJoCo's default gap is 0",
        original="0",
    ),
    Known(
        "parent-filter",
        "*",
        "*",
        "pair *",
        "collides (parent)",
        "Newton never lets a link touch its parent link; MuJoCo lets a body touch a "
        "parent welded to the world (see the trajectory adjustments)",
    ),
    Known(
        "welded-to-world",
        "*",
        "*",
        "pair *",
        "collides (both welded to the world)",
        "a body welded to the world with jointed children is a Newton body on a "
        "fixed joint, and Newton checks it against static shapes; MuJoCo never "
        "checks two bodies welded together. Neither body moves, so the contacts move "
        "nothing",
    ),
    Known(
        "welded-parent-filter",
        "add_mjcf",
        "*",
        "pair *",
        "collides (parent through a weld)",
        "MuJoCo filters a body against the parent of its weld group, so a jointless "
        "body (a head, a hand, the hopper's toe) never touches the children of the body "
        "it is welded to, nor that body's parent. add_mjcf builds a jointless body as a "
        "body on a fixed joint and filters only direct parents and children",
    ),
    Known(
        "free-joint-settings",
        "*",
        "*",
        "joint *",
        "* (free joint)",
        "neither importer keeps a free joint's stiffness, damping, armature or "
        "friction loss (the MS4 loader warns)",
    ),
    Known(
        "mimic-solver",
        "MS4",
        "*",
        "equality *",
        "sol*",
        "MS4 builds a linear joint equality as a Newton mimic joint, and SolverMuJoCo "
        "gives every mimic joint MuJoCo's default solref and solimp; Newton reads its "
        "eq_solref and eq_solimp attributes only for its own equality constraints (the "
        "loader warns)",
    ),
    Known(
        "skipped-structural",
        "MS4",
        "newton constraints",
        "equality *",
        "present",
        "this file is read with strict=False, which skips equality constraints that "
        "couple joints of two articulations or are not linear",
    ),
    Known(
        "position-gear",
        "add_mjcf",
        "*",
        "joint *",
        "actuator gains",
        "add_mjcf writes a position actuator's kp and kv as the joint's drive gains "
        "without the square of its gear",
    ),
    *(
        Known(
            "box-fromto",
            "add_mjcf",
            "newton constraints",
            element,
            quantity,
            "add_mjcf applies fromto only to capsules and cylinders; MuJoCo also sets a "
            "box's half-length, position and orientation from it",
        )
        for element, quantity in (
            ("body *", "mass"),
            ("body *", "centre of mass"),
            ("body *", "inertia (world)"),
            ("geom *", "size"),
            ("geom *", "position (world)"),
            ("geom *", "orientation (world)"),
        )
    ),
]
"""Differences of the converted models' parameters with their reasons."""

ADJUSTED = "MJCF import, known differences"
"""Section that explains a trajectory whose deviation the adjustments remove."""
ADJUSTMENTS = [
    (
        "qpos0 constants",
        "MS4 moves a joint's ref into its frames so that its qpos equals MuJoCo's, so "
        "the converted model's qpos0 is 0 where the original's is ref. MuJoCo computes "
        "the inverse weights that scale the softness of friction-loss, limit, contact "
        "and equality constraints at qpos0 (dof_invweight0, body_invweight0, "
        "stat.meaninertia). Adjusted: the converted model gets the original's.",
    ),
    (
        "split-body mass",
        "A body with several joints that are not one exact multi-axis joint becomes "
        "a chain of links; each intermediate link carries "
        "INTERMEDIATE_MASS_FRACTION of the body's mass and inertia. Adjusted: the "
        "mass and inertia go back to the last link.",
    ),
    (
        "parent filtering",
        "Newton never lets a link touch its parent link; MuJoCo lets a body touch a "
        "parent that is welded to the world. Adjusted: the original gets the same "
        "pairs excluded.",
    ),
    (
        "free-joint settings",
        "Neither importer keeps a free joint's stiffness, damping, armature or "
        "friction loss (the MS4 loader warns). Adjusted: the original's are zero.",
    ),
    (
        "mimic solver settings",
        "SolverMuJoCo gives the mimic joints MS4 builds MuJoCo's default solref and "
        "solimp. Adjusted, for MS4 only: the original's joint equalities get the "
        "defaults.",
    ),
]


def _mujoco() -> Any:
    import mujoco  # pyright: ignore[reportMissingTypeStubs]

    return mujoco


def _rotation() -> Any:
    from scipy.spatial.transform import (  # pyright: ignore[reportMissingTypeStubs]
        Rotation,
    )

    return Rotation


def compile_original(model: ImportModel) -> Any:
    """The MjModel MuJoCo compiles from the file, without its sensors, as the loader."""
    mujoco = _mujoco()
    spec = mujoco.MjSpec.from_file(str(model.path()))
    for sensor in list(spec.sensors):
        spec.delete(sensor)
    return spec.compile()


@dataclass
class Difference:
    """One compared quantity outside its tolerance."""

    importer: str
    model: str
    element: str
    quantity: str
    original: str
    converted: str
    error: float
    tolerance: float
    known: Known | None = None


@dataclass
class Converted:
    """A converted model with its elements matched to the original's."""

    importer: str
    model: Any
    """The MjModel SolverMuJoCo builds."""
    newton_model: Any
    bodies: dict[int, list[int]] = field(default_factory=lambda: dict[int, list[int]]())
    """Original body id: converted body ids whose sum it is (more than one when MS4
    splits the body into a chain)."""
    joints: dict[int, int] = field(default_factory=lambda: dict[int, int]())
    geoms: dict[int, int] = field(default_factory=lambda: dict[int, int]())
    newton_bodies: dict[int, int] = field(default_factory=lambda: dict[int, int]())
    """Original body id: the Newton body of its last link."""
    newton_q: dict[int, int] = field(default_factory=lambda: dict[int, int]())
    """Original joint id: the joint's first coordinate in Newton's joint_q."""
    newton_shapes: dict[int, int] = field(default_factory=lambda: dict[int, int]())
    """Original geom id: its Newton collision shape."""


# --------------------------------------------------------------------------------- #
# Names
# --------------------------------------------------------------------------------- #
def body_label(m0: Any, body: int) -> str:
    """The loader's name of a body."""
    return str(m0.body(body).name) or f"body_{body}"


def joint_label(m0: Any, joint: int) -> str:
    """The loader's name of a joint."""
    name = str(m0.joint(joint).name)
    if name:
        return name
    body = int(m0.jnt_bodyid[joint])
    return f"{body_label(m0, body)}_joint_{joint - int(m0.body_jntadr[body])}"


def geom_label(m0: Any, geom: int) -> str:
    return str(m0.geom(geom).name) or f"geom_{geom}"


def _with_aliases(ids: dict[str, int]) -> dict[str, int]:
    """Add each name with hyphens as underscores, as add_mjcf writes it, when unique."""
    aliases: dict[str, int] = {}
    for name, index in ids.items():
        alias = name.replace("-", "_")
        if alias != name and alias not in ids:
            aliases[alias] = index
    return {**aliases, **ids}


def _body_ids(m0: Any) -> dict[str, int]:
    return _with_aliases({body_label(m0, b): b for b in range(1, m0.nbody)})


def _joint_ids(m0: Any) -> dict[str, int]:
    return _with_aliases({joint_label(m0, j): j for j in range(m0.njnt)})


def _geom_ids(m0: Any) -> dict[str, int]:
    return _with_aliases(
        {str(m0.geom(g).name): g for g in range(m0.ngeom) if m0.geom(g).name}
    )


# --------------------------------------------------------------------------------- #
# Oracle 1
# --------------------------------------------------------------------------------- #
def _record_frame(record: Any) -> tuple[Array, Any]:
    Rotation = _rotation()
    return np.asarray(record.position, dtype=np.float64), Rotation.from_quat(
        record.orientation
    )


def _mul(a: tuple[Array, Any], b: tuple[Array, Any]) -> tuple[Array, Any]:
    return a[0] + a[1].apply(b[0]), a[1] * b[1]


def _inv(a: tuple[Array, Any]) -> tuple[Array, Any]:
    rotation = a[1].inv()
    return -rotation.apply(a[0]), rotation


def record_link_poses(
    builder: ArticulationBuilder, q: dict[str, float]
) -> dict[str, tuple[Array, Any]]:
    """World pose of every link from the records, in float64, for joint positions ``q``."""
    from mani_skill.sim.core.builders.records import (
        MultiAxisJointRecord,
        PrismaticJointRecord,
    )

    Rotation = _rotation()
    poses: dict[str, tuple[Array, Any]] = {}
    for link in builder.link_builders:
        if link.parent is None:
            poses[link.link_name] = _record_frame(builder.initial_pose)
            continue
        record = link.joint_record
        translation = np.zeros(3)
        rotation = Rotation.identity()
        if isinstance(record, MultiAxisJointRecord):
            for axis in record.axes:
                if axis.kind == "prismatic":
                    translation = translation + np.asarray(axis.axis) * q[axis.name]
                else:
                    step = Rotation.from_rotvec(np.asarray(axis.axis) * q[axis.name])
                    rotation = rotation * step
        elif record.name in q:
            if isinstance(record, PrismaticJointRecord):
                translation = np.array([q[record.name], 0.0, 0.0])
            else:
                rotation = Rotation.from_rotvec([q[record.name], 0.0, 0.0])
        pose = _mul(
            _mul(poses[link.parent.link_name], _record_frame(record.pose_in_parent)),
            (translation, rotation),
        )
        poses[link.link_name] = _mul(pose, _inv(_record_frame(record.pose_in_child)))
    return poses


def _random_q(m0: Any, rng: np.random.Generator) -> tuple[Array, dict[str, float]]:
    """qpos0 with every hinge and slide at a random position within its range (±π
    when unlimited), and the random values by joint name."""
    qpos = np.array(m0.qpos0, dtype=np.float64)
    q: dict[str, float] = {}
    for joint in range(m0.njnt):
        if int(m0.jnt_type[joint]) not in (MJ_SLIDE, MJ_HINGE):
            continue
        low, high = (
            (float(m0.jnt_range[joint][0]), float(m0.jnt_range[joint][1]))
            if bool(m0.jnt_limited[joint])
            else (-math.pi, math.pi)
        )
        value = float(rng.uniform(low, high))
        qpos[int(m0.jnt_qposadr[joint])] = value
        q[joint_label(m0, joint)] = value
    return qpos, q


def _angle(rotation_a: Any, rotation_b: Any) -> float:
    return float((rotation_a.inv() * rotation_b).magnitude())


def _pose_error(position: Array, rotation: Any, data: Any, body: int) -> float:
    Rotation = _rotation()
    expected = Rotation.from_quat(np.roll(data.xquat[body], -1))
    return max(
        float(np.abs(position - data.xpos[body]).max()), _angle(rotation, expected)
    )


def oracle1(parsed: ParsedMJCFData, m0: Any, samples: int) -> float:
    """Largest position or angle deviation of the records' forward kinematics and of
    the actors' initial poses."""
    mujoco = _mujoco()
    data = mujoco.MjData(m0)
    rng = np.random.default_rng(0)
    bodies = _body_ids(m0)
    data.qpos[:] = m0.qpos0
    mujoco.mj_kinematics(m0, data)
    worst = 0.0
    for kind in ("actor_builders", "kinematic_actor_builders", "static_actor_builders"):
        for builder in parsed[kind]:
            body = bodies.get(builder.name)
            if body is not None:
                position, rotation = _record_frame(builder.initial_pose)
                worst = max(worst, _pose_error(position, rotation, data, body))
    for _ in range(samples):
        qpos, q = _random_q(m0, rng)
        data.qpos[:] = qpos
        mujoco.mj_kinematics(m0, data)
        for builder in parsed["articulation_builders"]:
            for name, (position, rotation) in record_link_poses(builder, q).items():
                body = bodies.get(name)
                if body is not None:
                    worst = max(worst, _pose_error(position, rotation, data, body))
    return worst


# --------------------------------------------------------------------------------- #
# Converted models
# --------------------------------------------------------------------------------- #
def _last(label: str) -> str:
    return label.rsplit("/", 1)[-1]


def _match(
    importer: str,
    m0: Any,
    solver: Any,
    model: Any,
    joint_name: Callable[[int, int], str | None],
) -> Converted:
    """Match a converted model's elements to the original's through Newton's labels."""
    m = solver.mj_model
    # SolverMuJoCo zeroes geom margins in its CPU MjModel for MuJoCo's native CCD and
    # restores them in the MuJoCo Warp model it steps; compare what it steps.
    for name in ("geom_margin", "geom_gap", "jnt_margin"):
        runtime = np.asarray(getattr(solver.mjw_model, name).numpy(), dtype=np.float64)
        getattr(m, name)[:] = runtime.reshape(-1, len(getattr(m, name)))[0]
    converted = Converted(importer=importer, model=m, newton_model=model)
    bodies, joints = _body_ids(m0), _joint_ids(m0)
    body_to_newton = np.asarray(solver.mjc_body_to_newton.numpy())[0]
    body_labels = list(model.body_label)
    for body in range(1, m.nbody):
        newton_body = int(body_to_newton[body])
        if newton_body < 0:
            continue
        original = bodies.get(_last(body_labels[newton_body]).split("__", 1)[0])
        if original is not None:
            converted.bodies.setdefault(original, []).append(body)
            converted.newton_bodies[original] = newton_body
    joint_to_dof = np.asarray(solver.mjc_jnt_to_newton_dof.numpy())[0]
    qd_start = np.asarray(model.joint_qd_start.numpy())
    q_start = np.asarray(model.joint_q_start.numpy())
    for joint in range(m.njnt):
        dof = int(joint_to_dof[joint])
        if dof < 0:
            continue
        newton_joint = int(np.searchsorted(qd_start, dof, side="right")) - 1
        axis = dof - int(qd_start[newton_joint])
        if int(m.jnt_type[joint]) == MJ_FREE:
            # The map gives a free joint's last degree of freedom.
            axis = 0
            body = int(m.jnt_bodyid[joint])
            originals = [o for o, parts in converted.bodies.items() if body in parts]
            if not originals or int(m0.body_jntnum[originals[0]]) != 1:
                continue
            original = int(m0.body_jntadr[originals[0]])
        else:
            name = joint_name(newton_joint, axis)
            if name is None or name not in joints:
                continue
            original = joints[name]
        converted.joints[original] = joint
        converted.newton_q[original] = int(q_start[newton_joint]) + axis
    _match_geoms(converted, m0, solver, model)
    return converted


def _match_geoms(converted: Converted, m0: Any, solver: Any, model: Any) -> None:
    """Match geoms by name, then unnamed ones by their order on each body."""
    m = converted.model
    names = _geom_ids(m0)
    geom_to_shape = np.asarray(solver.mjc_geom_to_newton_shape.numpy())[0]
    shape_labels = list(model.shape_label)
    unmatched: dict[int, list[int]] = {}
    owner = {part: o for o, parts in converted.bodies.items() for part in parts}
    for geom in range(m.ngeom):
        shape = int(geom_to_shape[geom])
        name = _last(shape_labels[shape]) if shape >= 0 else ""
        if name in names:
            converted.geoms[names[name]] = geom
            continue
        body = int(m.geom_bodyid[geom])
        unmatched.setdefault(owner.get(body, 0) if body else 0, []).append(geom)
    originals: dict[int, list[int]] = {}
    for geom in range(m0.ngeom):
        collides = int(m0.geom_contype[geom]) or int(m0.geom_conaffinity[geom])
        if geom in converted.geoms or not collides:
            continue
        body = int(m0.geom_bodyid[geom])
        # A body the converted model does not have, such as a static body, is part of
        # its world; a body welded to the world that is a link, such as the base of
        # a fixed arm, keeps its own geoms.
        originals.setdefault(body if body in converted.bodies else 0, []).append(geom)
    for body, geoms in originals.items():
        candidates = unmatched.get(body, [])
        if len(candidates) == len(geoms):
            converted.geoms.update(zip(geoms, candidates, strict=True))
    for original, geom in converted.geoms.items():
        converted.newton_shapes[original] = int(geom_to_shape[geom])


def ms4_converted(model: ImportModel, m0: Any) -> tuple[Converted, Any, ParsedMJCFData]:
    """Build a file with MS4's loader on Newton; return its SolverMuJoCo model."""
    from mani_skill.envs.scene import ManiSkillScene
    from mani_skill.sim.newton.sim import NewtonSim

    sim = NewtonSim(physics_device="cpu")
    scene = ManiSkillScene(physics_sim=sim, render_sim=sim)
    loader = scene.create_mjcf_loader()
    loader.strict = model.strict
    parsed = loader.parse(str(model.path()))
    for builder in parsed["articulation_builders"]:
        builder.build()
    for builder in parsed["actor_builders"]:
        builder.build(builder.name)
    for builder in parsed["kinematic_actor_builders"]:
        builder.build_kinematic(builder.name)
    for builder in parsed["static_actor_builders"]:
        builder.build_static(builder.name)
    sim.compile_physical_scene()
    solver: Any = sim._solver  # pyright: ignore[reportPrivateUsage]
    labels = list(sim.model.joint_label)

    def joint_name(newton_joint: int, axis: int) -> str | None:
        label = labels[newton_joint]
        if "/" not in label:
            return None
        names = label.split("/", 1)[1].split("+")
        return names[axis] if axis < len(names) else None

    converted = _match("MS4", m0, solver, sim.model, joint_name)
    return converted, sim, parsed


def newton_converted(model: ImportModel, m0: Any) -> Converted:
    """Build a file with Newton's ``add_mjcf``; return its SolverMuJoCo model."""
    import newton

    builder = newton.ModelBuilder()
    newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        builder.add_mjcf(str(model.path()))  # pyright: ignore[reportUnknownMemberType]
        newton_model: Any = builder.finalize(device="cpu")
        solver = newton.solvers.SolverMuJoCo(newton_model, use_mujoco_contacts=False)
    child = np.asarray(newton_model.joint_child.numpy())
    body_labels = list(newton_model.body_label)
    bodies = _body_ids(m0)

    def joint_name(newton_joint: int, axis: int) -> str | None:
        body = bodies.get(_last(body_labels[int(child[newton_joint])]))
        if body is None or axis >= int(m0.body_jntnum[body]):
            return None
        return joint_label(m0, int(m0.body_jntadr[body]) + axis)

    return _match("add_mjcf", m0, solver, newton_model, joint_name)


def newton_fk(converted: Converted, m0: Any, samples: int) -> float:
    """Largest deviation of the Newton model's forward kinematics from MuJoCo's, with
    every coordinate set to MuJoCo's qpos of the same joint."""
    import newton
    import warp as wp

    Rotation = _rotation()
    mujoco = _mujoco()
    model = converted.newton_model
    data = mujoco.MjData(m0)
    state = model.state()
    joint_q = np.asarray(model.joint_q.numpy(), dtype=np.float32).copy()
    joint_qd = cast(
        Any,
        wp.array(
            np.zeros(model.joint_dof_count, dtype=np.float32),
            dtype=wp.float32,
            device="cpu",
        ),
    )
    moving = [
        b
        for b in converted.newton_bodies
        if int(m0.body_weldid[b]) != 0 and int(m0.body_mocapid[b]) < 0
    ]
    rng = np.random.default_rng(1)
    worst = 0.0
    for _ in range(samples):
        qpos, _ = _random_q(m0, rng)
        data.qpos[:] = qpos
        mujoco.mj_kinematics(m0, data)
        for joint, index in converted.newton_q.items():
            address = int(m0.jnt_qposadr[joint])
            if int(m0.jnt_type[joint]) == MJ_FREE:
                joint_q[index : index + 3] = qpos[address : address + 3]
                joint_q[index + 3 : index + 7] = np.roll(
                    qpos[address + 3 : address + 7], -1
                )
            else:
                joint_q[index] = qpos[address]
        newton.eval_fk(
            model, wp.array(joint_q, dtype=wp.float32, device="cpu"), joint_qd, state
        )
        body_q = np.asarray(state.body_q.numpy(), dtype=np.float64)
        for body in moving:
            pose = body_q[converted.newton_bodies[body]]
            worst = max(
                worst, _pose_error(pose[:3], Rotation.from_quat(pose[3:]), data, body)
            )
    return worst


def structure(m0: Any, converted: Converted) -> dict[str, str]:
    """Counts and layout of a Newton model, for the structure table."""
    model = converted.newton_model
    q_start = np.asarray(model.joint_q_start.numpy())
    articulation = np.asarray(model.joint_articulation.numpy())
    groups: dict[int, list[int]] = {}
    for joint in range(m0.njnt):
        if joint in converted.newton_q:
            index = converted.newton_q[joint]
            newton_joint = int(np.searchsorted(q_start, index, side="right")) - 1
            groups.setdefault(int(articulation[newton_joint]), []).append(index)
    in_order = all(order == sorted(order) for order in groups.values())
    types = np.asarray(model.joint_type.numpy())
    names = {int(t): str(t.name) for t in _joint_types()}
    used: dict[str, int] = {}
    for kind in types:
        label = names.get(int(kind), str(int(kind)))
        used[label] = used.get(label, 0) + 1
    return {
        "bodies": str(int(model.body_count)),
        "joints": ", ".join(
            f"{count} {label}" for label, count in sorted(used.items())
        ),
        "coordinates": str(int(model.joint_coord_count)),
        "degrees of freedom": str(int(model.joint_dof_count)),
        "MuJoCo joints matched": f"{len(converted.newton_q)} of {m0.njnt}",
        "coordinates of each articulation in MuJoCo's order": "yes"
        if in_order
        else "no",
    }


def _joint_types() -> list[Any]:
    import newton

    return list(newton.JointType)


def mujoco_structure(m0: Any) -> dict[str, str]:
    """The same counts for the original MjModel."""
    kinds = {MJ_FREE: "free", MJ_BALL: "ball", MJ_SLIDE: "slide", MJ_HINGE: "hinge"}
    used: dict[str, int] = {}
    for joint in range(m0.njnt):
        label = kinds[int(m0.jnt_type[joint])]
        used[label] = used.get(label, 0) + 1
    return {
        "bodies": str(m0.nbody - 1),
        "joints": ", ".join(
            f"{count} {label}" for label, count in sorted(used.items())
        ),
        "coordinates": str(m0.nq),
        "degrees of freedom": str(m0.nv),
        "MuJoCo joints matched": f"{m0.njnt} of {m0.njnt}",
        "coordinates of each articulation in MuJoCo's order": "yes",
    }


# --------------------------------------------------------------------------------- #
# Parameters
# --------------------------------------------------------------------------------- #
def _relative(a: Array, b: Array) -> float:
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    if a.shape != b.shape:
        return math.inf
    same = (a == b) | (np.isnan(a) & np.isnan(b))
    finite = np.isfinite(a) & np.isfinite(b)
    scale = np.maximum(np.maximum(np.abs(a), np.abs(b)), 1e-300)
    with np.errstate(invalid="ignore", divide="ignore"):
        errors = np.where(same, 0.0, np.where(finite, np.abs(a - b) / scale, np.inf))
    return float(errors.max(initial=0.0))


def _fmt(values: Any) -> str:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    return " ".join(f"{v:.6g}" for v in array)


class _Comparer:
    parameter_tolerance = IMPORT_MODEL["parameter"].value
    pose_tolerance = IMPORT_MODEL["pose"].value

    def __init__(self, model_name: str, m0: Any, converted: Converted) -> None:
        mujoco = _mujoco()
        self.model_name = model_name
        self.m0 = m0
        self.c = converted
        self.m = converted.model
        self.differences: list[Difference] = []
        self.d0 = mujoco.MjData(m0)
        self.d = mujoco.MjData(self.m)
        self.d0.qpos[:] = m0.qpos0
        _set_state(self.m0, self.d0.qpos, self.m, self.d, converted)
        mujoco.mj_kinematics(m0, self.d0)
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(m0, self.d0)
        mujoco.mj_comPos(self.m, self.d)

    def add(
        self,
        element: str,
        quantity: str,
        original: Any,
        converted: Any,
        error: float,
        tolerance: float,
    ) -> None:
        if error <= tolerance:
            return
        difference = Difference(
            self.c.importer,
            self.model_name,
            element,
            quantity,
            original if isinstance(original, str) else _fmt(original),
            converted if isinstance(converted, str) else _fmt(converted),
            error,
            tolerance,
        )
        difference.known = _known(difference)
        self.differences.append(difference)

    def number(self, element: str, quantity: str, a: Any, b: Any) -> None:
        self.add(element, quantity, a, b, _relative(a, b), self.parameter_tolerance)

    def position(self, element: str, quantity: str, a: Any, b: Any) -> None:
        error = float(np.abs(np.asarray(a) - np.asarray(b)).max(initial=0.0))
        self.add(element, quantity, a, b, error, self.pose_tolerance)

    def run(self) -> list[Difference]:
        self.pairs()
        self.bodies()
        self.joints()
        self.geoms()
        self.actuators()
        self.equalities()
        return self.differences

    def bodies(self) -> None:
        m0, m, d0, d = self.m0, self.m, self.d0, self.d
        for body in range(1, m0.nbody):
            name = f"body {body_label(m0, body)}"
            parts = self.c.bodies.get(body)
            static = int(m0.body_weldid[body]) == 0 and int(m0.body_jntnum[body]) == 0
            if not parts:
                # A jointless body welded to the world becomes static geoms.
                if not static:
                    self.add(name, "present", "yes", "no", math.inf, 0.0)
                continue
            if int(m0.body_mocapid[body]) >= 0:
                # Mocap bodies move only when set; their mass never acts.
                self.position(
                    name, "position (world)", d0.xpos[body], d.xpos[parts[-1]]
                )
                continue
            mass0, com0, inertia0 = _world_inertia(m0, d0, [body])
            mass, com, inertia = _world_inertia(m, d, parts)
            self.number(name, "mass", mass0, mass)
            if mass0 > 0.0:
                self.position(name, "centre of mass", com0, com)
                scale = max(float(np.abs(inertia0).max()), 1e-300)
                error = float(np.abs(inertia0 - inertia).max()) / scale
                self.add(
                    name,
                    "inertia (world)",
                    np.diag(inertia0),
                    np.diag(inertia),
                    error,
                    self.parameter_tolerance,
                )
            self.number(
                name,
                "gravity compensation",
                m0.body_gravcomp[body],
                m.body_gravcomp[parts[-1]],
            )

    def pairs(self) -> None:
        """Which geoms may touch: MuJoCo's filters against Newton's contact pairs."""
        m0 = self.m0
        model = self.c.newton_model
        if getattr(model, "shape_contact_pairs", None) is None:
            return
        shapes = {shape: geom for geom, shape in self.c.newton_shapes.items()}
        count = int(model.shape_contact_pair_count)
        newton = {
            frozenset((shapes[int(a)], shapes[int(b)]))
            for a, b in np.asarray(model.shape_contact_pairs.numpy())[:count]
            if int(a) in shapes and int(b) in shapes
        }
        mujoco = mujoco_pairs(m0)
        geoms = set(self.c.newton_shapes)
        for pair in sorted(
            (p for p in mujoco ^ newton if p <= geoms), key=lambda p: sorted(p)
        ):
            a, b = sorted(pair)
            collides = pair in mujoco
            self.add(
                f"pair {geom_label(m0, a)} / {geom_label(m0, b)}",
                f"collides ({_pair_case(m0, a, b, collides)})",
                "yes" if collides else "no",
                "no" if collides else "yes",
                math.inf,
                0.0,
            )

    def joints(self) -> None:
        m0, m, d0, d = self.m0, self.m, self.d0, self.d
        for joint in range(m0.njnt):
            name = f"joint {joint_label(m0, joint)}"
            converted = self.c.joints.get(joint)
            if converted is None:
                self.add(name, "present", "yes", "no", math.inf, 0.0)
                continue
            kind = int(m0.jnt_type[joint])
            self.number(name, "type", kind, m.jnt_type[converted])
            dof0, dof = int(m0.jnt_dofadr[joint]), int(m.jnt_dofadr[converted])
            if kind == MJ_FREE:
                free = slice(dof0, dof0 + 6), slice(dof, dof + 6)
                for quantity, a, b in (
                    ("stiffness", m0.jnt_stiffness[joint], m.jnt_stiffness[converted]),
                    ("damping", m0.dof_damping[free[0]], m.dof_damping[free[1]]),
                    ("armature", m0.dof_armature[free[0]], m.dof_armature[free[1]]),
                    (
                        "friction loss",
                        m0.dof_frictionloss[free[0]],
                        m.dof_frictionloss[free[1]],
                    ),
                ):
                    self.number(name, f"{quantity} (free joint)", a, b)
                continue
            self.position(name, "axis (world)", d0.xaxis[joint], d.xaxis[converted])
            if kind == MJ_HINGE:
                # A slide's anchor does not affect its motion.
                self.position(
                    name, "anchor (world)", d0.xanchor[joint], d.xanchor[converted]
                )
            limited0 = bool(m0.jnt_limited[joint])
            self.number(name, "limited", limited0, bool(m.jnt_limited[converted]))
            if limited0:
                self.number(name, "range", m0.jnt_range[joint], m.jnt_range[converted])
                self.number(
                    name, "solreflimit", m0.jnt_solref[joint], m.jnt_solref[converted]
                )
                self.number(
                    name, "solimplimit", m0.jnt_solimp[joint], m.jnt_solimp[converted]
                )
                self.number(
                    name, "limit margin", m0.jnt_margin[joint], m.jnt_margin[converted]
                )
            self.number(name, "damping", m0.dof_damping[dof0], m.dof_damping[dof])
            self.number(name, "armature", m0.dof_armature[dof0], m.dof_armature[dof])
            self.number(
                name,
                "friction loss",
                m0.dof_frictionloss[dof0],
                m.dof_frictionloss[dof],
            )
            self.number(
                name, "stiffness", m0.jnt_stiffness[joint], m.jnt_stiffness[converted]
            )
            self.number(
                name,
                "spring reference",
                m0.qpos_spring[int(m0.jnt_qposadr[joint])],
                m.qpos_spring[int(m.jnt_qposadr[converted])],
            )

    def geoms(self) -> None:
        mujoco = _mujoco()
        m0, m, d0, d = self.m0, self.m, self.d0, self.d
        for geom in range(m0.ngeom):
            collides = int(m0.geom_contype[geom]) or int(m0.geom_conaffinity[geom])
            name = f"geom {geom_label(m0, geom)}"
            converted = self.c.geoms.get(geom)
            if converted is None:
                if collides:
                    self.add(name, "present", "yes", "no", math.inf, 0.0)
                continue
            kind0, kind = int(m0.geom_type[geom]), int(m.geom_type[converted])
            type_names = mujoco.mjtGeom
            self.add(
                name,
                "type",
                str(type_names(kind0).name),
                str(type_names(kind).name),
                0.0 if kind0 == kind else math.inf,
                0.0,
            )
            sizes = {2: 1, 3: 2, 4: 3, 5: 2, 6: 3}.get(kind0)
            if kind0 == kind and sizes is not None:
                self.number(
                    name,
                    "size",
                    m0.geom_size[geom][:sizes],
                    m.geom_size[converted][:sizes],
                )
            if kind0 == MJ_MESH and kind == MJ_MESH:
                # MuJoCo moves a mesh into its inertia frame, so compare the vertices.
                self.position(
                    name,
                    "vertices (world)",
                    0.0,
                    _hausdorff(m0, d0, geom, m, d, converted),
                )
            else:
                self.position(
                    name,
                    "position (world)",
                    d0.geom_xpos[geom],
                    d.geom_xpos[converted],
                )
            if kind0 == kind and kind0 not in (MJ_SPHERE, MJ_MESH):
                self.position(
                    name,
                    "orientation (world)",
                    d0.geom_xmat[geom],
                    d.geom_xmat[converted],
                )
            if not collides:
                continue
            self.number(
                name, "friction", m0.geom_friction[geom], m.geom_friction[converted]
            )
            self.number(name, "condim", m0.geom_condim[geom], m.geom_condim[converted])
            self.number(name, "solref", m0.geom_solref[geom], m.geom_solref[converted])
            self.number(name, "solimp", m0.geom_solimp[geom], m.geom_solimp[converted])
            self.number(name, "margin", m0.geom_margin[geom], m.geom_margin[converted])
            self.number(name, "gap", m0.geom_gap[geom], m.geom_gap[converted])
            self.number(
                name, "priority", m0.geom_priority[geom], m.geom_priority[converted]
            )
            self.number(name, "solmix", m0.geom_solmix[geom], m.geom_solmix[converted])

    def actuators(self) -> None:
        drives0 = _joint_drives(self.m0)
        drives = _joint_drives(self.m)
        for joint, drive0 in drives0.items():
            name = f"joint {joint_label(self.m0, joint)}"
            converted = self.c.joints.get(joint)
            drive = None if converted is None else drives.get(converted)
            if drive is None:
                self.add(name, f"actuator ({drive0[0]})", "yes", "none", math.inf, 0.0)
                continue
            self.add(
                name,
                "actuator kind",
                drive0[0],
                drive[0],
                0.0 if drive0[0] == drive[0] else math.inf,
                0.0,
            )
            self.number(name, "actuator gains", drive0[1:3], drive[1:3])
            self.number(name, "actuator force limit", drive0[3], drive[3])

    def equalities(self) -> None:
        m0, m = self.m0, self.m
        couplings = {
            (int(m.eq_obj1id[e]), int(m.eq_obj2id[e])): e
            for e in range(m.neq)
            if int(m.eq_type[e]) == MJ_EQ_JOINT
        }
        for e in range(m0.neq):
            if int(m0.eq_type[e]) != MJ_EQ_JOINT:
                continue
            name = f"equality {m0.equality(e).name or e}"
            key = (
                self.c.joints.get(int(m0.eq_obj1id[e]), -1),
                self.c.joints.get(int(m0.eq_obj2id[e]), -1),
            )
            converted = couplings.get(key)
            if converted is None:
                self.add(name, "present", "yes", "no", math.inf, 0.0)
                continue
            self.number(
                name, "coefficients", m0.eq_data[e][:5], m.eq_data[converted][:5]
            )
            self.number(name, "solref", m0.eq_solref[e], m.eq_solref[converted])
            self.number(name, "solimp", m0.eq_solimp[e], m.eq_solimp[converted])


def compare_parameters(
    model_name: str, m0: Any, converted: Converted
) -> list[Difference]:
    """Every parameter of a converted model outside its tolerance."""
    return _Comparer(model_name, m0, converted).run()


def mujoco_pairs(m0: Any) -> set[frozenset[int]]:
    """Geom pairs MuJoCo's collision filters let touch: different weld groups, not a
    weld group and its parent group (unless one is the world or ``filterparent`` is
    disabled), not excluded, and contype matching conaffinity; plus explicit pairs."""
    mujoco = _mujoco()
    filter_parent = not (
        int(m0.opt.disableflags) & int(mujoco.mjtDisableBit.mjDSBL_FILTERPARENT)
    )
    excluded = {int(s) for s in m0.exclude_signature}
    weld = [int(w) for w in m0.body_weldid]
    parent = [weld[int(m0.body_parentid[w])] for w in weld]
    contype = [int(c) for c in m0.geom_contype]
    conaffinity = [int(c) for c in m0.geom_conaffinity]
    geoms = [g for g in range(m0.ngeom) if contype[g] or conaffinity[g]]
    pairs: set[frozenset[int]] = set()
    for index, a in enumerate(geoms):
        body_a = int(m0.geom_bodyid[a])
        for b in geoms[index + 1 :]:
            body_b = int(m0.geom_bodyid[b])
            weld_a, weld_b = weld[body_a], weld[body_b]
            if weld_a == weld_b:
                continue
            if (
                filter_parent
                and weld_a
                and weld_b
                and (weld_a == parent[body_b] or weld_b == parent[body_a])
            ):
                continue
            low, high = sorted((body_a, body_b))
            if (low << 16) + high in excluded:
                continue
            if not (contype[a] & conaffinity[b]) and not (contype[b] & conaffinity[a]):
                continue
            pairs.add(frozenset((a, b)))
    for index in range(m0.npair):
        pairs.add(frozenset((int(m0.pair_geom1[index]), int(m0.pair_geom2[index]))))
    return pairs


def _pair_case(m0: Any, a: int, b: int, mujoco_collides: bool) -> str:
    """Why a pair may differ, for ``KNOWN``: the relation of the two geoms' bodies."""
    weld = [int(w) for w in m0.body_weldid]
    body_a, body_b = int(m0.geom_bodyid[a]), int(m0.geom_bodyid[b])
    weld_a, weld_b = weld[body_a], weld[body_b]
    if mujoco_collides:
        parent_a = weld[int(m0.body_parentid[weld_a])]
        parent_b = weld[int(m0.body_parentid[weld_b])]
        return "parent" if weld_a == parent_b or weld_b == parent_a else "other"
    if weld_a == weld_b == 0:
        return "both welded to the world"
    low, high = sorted((body_a, body_b))
    if (low << 16) + high in {int(s) for s in m0.exclude_signature}:
        return "excluded"
    parent_a = weld[int(m0.body_parentid[weld_a])]
    parent_b = weld[int(m0.body_parentid[weld_b])]
    if weld_a == parent_b or weld_b == parent_a:
        # Filtered as parent and child only through a body welded to one of them.
        return "parent through a weld"
    return "other"


def _world_inertia(m: Any, d: Any, bodies: list[int]) -> tuple[float, Array, Array]:
    """Mass, world centre of mass and world inertia about it of a set of bodies."""
    masses = np.array([float(m.body_mass[b]) for b in bodies])
    total = float(masses.sum())
    if total <= 0.0:
        return 0.0, np.zeros(3), np.zeros((3, 3))
    positions = np.array([d.xipos[b] for b in bodies])
    com = (masses[:, None] * positions).sum(axis=0) / total
    inertia = np.zeros((3, 3))
    for mass, position, body in zip(masses, positions, bodies, strict=True):
        rotation = np.asarray(d.ximat[body]).reshape(3, 3)
        inertia += rotation @ np.diag(m.body_inertia[body]) @ rotation.T
        r = position - com
        inertia += mass * (float(r @ r) * np.eye(3) - np.outer(r, r))
    return total, com, inertia


def _geom_vertices(m: Any, d: Any, geom: int) -> Array:
    mesh = int(m.geom_dataid[geom])
    start, count = int(m.mesh_vertadr[mesh]), int(m.mesh_vertnum[mesh])
    vertices = np.asarray(m.mesh_vert[start : start + count], dtype=np.float64)
    if len(vertices) > 4:
        from scipy.spatial import (  # pyright: ignore[reportMissingTypeStubs]
            ConvexHull,
        )

        # Collisions use the hull; interior vertices of the original do not matter.
        vertices = vertices[ConvexHull(vertices).vertices]
    rotation = np.asarray(d.geom_xmat[geom]).reshape(3, 3)
    return vertices @ rotation.T + np.asarray(d.geom_xpos[geom])


def _hausdorff(m0: Any, d0: Any, geom0: int, m: Any, d: Any, geom: int) -> float:
    """Hausdorff distance of the world-frame hull vertices of two mesh geoms."""
    a, b = _geom_vertices(m0, d0, geom0), _geom_vertices(m, d, geom)
    distances = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
    return float(max(distances.min(axis=1).max(), distances.min(axis=0).max()))


def _joint_drives(m: Any) -> dict[int, tuple[str, float, float, float]]:
    """Joint-space kind, stiffness, damping and force limit of every joint actuator."""
    drives: dict[int, tuple[str, float, float, float]] = {}
    for actuator in range(m.nu):
        if int(m.actuator_trntype[actuator]) not in (0, 1):
            continue
        joint = int(m.actuator_trnid[actuator][0])
        gear = float(m.actuator_gear[actuator][0])
        bias = [float(x) for x in m.actuator_biasprm[actuator][:3]]
        if int(m.actuator_biastype[actuator]) == 0:
            kind, stiffness, damping = "effort", 0.0, 0.0
        elif bias[1] != 0.0:
            kind, stiffness, damping = (
                "position",
                -gear * gear * bias[1],
                -gear * gear * bias[2],
            )
        else:
            kind, stiffness, damping = "velocity", 0.0, -gear * gear * bias[2]
        limits = [math.inf]
        if bool(m.actuator_forcelimited[actuator]):
            # Newton writes its default effort limit for drives without one.
            limits.append(
                abs(gear) * float(np.abs(m.actuator_forcerange[actuator]).max())
            )
        if bool(m.jnt_actfrclimited[joint]):
            limits.append(float(np.abs(m.jnt_actfrcrange[joint]).max()))
        limit = min(limits)
        drives.setdefault(
            joint,
            (
                kind,
                stiffness,
                damping,
                math.inf if limit >= NEWTON_UNLIMITED else limit,
            ),
        )
    return drives


def _known(difference: Difference) -> Known | None:
    for known in KNOWN:
        if (
            fnmatch.fnmatchcase(difference.importer, known.importer)
            and fnmatch.fnmatchcase(difference.model, known.model)
            and fnmatch.fnmatchcase(difference.element, known.element)
            and fnmatch.fnmatchcase(difference.quantity, known.quantity)
            and fnmatch.fnmatchcase(difference.original, known.original)
        ):
            return known
    return None


# --------------------------------------------------------------------------------- #
# Trajectories
# --------------------------------------------------------------------------------- #
def _set_state(m0: Any, qpos0: Array, m: Any, d: Any, converted: Converted) -> None:
    """Set a converted model's joint positions to the original's ``qpos0``."""
    d.qpos[:] = m.qpos0
    for joint, other in converted.joints.items():
        a, b = int(m0.jnt_qposadr[joint]), int(m.jnt_qposadr[other])
        width = 7 if int(m0.jnt_type[joint]) == MJ_FREE else 1
        d.qpos[b : b + width] = qpos0[a : a + width]
    d.qvel[:] = 0.0


def _copy_options(m0: Any, m: Any) -> None:
    for name in dir(m0.opt):
        if name.startswith("_"):
            continue
        value = getattr(m0.opt, name)
        if callable(value):
            continue
        try:
            if isinstance(value, np.ndarray):
                getattr(m.opt, name)[:] = value
            else:
                setattr(m.opt, name, value)
        except (AttributeError, TypeError):
            continue


def _copy_qpos0_constants(m0: Any, m: Any, converted: Converted) -> None:
    """Give the converted model the original's constants computed at qpos0 (see
    ``ADJUSTMENTS``)."""
    for joint, other in converted.joints.items():
        width = 6 if int(m0.jnt_type[joint]) == MJ_FREE else 1
        a, b = int(m0.jnt_dofadr[joint]), int(m.jnt_dofadr[other])
        m.dof_invweight0[b : b + width] = m0.dof_invweight0[a : a + width]
    for body, parts in converted.bodies.items():
        m.body_invweight0[parts[-1]] = m0.body_invweight0[body]
    m.stat.meaninertia = m0.stat.meaninertia


def parent_filtered(path: Path, m0: Any, default_couplings: bool = False) -> Any:
    """The original with Newton's parent filtering and without free-joint settings.

    MuJoCo lets a body touch a parent welded to the world (or any parent when
    ``filterparent`` is disabled); Newton filters every link against its parent link.
    Neither importer keeps a free joint's stiffness, damping, armature or friction
    loss. With ``default_couplings`` the joint equalities get MuJoCo's default solver
    settings, which SolverMuJoCo gives Newton's mimic joints.
    """
    from mani_skill.sim.core.loaders.mjcf import EQUALITY_SOLIMP, EQUALITY_SOLREF

    mujoco = _mujoco()
    spec = mujoco.MjSpec.from_file(str(path))
    for sensor in list(spec.sensors):
        spec.delete(sensor)
    weld = [int(w) for w in m0.body_weldid]
    excluded = {
        frozenset((int(s) >> 16, int(s) & 0xFFFF)) for s in m0.exclude_signature
    }
    filter_parent = not (
        int(m0.opt.disableflags) & int(mujoco.mjtDisableBit.mjDSBL_FILTERPARENT)
    )
    for body in range(1, m0.nbody):
        parent = int(m0.body_parentid[body])
        if parent == 0 or weld[body] == weld[parent]:
            continue
        if filter_parent and weld[parent] != 0 and weld[body] != 0:
            continue
        if frozenset((parent, body)) in excluded:
            continue
        exclude = spec.add_exclude()
        exclude.bodyname1 = m0.body(parent).name
        exclude.bodyname2 = m0.body(body).name
    m = spec.compile()
    for joint in range(m.njnt):
        if int(m.jnt_type[joint]) == MJ_FREE:
            dofs = slice(int(m.jnt_dofadr[joint]), int(m.jnt_dofadr[joint]) + 6)
            m.jnt_stiffness[joint] = 0.0
            m.dof_damping[dofs] = 0.0
            m.dof_armature[dofs] = 0.0
            m.dof_frictionloss[dofs] = 0.0
    if default_couplings:
        for equality in range(m.neq):
            if int(m.eq_type[equality]) == MJ_EQ_JOINT:
                m.eq_solref[equality] = EQUALITY_SOLREF
                m.eq_solimp[equality] = EQUALITY_SOLIMP
    mujoco.mj_setConst(m, mujoco.MjData(m))
    return m


def _rounded(m0: Any) -> Any:
    """The model with every float parameter rounded to float32."""
    m = copy.deepcopy(m0)
    for name in dir(m):
        if name.startswith("_"):
            continue
        try:
            value = getattr(m, name)
        except Exception:
            continue
        if not isinstance(value, np.ndarray):
            continue
        array = cast(Array, value)
        if array.dtype == np.float64 and array.flags.writeable:
            array[...] = array.astype(np.float32)
    return m


def _initial_qpos(m0: Any, keyframe: str | None) -> Array:
    if keyframe is None:
        return np.array(m0.qpos0, dtype=np.float64)
    return np.array(m0.key_qpos[int(m0.key(keyframe).id)], dtype=np.float64)


def applied_forces(m0: Any, steps: int) -> Array:
    """Joint forces of every step: on each degree of freedom a sum of sines."""
    rng = np.random.default_rng(FORCE_SEED)
    shape = (FORCE_TERMS, m0.nv)
    frequency = rng.uniform(*FORCE_FREQUENCIES, size=shape)
    phase = rng.uniform(0.0, 2.0 * math.pi, size=shape)
    amplitude = FORCE_ACCELERATION / np.maximum(np.asarray(m0.dof_invweight0), 1e-12)
    time_ = (np.arange(steps) + 1)[:, None, None] * float(m0.opt.timestep)
    waves = np.sin(2.0 * math.pi * frequency[None] * time_ + phase[None]).sum(axis=1)
    return waves * amplitude[None] / FORCE_TERMS


@dataclass
class _Run:
    """What a trajectory runs on and records."""

    model: Any
    dofs: list[tuple[int, int, int]]
    """(original dof, own dof, width) of every matched joint."""
    bodies: list[int]
    """Own body of each original body, -1 when unmatched."""
    joints: list[int]
    """Own qpos address of each original hinge and slide, -1 when unmatched."""


def _own_run(m0: Any) -> _Run:
    joints = [j for j in range(m0.njnt) if int(m0.jnt_type[j]) != MJ_FREE]
    return _Run(
        model=m0,
        dofs=[(0, 0, m0.nv)],
        bodies=list(range(1, m0.nbody)),
        joints=[int(m0.jnt_qposadr[j]) for j in joints],
    )


def _converted_run(m0: Any, converted: Converted) -> _Run:
    m = converted.model
    dofs: list[tuple[int, int, int]] = []
    for joint, other in converted.joints.items():
        width = 6 if int(m0.jnt_type[joint]) == MJ_FREE else 1
        dofs.append((int(m0.jnt_dofadr[joint]), int(m.jnt_dofadr[other]), width))
    joints = [j for j in range(m0.njnt) if int(m0.jnt_type[j]) != MJ_FREE]
    return _Run(
        model=m,
        dofs=dofs,
        bodies=[converted.bodies.get(b, [-1])[-1] for b in range(1, m0.nbody)],
        joints=[
            int(m.jnt_qposadr[converted.joints[j]]) if j in converted.joints else -1
            for j in joints
        ],
    )


def _trajectory(
    run: _Run,
    m0: Any,
    qpos0: Array,
    forces: Array,
    contact: bool,
    converted: Converted | None = None,
    adjusted: bool = False,
) -> tuple[Array, Array]:
    """Body positions and joint positions of the original's elements, per step.

    ``adjusted`` applies ``ADJUSTMENTS`` to a converted model: the mass of a split
    body's intermediate links goes back to the body, and the constants MuJoCo computes
    at qpos0 are the original's.
    """
    mujoco = _mujoco()
    m = copy.deepcopy(run.model)
    if converted is not None:
        _copy_options(m0, m)
    disable = mujoco.mjtDisableBit
    m.opt.disableflags |= int(disable.mjDSBL_ACTUATION)
    if not contact:
        m.opt.disableflags |= int(disable.mjDSBL_CONTACT)
    d = mujoco.MjData(m)
    if converted is not None and adjusted:
        for body, parts in converted.bodies.items():
            if len(parts) > 1:
                m.body_mass[parts[:-1]] = 0.0
                m.body_inertia[parts[:-1]] = 0.0
                m.body_mass[parts[-1]] = m0.body_mass[body]
                m.body_inertia[parts[-1]] = m0.body_inertia[body]
        mujoco.mj_setConst(m, d)
        _copy_qpos0_constants(m0, m, converted)
    if converted is None:
        d.qpos[:] = qpos0
    else:
        _set_state(m0, qpos0, m, d, converted)
    bodies = np.array(run.bodies, dtype=np.int64)
    joints = np.array(run.joints, dtype=np.int64)
    positions = np.full((len(forces), len(bodies), 3), np.nan)
    angles = np.full((len(forces), len(joints)), np.nan)
    for step, force in enumerate(forces):
        d.qfrc_applied[:] = 0.0
        for a, b, width in run.dofs:
            d.qfrc_applied[b : b + width] = force[a : a + width]
        mujoco.mj_step(m, d)
        positions[step, bodies >= 0] = d.xpos[bodies[bodies >= 0]]
        angles[step, joints >= 0] = d.qpos[joints[joints >= 0]]
    return positions, angles


@dataclass
class TrajectoryResult:
    importer: str
    contact: bool
    seconds: float
    deviation: float
    tolerance: float
    control: float
    adjusted: float
    """Deviation with ``ADJUSTMENTS`` applied."""


def _deviation(
    a: tuple[Array, Array],
    b: tuple[Array, Array],
    run: _Run | None = None,
) -> float:
    """Compare every frame, skipping only elements absent from the import mapping."""
    largest = 0.0
    for index, quantity in enumerate(("body position", "joint position")):
        source, target = a[index], b[index]
        if source.shape != target.shape:
            raise ValueError(
                f"{quantity} trajectory shapes differ: {source.shape}, {target.shape}"
            )
        if not np.isfinite(source).all():
            step = np.nonzero(~np.isfinite(source))[0][0]
            raise ValueError(f"non-finite reference {quantity} at step {step}")
        if run is not None:
            matched = np.asarray(run.bodies if index == 0 else run.joints) >= 0
            if index == 0 and source.size and not matched.any():
                return math.inf
            source, target = source[:, matched], target[:, matched]
        if not np.isfinite(target).all():
            step = np.nonzero(~np.isfinite(target))[0][0]
            raise ValueError(f"non-finite {quantity} at step {step}")
        largest = max(largest, float(np.abs(source - target).max(initial=0.0)))
    return largest


def trajectories(
    model: ImportModel, m0: Any, converted: list[Converted], suite: Suite
) -> list[TrajectoryResult]:
    qpos0 = _initial_qpos(m0, model.keyframe)
    results: list[TrajectoryResult] = []
    rounded = _own_run(_rounded(m0))
    # MS4's joint equalities are Newton mimic joints, which get MuJoCo's default solver
    # settings; add_mjcf builds Newton equality constraints, which keep them.
    couplings = any(int(m0.eq_type[e]) == MJ_EQ_JOINT for e in range(m0.neq))
    default_couplings = {
        c.importer: couplings and c.importer == "MS4" for c in converted
    }
    filtered = {
        defaults: _own_run(
            parent_filtered(model.path(), m0, default_couplings=defaults)
        )
        for defaults in set(default_couplings.values())
    }
    original = _own_run(m0)
    for contact, seconds in (
        (False, FREE_SECONDS[suite]),
        (True, CONTACT_SECONDS[suite]),
    ):
        forces = applied_forces(m0, round(seconds / float(m0.opt.timestep)))
        reference = _trajectory(original, m0, qpos0, forces, contact)
        control = _deviation(
            reference, _trajectory(rounded, m0, qpos0, forces, contact)
        )
        tolerance = max(
            IMPORT_TRAJECTORY_FACTOR * control, IMPORT_TRAJECTORY_FLOOR.value
        )
        adjusted_references = {
            defaults: _trajectory(run, m0, qpos0, forces, contact)
            for defaults, run in filtered.items()
        }
        for c in converted:
            run = _converted_run(m0, c)
            deviation = _deviation(
                reference, _trajectory(run, m0, qpos0, forces, contact, c), run
            )
            adjusted = _deviation(
                adjusted_references[default_couplings[c.importer]],
                _trajectory(run, m0, qpos0, forces, contact, c, adjusted=True),
                run,
            )
            results.append(
                TrajectoryResult(
                    c.importer,
                    contact,
                    seconds,
                    deviation,
                    tolerance,
                    control,
                    adjusted,
                )
            )
    return results


# --------------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------------- #
@dataclass
class ModelResult:
    model: ImportModel
    oracle1: float
    fk: dict[str, float]
    """Newton forward kinematics deviation per importer."""
    differences: list[Difference]
    trajectories: list[TrajectoryResult]
    structure: dict[str, dict[str, str]]
    """Structure rows per importer, and MuJoCo's under ``MuJoCo``."""
    seconds: float


def check_model(model: ImportModel, suite: Suite = "quick") -> ModelResult:
    start = time.perf_counter()
    m0 = compile_original(model)
    ms4, sim, parsed = ms4_converted(model, m0)
    newton = newton_converted(model, m0)
    samples = FK_SAMPLES[suite]
    differences: list[Difference] = []
    for converted in (ms4, newton):
        differences += compare_parameters(model.name, m0, converted)
    results = (
        trajectories(model, m0, [ms4, newton], suite) if model.trajectories else []
    )
    result = ModelResult(
        model=model,
        oracle1=oracle1(parsed, m0, samples),
        fk={c.importer: newton_fk(c, m0, samples) for c in (ms4, newton)},
        differences=differences,
        trajectories=results,
        structure={
            "MuJoCo": mujoco_structure(m0),
            "MS4": structure(m0, ms4),
            "add_mjcf": structure(m0, newton),
        },
        seconds=0.0,
    )
    sim.close()
    result.seconds = time.perf_counter() - start
    return result


def who_is_right(differences: list[Difference]) -> list[tuple[str, str, str, str]]:
    """Model, element, quantity and the right importer where the importers differ.

    MuJoCo's model is the reference, so where only one importer differs from it the
    other is right.
    """
    by_key: dict[tuple[str, str, str], set[str]] = {}
    for difference in differences:
        key = (difference.model, difference.element, difference.quantity)
        by_key.setdefault(key, set()).add(difference.importer)
    rows: list[tuple[str, str, str, str]] = []
    for (model, element, quantity), importers in sorted(by_key.items()):
        right = (
            "neither"
            if len(importers) == 2
            else "add_mjcf"
            if "MS4" in importers
            else "MS4"
        )
        rows.append((model, element, quantity, right))
    return rows


def _worst(values: list[tuple[str, float]]) -> tuple[str, float]:
    return max(values, key=lambda item: item[1], default=("", 0.0))


def run(context: Context) -> Section:
    from benchmarks.report import Check, Metric, Section

    models = MENAGERIE_MODELS if context.suite == "menagerie" else MODELS
    results = [check_model(model, context.suite) for model in models]
    record_tolerance = IMPORT_RECORDS["pose"].value
    pose_tolerance = IMPORT_MODEL["pose"].value
    checks: list[Check] = []

    name, worst = _worst([(r.model.name, r.oracle1) for r in results])
    checks.append(
        Check(
            name="MJCF oracle 1: records",
            metrics=[
                Metric(
                    r.model.name,
                    "record pose",
                    "m or rad",
                    r.oracle1,
                    record_tolerance,
                    "max",
                )
                for r in results
            ],
            status="pass" if worst <= record_tolerance else "exceeds",
            detail=f"{len(results)} models; worst {worst:.3g} m or rad ({name}; "
            f"tolerance {record_tolerance:g})",
        )
    )
    for importer in ("MS4", "add_mjcf"):
        name, worst = _worst([(r.model.name, r.fk[importer]) for r in results])
        status = "pass" if worst <= pose_tolerance else "exceeds"
        checks.append(
            Check(
                name=f"MJCF Newton FK, {importer}",
                metrics=[
                    Metric(
                        r.model.name,
                        "FK pose",
                        "m or rad",
                        r.fk[importer],
                        pose_tolerance,
                        "max",
                    )
                    for r in results
                ]
                if importer == "MS4"
                else [],
                status=status if importer == "MS4" else "recorded",
                detail=f"worst {worst:.3g} m or rad ({name}; tolerance "
                f"{pose_tolerance:g})",
            )
        )
    for oracle, importer in ((2, "MS4"), (3, "add_mjcf")):
        found = [d for r in results for d in r.differences if d.importer == importer]
        unknown = [d for d in found if d.known is None]
        detail = f"{len(found)} differences, {len(unknown)} unexplained"
        if unknown:
            detail += ": " + "; ".join(
                f"{d.model} {d.element} {d.quantity}" for d in unknown[:5]
            )
        if importer != "MS4":
            status = "recorded"
        else:
            status = "exceeds" if found else "pass"
        checks.append(
            Check(
                name=f"MJCF oracle {oracle}: parameters, {importer}",
                metrics=[
                    score
                    for r in results
                    for score in parameter_scores(
                        r.model.name,
                        (
                            (d.error, d.tolerance, d.known is not None)
                            for d in r.differences
                            if d.importer == importer
                        ),
                    )
                ]
                if importer == "MS4"
                else [],
                status=status,
                detail=detail,
                explained_by=ADJUSTED if status == "exceeds" and not unknown else "",
            )
        )
    for importer in ("MS4", "add_mjcf"):
        runs = [
            (r.model.name, t)
            for r in results
            for t in r.trajectories
            if t.importer == importer
        ]
        over = [(n, t) for n, t in runs if t.deviation > t.tolerance]
        unexplained = [(n, t) for n, t in over if t.adjusted > t.tolerance]
        detail = f"{len(runs)} trajectories, {len(over)} over their tolerance"
        if over:
            detail += f", {len(unexplained)} also with the adjustments"
        if importer != "MS4":
            status = "recorded"
        else:
            status = "exceeds" if over else "pass"
        checks.append(
            Check(
                name=f"MJCF trajectories, {importer}",
                metrics=[
                    score
                    for n, t in runs
                    for score in trajectory_scores(
                        n, t.contact, t.deviation, t.tolerance
                    )
                ]
                if importer == "MS4"
                else [],
                status=status,
                detail=detail,
                explained_by=ADJUSTED
                if status == "exceeds" and not unexplained
                else "",
            )
        )
    return Section(
        title="MJCF import", checks=checks, markdown=_markdown(results, context.suite)
    )


def _markdown(results: list[ModelResult], suite: Suite) -> str:
    lines = [
        (__doc__ or "").strip(),
        "",
        f"Forward kinematics: {FK_SAMPLES[suite]} random joint positions per model.",
        "",
        "| Model | Oracle 1: records | Newton FK, MS4 | Newton FK, add_mjcf | "
        "Seconds |",
        "|---|---|---|---|---|",
    ]
    for result in results:
        lines.append(
            f"| {result.model.name} | {result.oracle1:.3g} | "
            f"{result.fk['MS4']:.3g} | {result.fk['add_mjcf']:.3g} | "
            f"{result.seconds:.1f} |"
        )
    lines += [
        "",
        "Structure of the Newton models:",
        "",
        "| Model | Quantity | MuJoCo | MS4 | add_mjcf |",
        "|---|---|---|---|---|",
    ]
    for result in results:
        for quantity, value in result.structure["MuJoCo"].items():
            lines.append(
                f"| {result.model.name} | {quantity} | {value} | "
                f"{result.structure['MS4'][quantity]} | "
                f"{result.structure['add_mjcf'][quantity]} |"
            )
    lines += [
        "",
        "Parameters outside their tolerance (oracle 2: MS4, oracle 3: add_mjcf):",
        "",
        "| Importer | Model | Element | Quantity | MuJoCo | Converted | Error | "
        "Known difference |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for result in results:
        for d in result.differences:
            lines.append(
                f"| {d.importer} | {d.model} | {d.element} | {d.quantity} | "
                f"{d.original} | {d.converted} | {d.error:.3g} | "
                f"{d.known.key if d.known else '**unexplained**'} |"
            )
    lines += [
        "",
        "Where the importers differ, the one that matches MuJoCo is right:",
        "",
        "| Model | Element | Quantity | Right |",
        "|---|---|---|---|",
    ]
    for result in results:
        for model, element, quantity, right in who_is_right(result.differences):
            lines.append(f"| {model} | {element} | {quantity} | {right} |")
    lines += [
        "",
        "MuJoCo C trajectories from the keyframe (or qpos0), with the original's "
        "options, without actuators, under the same applied joint forces. Deviation: "
        "the largest body position [m] or joint position [m or rad] difference. "
        f"Tolerance: {IMPORT_TRAJECTORY_FACTOR:g} times the float32 control, at least "
        f"{IMPORT_TRAJECTORY_FLOOR.value:g}. Adjusted: with the adjustments below.",
        "",
        "| Model | Importer | Contact | Seconds | Deviation | Adjusted | Tolerance | "
        "float32 control |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for result in results:
        for t in result.trajectories:
            lines.append(
                f"| {result.model.name} | {t.importer} | "
                f"{'yes' if t.contact else 'no'} | {t.seconds:g} | {t.deviation:.3g} | "
                f"{t.adjusted:.3g} | {t.tolerance:.3g} | {t.control:.3g} |"
            )
    lines += ["", f"### {ADJUSTED}", "", "| Key | Importer | Reason |", "|---|---|---|"]
    lines += [f"| {k.key} | {k.importer} | {k.reason} |" for k in KNOWN]
    lines += ["", "Trajectory adjustments:", ""]
    lines += [f"- **{title}.** {text}" for title, text in ADJUSTMENTS]
    return "\n".join(lines)
