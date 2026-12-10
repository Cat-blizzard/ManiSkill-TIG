"""Tolerances of every compared quantity, fixed before the comparisons ran.

A value outside its tolerance is reported as "exceeds", never accepted by changing the
number here. Each entry states where the number comes from.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Tolerance:
    """One tolerance and its basis."""

    value: float
    unit: str
    basis: str


# Layer 1: the model MS4 compiles against the one ManiSkill 3 builds in PhysX.
_F32 = (
    "both engines store float32 (relative precision 1.2e-7); plan G6 layer 1 asks 1e-6"
)
COMPILE: dict[str, Tolerance] = {
    "mass": Tolerance(1e-6, "relative", _F32),
    "com": Tolerance(1e-6, "m", _F32 + "; centre of mass in the world frame"),
    "inertia": Tolerance(
        1e-6,
        "relative to the largest principal moment",
        _F32
        + "; full 3x3 tensor in the world frame, so axis order and sign cannot differ",
    ),
    "link_pose_position": Tolerance(1e-6, "m", _F32),
    "link_pose_rotation": Tolerance(1e-6, "rad", _F32),
    "joint_axis": Tolerance(
        1e-6,
        "rad",
        _F32 + "; angle between the world-frame axes at the initial configuration",
    ),
    "joint_anchor": Tolerance(
        1e-6, "m", _F32 + "; joint frame origin in the world frame"
    ),
    "joint_limits": Tolerance(1e-6, "rad or m", _F32),
    "joint_friction": Tolerance(1e-6, "absolute", _F32),
    "joint_damping": Tolerance(1e-6, "absolute", _F32),
    "joint_armature": Tolerance(1e-6, "absolute", _F32),
    "drive": Tolerance(1e-6, "relative", _F32 + "; stiffness, damping, force limit"),
    "link_damping": Tolerance(1e-6, "absolute", _F32 + "; linear and angular"),
    "shape_size": Tolerance(1e-6, "m", _F32),
    "shape_pose_position": Tolerance(1e-6, "m", _F32),
    "shape_pose_rotation": Tolerance(1e-6, "rad", _F32),
    "capsule_ends": Tolerance(
        1e-6,
        "m",
        _F32
        + "; end points of the axis in the world frame, so the x-axis (SAPIEN) and "
        "z-axis (Newton) conventions cannot differ",
    ),
    "friction": Tolerance(
        1e-6,
        "absolute",
        "MS4 has one friction coefficient and takes the static one (M1 report 4.1 item 7); "
        "compared with ManiSkill 3's static friction",
    ),
    "restitution": Tolerance(1e-6, "absolute", _F32),
    "convex_support": Tolerance(
        1e-6,
        "m",
        "support distance along 26 fixed directions; the support function determines a "
        "convex body",
    ),
    "convex_volume": Tolerance(1e-6, "relative", _F32),
}

# M1 comparisons moved into the framework.
TRACKING_FLAG = {
    "revolute": Tolerance(
        1e-2, "rad", "M1 design: flag a trajectory difference above 0.01 rad"
    ),
    "prismatic": Tolerance(1e-3, "m", "M1 design D11: 1 mm for the Panda fingers"),
}
DRAWER_OFF_AXIS = Tolerance(1e-3, "m", "M1 acceptance: off-axis drift at most 1 mm")
DRAWER_STROKE = Tolerance(
    1e-3, "m", "M1 acceptance: the full stroke is reached within 1 mm"
)

# The framework against the numbers printed in the M1 report: equal to the digits the
# report prints (see benchmarks/layers/m1_numbers.py).
M1_DIGITS = "equal to the significant digits printed in the M1 report"

# Layer 2, Goal 5 design 2.1-2.4. Without an analytic answer, a tolerance is a fifth of
# the ManiSkill 3 task threshold it protects (design 1.5), so a physics difference stays
# an order of magnitude below what flips a task's success.
_FIFTH = "a fifth of ManiSkill 3 StackCube's "
BASIC: dict[str, Tolerance] = {
    "fall_position": Tolerance(
        1e-5,
        "m",
        "the M2 report measured 1.5e-6 m from the semi-implicit Euler solution after "
        "1 s of free fall at 240 Hz; about 7 times that",
    ),
    "fall_velocity": Tolerance(1e-5, "m/s", "as the position"),
    "fall_rotation": Tolerance(
        1e-4,
        "rad",
        "float32 quaternion integration, about 1e-7 rad per step over 240 steps",
    ),
    "rest_drift": Tolerance(1e-3, "m", _FIFTH + "5 mm in z"),
    "rest_penetration": Tolerance(1e-3, "m", _FIFTH + "5 mm in z"),
    "rest_linear_speed": Tolerance(
        2e-3, "m/s", _FIFTH + "static cube, 1e-2 m/s; after the first 0.5 s"
    ),
    "rest_angular_speed": Tolerance(
        0.1, "rad/s", _FIFTH + "static cube, 0.5 rad/s; after the first 0.5 s"
    ),
    "against_physx_cpu": Tolerance(
        1e-3, "m", _FIFTH + "5 mm in z; final position against PhysX CPU"
    ),
    "incline_hold": Tolerance(
        1e-3, "m", _FIFTH + "5 mm in z; slide along a slope that should hold"
    ),
    "incline_tilt_deg": Tolerance(
        1.43,
        "deg",
        "a 1 mm difference in height across the 40 mm cube face (arcsin(1/40))",
    ),
    "incline_acceleration": Tolerance(
        0.05,
        "relative",
        "Coulomb friction on both sides; fitted acceleration against g (sin - mu cos)",
    ),
    "stack_drift": Tolerance(1e-3, "m", _FIFTH + "5 mm in z; top cube in xy"),
    "stack_sink": Tolerance(
        1e-3, "m per layer", _FIFTH + "5 mm in z; top cube's fall in z"
    ),
}

# Joint limit impact, Goal 5 design 2.6 (M1 report 5.1).
LIMIT: dict[str, Tolerance] = {
    "overshoot": Tolerance(
        2e-3,
        "m",
        "a tenth of a common 2 cm task threshold; PhysX's limit is a hard constraint "
        "(M1: the drawer stops at 0.300 m)",
    ),
    "settle": Tolerance(
        0.2,
        "s",
        "from the first touch of the limit until it stays within 1 mm and 1 cm/s",
    ),
    "rebound": Tolerance(
        0.1, "of the impact speed", "largest speed away from the limit after touching"
    ),
}

# Grasp, Goal 5 design 3.5 (M1 report 5.5). "Against PhysX CPU": the difference from
# PhysX CPU's number; "MS4": MS4's own number.
GRASP: dict[str, Tolerance] = {
    "push": Tolerance(
        2e-3,
        "m",
        "against PhysX CPU; how far closing the gripper pushes the cube in xy (design "
        "3.5, Q4)",
    ),
    "finger_gap": Tolerance(
        1e-3, "m", "MS4; |q1 - q2| while closing and holding, StackCube's z / 5"
    ),
    "penetration_max": Tolerance(
        1e-3,
        "m",
        "MS4; 0.04 - (q1 + q2) while holding the 4 cm cube, StackCube's z / 5",
    ),
    "slip": Tolerance(
        2e-3,
        "m",
        "against PhysX CPU; the cube's largest move in the TCP frame while lifted and "
        "shaken (design 3.5, Q4)",
    ),
    "release": Tolerance(
        5e-3,
        "m",
        "against PhysX CPU; the cube's position after letting go, PickCube's 25 mm / 5",
    ),
}
"""Also: whether the cube drops while held must be the same as on PhysX CPU."""

# Layer 3: task replays, Goal 5 design 6.
TASK_REPLAY_MATCH = Tolerance(
    1e-6,
    "m",
    "design 6.2: the framework's PhysX CPU replay against ManiSkill 3's own recording, "
    "every stored position; further apart means the scene is built wrong",
)
TASK_SUCCESS_RATE = Tolerance(
    0.05,
    "fraction of the seeds",
    "plan G6 (design 6.4): a replay's success rate against PhysX CPU's; further off is "
    "sorted into chaos and physics differences (design 6.5, Q6), not failed",
)


# MJCF import (import design, section 5). Oracle 1: the loader's records against the
# MjModel MuJoCo compiles. Oracle 2: the MjModel SolverMuJoCo builds from those records
# against the original. Oracle 3: the same comparison for Newton's own MJCF importer.
_F64 = "the loader copies float64 numbers from the MjModel"
IMPORT_RECORDS: dict[str, Tolerance] = {
    "number": Tolerance(1e-12, "relative", _F64),
    "pose": Tolerance(
        1e-10, "m or rad", _F64 + "; poses composed in float64 along the chains"
    ),
}
_NEWTON_F32 = "Newton stores the model in float32 (relative precision 1.2e-7)"
IMPORT_MODEL: dict[str, Tolerance] = {
    "parameter": Tolerance(
        1e-6,
        "relative to the larger magnitude",
        _NEWTON_F32 + "; masses, inertias, joint and contact settings, drives",
    ),
    "pose": Tolerance(
        1e-5,
        "m or rad",
        _NEWTON_F32
        + "; world frames of bodies, joints and geoms at the initial positions, and "
        "Newton's forward kinematics, composed along chains of up to ten bodies",
    ),
}
IMPORT_TRAJECTORY_FACTOR = 10.0
"""A MuJoCo trajectory of the converted model may deviate from the original's by this
times the deviation of the original with every float parameter rounded to float32, the
precision the conversion goes through."""
IMPORT_TRAJECTORY_FLOOR = Tolerance(
    1e-9,
    "m or rad",
    "below this the float32 control group's deviation is rounding noise of float64 "
    "integration over the run",
)

# USD import (USD import design, section 5). Oracle 2: MS4's Newton model against the
# one Newton's own importer (ModelBuilder.add_usd) builds from the same file, with the
# parameters and forward kinematics held to IMPORT_MODEL. Oracle 3: the same robot read
# from URDF or MJCF and from USD.
USD_IMPORT: dict[str, Tolerance] = {
    "shape": Tolerance(
        1e-6,
        "m or rad, sizes relative",
        _NEWTON_F32 + "; collision shapes' sizes, poses in their bodies and mesh "
        "vertices, which both importers copy from the file",
    ),
    "consistency": Tolerance(
        1e-5,
        "m or rad",
        "a link's world pose from the joints at the file's initial positions against "
        "the pose the file gives its body: USD stores joint frames in float32, and "
        "chains of up to ten joints with bodies up to 2 m add about four float32 "
        "roundings each",
    ),
    "cross-format": Tolerance(
        1e-6,
        "m or rad, or relative",
        "the same robot read from URDF or MJCF and from USD: USD stores the converted "
        "numbers in float32 (relative precision 6e-8)",
    ),
}
