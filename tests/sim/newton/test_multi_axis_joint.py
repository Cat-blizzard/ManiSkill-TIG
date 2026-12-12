# Verifies that multi-axis joint records compile into Newton D6 joints with one MS4 joint
# per axis, and that the D6 kinematics match MuJoCo's rule for several joints of a body.

import math
from typing import Any, cast

import numpy as np
import pytest
import warp as wp
from scipy.spatial.transform import Rotation  # pyright: ignore[reportMissingTypeStubs]

from mani_skill.envs.scene import ManiSkillScene
from mani_skill.sim.core.builders.records import (
    DriveRecord,
    JointAxisRecord,
    MultiAxisJointRecord,
    PoseRecord,
    RevoluteJointRecord,
)
from mani_skill.sim.core.entities.articulation import Articulation
from mani_skill.sim.core.pose import Pose
from mani_skill.sim.newton.entities.articulation import NewtonArticulation
from mani_skill.sim.newton.sim import NewtonSim, NewtonSimConfig

Frame = tuple[np.ndarray, Rotation]


def _numpy(value: wp.array[Any]) -> np.ndarray[Any, Any]:
    """Expose a Warp array through its NumPy view in reference calculations."""
    return cast(np.ndarray[Any, Any], value.numpy())


FK_TOLERANCE = 1e-5
"""Position [m] and angle [rad] tolerance of Newton's float32 forward kinematics against
a float64 reference: a chain of three joints, lengths below 1 m, a few float32 machine
epsilons (1.2e-7) per composition."""

BASE_POSE = PoseRecord(
    position=(0.3, -0.1, 0.8), orientation=(0.0, 0.0, 0.38268343, 0.92387953)
)
POSE_IN_PARENT = PoseRecord(
    position=(0.1, -0.2, 0.3), orientation=(0.18257419, 0.36514837, 0.0, 0.91287093)
)
POSE_IN_CHILD = PoseRecord(position=(0.05, 0.0, -0.1), orientation=(0.0, 0.0, 0.0, 1.0))
TIP_IN_PARENT = PoseRecord(position=(0.0, 0.0, -0.4))

AXIS_SETS: dict[str, list[tuple[str, tuple[float, float, float]]]] = {
    # Two slides and a hinge, as in the hopper's root.
    "slide_slide_hinge": [
        ("prismatic", (1.0, 0.0, 0.0)),
        ("prismatic", (0.0, 0.0, 1.0)),
        ("revolute", (0.0, 1.0, 0.0)),
    ],
    # The left-handed (x, z, y) hip of the humanoid.
    "hip_xzy": [
        ("revolute", (1.0, 0.0, 0.0)),
        ("revolute", (0.0, 0.0, 1.0)),
        ("revolute", (0.0, 1.0, 0.0)),
    ],
    # The humanoid shoulder: two orthogonal oblique axes.
    "shoulder": [
        ("revolute", (2 / math.sqrt(6), 1 / math.sqrt(6), 1 / math.sqrt(6))),
        ("revolute", (0.0, -1 / math.sqrt(2), 1 / math.sqrt(2))),
    ],
    # A single slide and two hinges.
    "slide_hinge_hinge": [
        ("prismatic", (0.0, 0.6, 0.8)),
        ("revolute", (0.0, 0.0, 1.0)),
        ("revolute", (1.0, 0.0, 0.0)),
    ],
}


def _make_sim(num_envs: int, device: str) -> tuple[NewtonSim, ManiSkillScene]:
    sim = NewtonSim(
        num_envs=num_envs,
        cfg=NewtonSimConfig(spacing=0.0),
        physics_device=device,
        render_device=device,
    )
    return sim, ManiSkillScene(physics_sim=sim, render_sim=sim)


def _limits(kind: str) -> tuple[float, float]:
    return (-0.3, 0.3) if kind == "prismatic" else (-math.pi, math.pi)


def _build(
    scene: ManiSkillScene, axes: list[tuple[str, tuple[float, float, float]]]
) -> Articulation:
    """Base (fixed) -> body (multi-axis joint) -> tip (revolute joint)."""
    builder = scene.create_articulation_builder()
    base = builder.create_link_builder()
    base.set_name("base").set_mass_and_inertia(1.0, inertia=(0.1, 0.1, 0.1))
    body = builder.create_link_builder(base)
    body.set_name("body").set_mass_and_inertia(1.0, inertia=(0.02, 0.03, 0.04))
    body.set_joint_properties(
        MultiAxisJointRecord(
            name="d6",
            pose_in_parent=POSE_IN_PARENT,
            pose_in_child=POSE_IN_CHILD,
            axes=tuple(
                JointAxisRecord(
                    name=f"axis{i}",
                    kind=kind,  # pyright: ignore[reportArgumentType]
                    axis=direction,
                    limits=_limits(kind),
                    drive=DriveRecord(
                        mode="position", stiffness=100.0 * (i + 1), damping=10.0
                    ),
                )
                for i, (kind, direction) in enumerate(axes)
            ),
        )
    )
    tip = builder.create_link_builder(body)
    tip.set_name("tip").set_mass_and_inertia(0.5, inertia=(0.01, 0.01, 0.01))
    tip.set_joint_properties(
        RevoluteJointRecord(
            name="tip_hinge",
            limits=(-2.0, 2.0),
            pose_in_parent=TIP_IN_PARENT,
            drive=DriveRecord(mode="position", stiffness=50.0, damping=5.0),
        )
    )
    for link in builder.link_builders:
        link.set_disable_gravity(True)
    builder.set_initial_pose(
        Pose(list(BASE_POSE.position), list(BASE_POSE.orientation))
    )
    return builder.build("chain", fix_root_link=True)


def _frame(record: PoseRecord) -> Frame:
    return np.asarray(record.position, dtype=np.float64), Rotation.from_quat(
        record.orientation
    )


def _mul(a: Frame, b: Frame) -> Frame:
    return a[0] + a[1].apply(b[0]), a[1] * b[1]


def _inv(a: Frame) -> Frame:
    rotation = a[1].inv()
    return -rotation.apply(a[0]), rotation


def _reference_poses(
    axes: list[tuple[str, tuple[float, float, float]]], qpos: np.ndarray
) -> list[Frame]:
    """World poses of base, body and tip by MuJoCo's rule, in float64.

    The slides translate along their axes in the joint frame, then the hinges rotate in
    order, each about its axis in the frame left by the previous rotations.
    """
    base = _frame(BASE_POSE)
    translation = np.zeros(3)
    rotation: Rotation = Rotation.identity()
    for (kind, direction), q in zip(axes, qpos[: len(axes)]):
        if kind == "prismatic":
            translation += np.asarray(direction) * q
        else:
            step = Rotation.from_rotvec(np.asarray(direction) * q)
            rotation = cast(Rotation, rotation * step)
    motion: Frame = (translation, rotation)
    body = _mul(
        _mul(_mul(base, _frame(POSE_IN_PARENT)), motion), _inv(_frame(POSE_IN_CHILD))
    )
    hinge = (np.zeros(3), Rotation.from_rotvec([qpos[len(axes)], 0.0, 0.0]))
    tip = _mul(_mul(body, _frame(TIP_IN_PARENT)), hinge)
    return [base, body, tip]


def _random_qpos(
    axes: list[tuple[str, tuple[float, float, float]]], rng: np.random.Generator, n: int
) -> np.ndarray:
    columns = [rng.uniform(*_limits(kind), size=n) for kind, _ in axes]
    columns.append(rng.uniform(-2.0, 2.0, size=n))
    return np.stack(columns, axis=1).astype(np.float32)


@pytest.mark.parametrize("name", list(AXIS_SETS))
def test_multi_axis_joint_layout_and_kinematics(name: str) -> None:
    axes = AXIS_SETS[name]
    num_envs = 64
    sim, scene = _make_sim(num_envs, "cpu")
    chain = _build(scene, axes)
    sim.compile_physical_scene()

    # One MS4 joint per axis, all into the body link, in qpos order after the root.
    names = [joint.name for joint in chain.joints]
    assert names[1:] == [f"axis{i}" for i in range(len(axes))] + ["tip_hinge"]
    assert [joint.child_link_index for joint in chain.joints] == [0] + [1] * len(
        axes
    ) + [2]
    assert [joint.index for joint in chain.joints] == list(range(len(axes) + 2))
    assert [joint.type for joint in chain.joints[1:]] == [kind for kind, _ in axes] + [
        "revolute"
    ]
    assert [joint.active_index for joint in chain.joints] == [None] + list(
        range(len(axes) + 1)
    )
    assert chain.dof == len(axes) + 1
    body_joints = cast(NewtonArticulation, chain.physics_articulation).links[1].joints
    assert [joint.name for joint in body_joints] == [
        f"axis{i}" for i in range(len(axes))
    ]

    # Each axis frame's x-axis points along the axis, in the parent link frame.
    for joint, (_, direction) in zip(chain.joints[1:], axes):
        pose = joint.pose_in_parent
        quat = np.asarray(_numpy(pose.raw_pose), dtype=np.float64)[0, 3:]
        x_axis = Rotation.from_quat(quat).apply([1.0, 0.0, 0.0])
        expected = Rotation.from_quat(POSE_IN_PARENT.orientation).apply(direction)
        np.testing.assert_allclose(x_axis, expected, atol=1e-6)

    # Per-axis drives land on the axis' own DOF.
    stiffness = [float(_numpy(joint.stiffness)[0]) for joint in chain.active_joints]
    assert stiffness == pytest.approx(
        [100.0 * (i + 1) for i in range(len(axes))] + [50.0]
    )

    # Forward kinematics at random positions against the float64 reference.
    qpos = _random_qpos(axes, np.random.default_rng(7), num_envs)
    chain.qpos = qpos
    np.testing.assert_array_equal(_numpy(chain.qpos), qpos)
    poses = [link.pose.numpy() for link in chain.links]
    for env in range(num_envs):
        reference = _reference_poses(axes, qpos[env].astype(np.float64))
        for link, (position, rotation) in enumerate(reference):
            actual = poses[link][env]
            position_error = float(np.abs(actual[:3] - position).max())
            angle_error = float(
                (Rotation.from_quat(actual[3:]).inv() * rotation).magnitude()
            )
            assert position_error < FK_TOLERANCE, (name, env, link, position_error)
            assert angle_error < FK_TOLERANCE, (name, env, link, angle_error)
    sim.close()


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu_sim)]
)
def test_multi_axis_joint_tracks_per_axis_targets(device: str) -> None:
    if device.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA is not available")
    axes = AXIS_SETS["slide_slide_hinge"]
    sim, scene = _make_sim(4, device)
    chain = _build(scene, axes)
    sim.compile_physical_scene()
    targets = np.array(
        [
            [0.1, -0.05, 0.4, 0.3],
            [-0.2, 0.1, -0.6, -0.5],
            [0.0, 0.2, 1.0, 0.0],
            [0.05, 0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    chain.set_joint_drive_targets(targets)
    for _ in range(2 * sim.cfg.control_freq):
        sim.control_step()
    qpos = np.asarray(_numpy(chain.qpos), dtype=np.float64)
    assert np.isfinite(qpos).all()
    np.testing.assert_allclose(qpos, targets, atol=1e-2)
    sim.close()
