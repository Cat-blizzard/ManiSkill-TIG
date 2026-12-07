# Verifies Newton articulation compilation, index layout and batched state access with Panda.

import warnings
from dataclasses import replace
from pathlib import Path
from typing import cast

import newton
import numpy as np
import pytest
import warp as wp
from newton.selection import ArticulationView

import mani_skill
from mani_skill.envs.scene import ManiSkillScene
from mani_skill.sim.core.builders.articulation import ArticulationBuilder
from mani_skill.sim.core.builders.records import (
    DriveRecord,
    PoseRecord,
    RevoluteJointRecord,
)
from mani_skill.sim.core.entities.actor import Actor
from mani_skill.sim.core.entities.articulation import Articulation
from mani_skill.sim.core.pose import Pose
from mani_skill.sim.newton.entities.articulation import NewtonArticulation
from mani_skill.sim.newton.sim import NewtonSim, NewtonSimConfig

PANDA_URDF = str(
    Path(mani_skill.__file__).parent / "assets" / "robots" / "panda" / "panda_v2.urdf"
)
PANDA_REST = np.array(
    [0.0, np.pi / 8, 0.0, -5 * np.pi / 8, 0.0, 3 * np.pi / 4, np.pi / 4, 0.04, 0.04],
    dtype=np.float32,
)
PANDA_POSITION = (-0.615, 0.0, 0.0)
# Drive gains of ManiSkill 3's Panda arm and gripper controllers.
STIFFNESS, DAMPING, FORCE_LIMIT = 1e3, 1e2, 100.0


# ---------------------------------------------------------------------------- #
# Scene helpers
# ---------------------------------------------------------------------------- #
def _make_sim(num_envs: int, device: str = "cpu") -> tuple[NewtonSim, ManiSkillScene]:
    sim = NewtonSim(
        num_envs=num_envs,
        cfg=NewtonSimConfig(spacing=0.0),
        physics_device=device,
        render_device=device,
    )
    return sim, ManiSkillScene(physics_sim=sim, render_sim=sim)


def _add_props(scene: ManiSkillScene) -> Actor:
    """Add a kinematic table, a ground plane in scene 0 and a cube; return the cube."""
    table = scene.create_actor_builder()
    table.add_box_collision(pose=Pose((0.0, 0.0, -0.01)), half_size=(1.2, 0.6, 0.01))
    table.set_initial_pose(Pose((-0.12, 0.0, 0.0)))
    table.build_kinematic(name="table")
    plane = scene.create_actor_builder()
    plane.add_plane_collision(pose=Pose((0.0, 0.0, -0.92)))
    plane.set_scene_idxs([0])
    plane.build_static(name="plane")
    cube = scene.create_actor_builder()
    cube.add_box_collision(half_size=(0.02, 0.02, 0.02))
    cube.set_initial_pose(Pose((0.1, 0.0, 0.02)))
    return cube.build(name="cube")


def _panda_builder(
    scene: ManiSkillScene,
    name: str = "panda",
    position: tuple[float, float, float] = PANDA_POSITION,
    gains: bool = True,
) -> ArticulationBuilder:
    """Load Panda like ManiSkill 3 does: gravity-compensated, with drive gains."""
    loader = scene.create_urdf_loader()
    loader.name = name
    builder = loader.load_file_as_articulation_builder(PANDA_URDF)
    builder.set_initial_pose(Pose(position))
    for link in builder.link_builders:
        link.set_disable_gravity(True)
        record = link.joint_record
        if gains and record.drive is not None:
            link.set_joint_properties(
                replace(
                    record,
                    drive=replace(
                        record.drive,
                        stiffness=STIFFNESS,
                        damping=DAMPING,
                        force_limit=FORCE_LIMIT,
                    ),
                )
            )
    return builder


def _newton(articulation: Articulation) -> NewtonArticulation:
    return cast(NewtonArticulation, articulation.physics_articulation)


def _random_qpos(rng: np.random.Generator, num_envs: int) -> np.ndarray:
    """Sample Panda joint positions inside the limits, with equal fingers."""
    lower = np.array(
        [-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973, 0.0]
    )
    upper = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973, 0.04])
    sample = rng.uniform(lower, upper, size=(num_envs, 8))
    return np.concatenate([sample, sample[:, 7:]], axis=1).astype(np.float32)


# ---------------------------------------------------------------------------- #
# Reference: the same URDF through Newton's own importer
# ---------------------------------------------------------------------------- #
def _reference_model(
    num_envs: int, position: tuple[float, float, float], device: str
) -> newton.Model:
    builder = newton.ModelBuilder()
    builder.add_urdf(
        PANDA_URDF,
        xform=wp.transform(position, wp.quat_identity()),
        floating=False,
        collapse_fixed_joints=False,
        enable_self_collisions=False,
    )
    scene = newton.ModelBuilder()
    scene.replicate(builder, copy_count=num_envs, spacing=(0.0, 0.0, 0.0))
    return scene.finalize(device=device)


def _short(label: str) -> str:
    return label.split("/")[-1]


def _reference_link_poses(
    model: newton.Model, joint_names: list[str], qpos: np.ndarray
) -> dict[str, np.ndarray]:
    """Run Newton FK on the reference model; return world poses by link name."""
    num_envs = qpos.shape[0]
    column = {name: index for index, name in enumerate(joint_names)}
    joint_q = model.joint_q.numpy().copy()
    q_start = model.joint_q_start.numpy()
    joint_world = model.joint_world.numpy()
    for joint, label in enumerate(model.joint_label):
        if _short(label) in column:
            joint_q[q_start[joint]] = qpos[joint_world[joint], column[_short(label)]]
    state = model.state()
    newton.eval_fk(
        model,
        wp.array(joint_q, dtype=wp.float32, device=model.device),
        model.joint_qd,
        state,
    )
    body_q = state.body_q.numpy()
    body_world = model.body_world.numpy()
    poses: dict[str, np.ndarray] = {}
    for body, label in enumerate(model.body_label):
        poses.setdefault(_short(label), np.zeros((num_envs, 7)))[body_world[body]] = (
            body_q[body]
        )
    return poses


def _assert_poses_close(actual: np.ndarray, expected: np.ndarray, name: str) -> None:
    """Position difference < 1e-5 m and rotation difference < 1e-5 rad."""
    actual = actual.astype(np.float64)
    expected = expected.astype(np.float64)
    position_error = np.linalg.norm(actual[:, :3] - expected[:, :3], axis=1)
    qa = actual[:, 3:] / np.linalg.norm(actual[:, 3:], axis=1, keepdims=True)
    qb = expected[:, 3:] / np.linalg.norm(expected[:, 3:], axis=1, keepdims=True)
    # Relative rotation conj(qa) * qb; its angle is 2 * atan2(|xyz|, |w|).
    w = np.sum(qa * qb, axis=1)
    xyz = (
        qa[:, 3:4] * qb[:, :3] - qb[:, 3:4] * qa[:, :3] - np.cross(qa[:, :3], qb[:, :3])
    )
    angle_error = 2.0 * np.arctan2(np.linalg.norm(xyz, axis=1), np.abs(w))
    assert position_error.max() < 1e-5, (name, position_error.max())
    assert angle_error.max() < 1e-5, (name, angle_error.max())


def _assert_matches_reference(
    articulation: Articulation,
    qpos: np.ndarray,
    position: tuple[float, float, float],
    device: str,
) -> None:
    reference = _reference_model(qpos.shape[0], position, device)
    names = [joint.name for joint in articulation.active_joints]
    expected = _reference_link_poses(reference, names, qpos)
    assert set(expected) == set(articulation.links_map)
    for link in articulation.links:
        _assert_poses_close(link.pose.numpy(), expected[link.name], link.name)


# ---------------------------------------------------------------------------- #
# Compilation and indices
# ---------------------------------------------------------------------------- #
def test_panda_compiles_with_exact_global_indices() -> None:
    sim, scene = _make_sim(3)
    _add_props(scene)
    panda = _panda_builder(scene).build("panda")
    sim.compile_physical_scene()

    newton_panda = _newton(panda)
    assert panda.dof == 9
    assert [joint.name for joint in panda.active_joints] == [
        f"panda_joint{i}" for i in range(1, 8)
    ] + ["panda_finger_joint1", "panda_finger_joint2"]
    assert panda.fixed_root_link
    assert len(panda.links) == 15 and len(panda.joints) == 15

    model = sim.model
    bodies = newton_panda.link_body_indices.numpy()
    starts = model.body_world_start.numpy()
    # Template: __root__, table, cube, then the 15 Panda links.
    for world in range(3):
        np.testing.assert_array_equal(bodies[world], starts[world] + 3 + np.arange(15))
        labels = [model.body_label[i] for i in bodies[world]]
        assert labels == [f"panda/{link.name}" for link in panda.links]
    np.testing.assert_array_equal(
        newton_panda.articulation_indices.numpy(),
        model.articulation_world_start.numpy()[:3] + 3,
    )
    gravcomp = model.mujoco.gravcomp.numpy()  # pyright: ignore[reportAttributeAccessIssue]
    np.testing.assert_array_equal(gravcomp[bodies.reshape(-1)], 1.0)
    assert gravcomp[0] == 0.0
    sim.close()


def test_panda_qpos_round_trip_matches_articulation_view() -> None:
    sim, scene = _make_sim(3)
    _add_props(scene)
    panda = _panda_builder(scene).build("panda")
    sim.compile_physical_scene()

    qpos = _random_qpos(np.random.default_rng(0), 3)
    panda.qpos = qpos
    np.testing.assert_array_equal(panda.qpos.numpy(), qpos)
    np.testing.assert_array_equal(
        panda.find_joint_by_name("panda_joint4").qpos.numpy(), qpos[:, 3]
    )

    view = ArticulationView(sim.model, "panda")
    np.testing.assert_array_equal(
        view.get_dof_positions(sim.state).numpy().reshape(3, 9), qpos
    )
    np.testing.assert_array_equal(
        view.get_root_transforms(sim.model).numpy().reshape(3, 7),
        panda.root_pose.numpy(),
    )
    np.testing.assert_allclose(
        panda.root_pose.numpy(), [[*PANDA_POSITION, 0.0, 0.0, 0.0, 1.0]] * 3
    )
    np.testing.assert_allclose(
        panda.qlimits.numpy()[0, 3], [-3.0718, -0.0698], rtol=0, atol=1e-6
    )

    qvel = np.arange(27, dtype=np.float32).reshape(3, 9) * 0.01
    panda.qvel = qvel
    np.testing.assert_array_equal(panda.qvel.numpy(), qvel)
    np.testing.assert_array_equal(
        view.get_dof_velocities(sim.state).numpy().reshape(3, 9), qvel
    )
    sim.close()


@pytest.mark.parametrize("num_envs", [1, 3])
def test_panda_link_poses_match_newton_add_urdf(num_envs: int) -> None:
    sim, scene = _make_sim(num_envs)
    _add_props(scene)
    panda = _panda_builder(scene).build("panda")
    sim.compile_physical_scene()

    qpos = _random_qpos(np.random.default_rng(num_envs), num_envs)
    panda.qpos = qpos
    _assert_matches_reference(panda, qpos, PANDA_POSITION, "cpu")
    sim.close()


def test_panda_physical_properties_match_newton_add_urdf() -> None:
    sim, scene = _make_sim(1)
    panda = _panda_builder(scene, gains=False).build("panda")
    sim.compile_physical_scene()
    model = sim.model
    reference = _reference_model(1, PANDA_POSITION, "cpu")

    ours = {
        _short(model.body_label[i]): i
        for i in _newton(panda).link_body_indices.numpy()[0]
    }
    theirs = {_short(label): i for i, label in enumerate(reference.body_label)}
    assert ours.keys() == theirs.keys()
    mass_a, mass_b = model.body_mass.numpy(), reference.body_mass.numpy()
    com_a, com_b = model.body_com.numpy(), reference.body_com.numpy()
    inertia_a, inertia_b = model.body_inertia.numpy(), reference.body_inertia.numpy()
    for name, a in ours.items():
        b = theirs[name]
        np.testing.assert_allclose(mass_a[a], mass_b[b], rtol=1e-6, err_msg=name)
        np.testing.assert_allclose(
            com_a[a], com_b[b], rtol=1e-6, atol=1e-9, err_msg=name
        )
        scale = max(float(np.abs(inertia_b[b]).max()), 1e-12)
        np.testing.assert_allclose(
            inertia_a[a], inertia_b[b], rtol=0, atol=1e-6 * scale, err_msg=name
        )

    # Limits and force limits of every active joint, matched by name.
    dof_a = {
        joint.name: model.joint_qd_start.numpy()[i]
        for joint, i in zip(panda.joints, _newton(panda)._joint_indices.numpy()[0])
        if joint.active_index is not None
    }
    dof_b = {
        _short(label): reference.joint_qd_start.numpy()[i]
        for i, label in enumerate(reference.joint_label)
        if reference.joint_dof_dim.numpy()[i].sum() == 1
    }
    assert dof_a.keys() == dof_b.keys()
    for field in ("joint_limit_lower", "joint_limit_upper", "joint_effort_limit"):
        a_values = getattr(model, field).numpy()
        b_values = getattr(reference, field).numpy()
        for name in dof_a:
            assert a_values[dof_a[name]] == pytest.approx(b_values[dof_b[name]]), (
                field,
                name,
            )
    order_a = sorted(dof_a, key=lambda name: dof_a[name])
    order_b = sorted(dof_b, key=lambda name: dof_b[name])
    if order_a != order_b:
        warnings.warn(
            f"DOF order differs from add_urdf: {order_a} vs {order_b}", stacklevel=1
        )
    sim.close()


def test_two_pandas_and_actors_keep_their_own_state() -> None:
    sim, scene = _make_sim(3)
    cube = _add_props(scene)
    first_position, second_position = (-0.615, 0.3, 0.0), (0.615, -0.3, 0.0)
    first = _panda_builder(scene, "panda_a", first_position).build()
    second = _panda_builder(scene, "panda_b", second_position).build()
    sim.compile_physical_scene()

    rng = np.random.default_rng(7)
    first_qpos, second_qpos = _random_qpos(rng, 3), _random_qpos(rng, 3)
    first.qpos = first_qpos
    second.qpos = second_qpos
    np.testing.assert_array_equal(first.qpos.numpy(), first_qpos)
    np.testing.assert_array_equal(second.qpos.numpy(), second_qpos)
    _assert_matches_reference(first, first_qpos, first_position, "cpu")
    _assert_matches_reference(second, second_qpos, second_position, "cpu")

    def snapshot() -> dict[str, np.ndarray]:
        poses = {f"a/{link.name}": link.pose.numpy() for link in first.links}
        poses.update({f"b/{link.name}": link.pose.numpy() for link in second.links})
        poses["cube"] = cube.pose.numpy()
        poses["a/qpos"] = first.qpos.numpy()
        poses["b/qpos"] = second.qpos.numpy()
        return poses

    before = snapshot()
    edited = first_qpos[1] + np.float32(0.05)
    first.set_qpos(edited[None], env_idx=[1])
    after = snapshot()
    for key, value in before.items():
        if key.startswith("a/"):
            np.testing.assert_array_equal(
                after[key][[0, 2]], value[[0, 2]], err_msg=key
            )
        else:
            np.testing.assert_array_equal(after[key], value, err_msg=key)
    np.testing.assert_array_equal(after["a/qpos"][1], edited)
    assert not np.array_equal(after["a/panda_hand"][1], before["a/panda_hand"][1])
    first_qpos[1] = edited
    _assert_matches_reference(first, first_qpos, first_position, "cpu")

    # Moving the cube recovers only the cube's joint coordinates.
    cube.pose = Pose([[0.2, 0.1, 0.02], [0.0, 0.2, 0.02], [0.1, 0.1, 0.5]])
    np.testing.assert_array_equal(first.qpos.numpy(), after["a/qpos"])
    np.testing.assert_array_equal(second.qpos.numpy(), after["b/qpos"])
    sim.close()


# ---------------------------------------------------------------------------- #
# Drives
# ---------------------------------------------------------------------------- #
def test_drive_targets_by_name_and_environment() -> None:
    sim, scene = _make_sim(3)
    panda = _panda_builder(scene).build("panda")
    sim.compile_physical_scene()

    panda.set_joint_drive_targets(PANDA_REST)
    np.testing.assert_array_equal(
        panda.drive_targets.numpy(), np.tile(PANDA_REST, (3, 1))
    )
    panda.set_joint_drive_targets(
        [[0.01, 0.02]],
        joints=["panda_finger_joint1", "panda_finger_joint2"],
        env_idx=[2],
    )
    targets = panda.get_drive_targets(
        ["panda_finger_joint1", "panda_finger_joint2"]
    ).numpy()
    np.testing.assert_allclose(targets, [[0.04, 0.04], [0.04, 0.04], [0.01, 0.02]])
    finger = panda.find_joint_by_name("panda_finger_joint1")
    np.testing.assert_allclose(finger.drive_target.numpy(), [0.04, 0.04, 0.01])

    panda.qf = np.ones((1, 9), dtype=np.float32)
    np.testing.assert_array_equal(panda.qf.numpy(), np.ones((3, 9)))
    with pytest.raises(ValueError, match="rows"):
        panda.set_qpos(np.zeros((2, 9), dtype=np.float32))
    with pytest.raises(ValueError, match="values per environment"):
        panda.set_qpos(np.zeros((3, 8), dtype=np.float32))
    with pytest.raises(ValueError, match="not an active joint"):
        panda.set_joint_drive_targets([0.0], joints=["panda_joint8"])
    sim.close()


def test_drive_mode_is_fixed_at_build_time() -> None:
    sim, scene = _make_sim(2)
    builder = _panda_builder(scene)
    hand = builder.link_builders[1]
    record = cast(RevoluteJointRecord, hand.joint_record)
    assert record.drive is not None
    hand.set_joint_properties(
        replace(record, drive=replace(record.drive, mode="position_velocity"))
    )
    panda = builder.build("panda")
    sim.compile_physical_scene()

    joint1 = panda.find_joint_by_name("panda_joint1")
    joint2 = panda.find_joint_by_name("panda_joint2")
    assert joint1.drive_mode == "position_velocity"
    assert joint2.drive_mode == "position"
    joint1.drive_velocity_target = 0.5
    np.testing.assert_allclose(joint1.drive_velocity_target.numpy(), [0.5, 0.5])
    with pytest.raises(ValueError, match="velocity targets"):
        joint2.drive_velocity_target = 0.5
    with pytest.raises(ValueError, match="velocity targets"):
        panda.set_joint_drive_velocity_targets(np.zeros(9, dtype=np.float32))
    with pytest.raises(ValueError, match="cannot change"):
        joint2.set_drive_properties(1.0, 1.0, mode="velocity")
    sim.close()


def test_drive_properties_and_limits_per_environment() -> None:
    sim, scene = _make_sim(3)
    panda = _panda_builder(scene).build("panda")
    sim.compile_physical_scene()
    joint = panda.find_joint_by_name("panda_joint3")

    np.testing.assert_array_equal(joint.stiffness.numpy(), [STIFFNESS] * 3)
    joint.set_drive_properties(5.0, 0.5, force_limit=7.0, env_idx=[1])
    np.testing.assert_array_equal(joint.stiffness.numpy(), [STIFFNESS, 5.0, STIFFNESS])
    np.testing.assert_array_equal(joint.damping.numpy(), [DAMPING, 0.5, DAMPING])
    np.testing.assert_array_equal(
        joint.force_limit.numpy(), [FORCE_LIMIT, 7.0, FORCE_LIMIT]
    )

    joint.limits = [[-1.0, 1.0]]
    np.testing.assert_array_equal(joint.limits.numpy(), [[-1.0, 1.0]] * 3)
    np.testing.assert_array_equal(panda.qlimits.numpy()[:, 2], [[-1.0, 1.0]] * 3)
    joint.friction = 0.25
    np.testing.assert_array_equal(joint.friction.numpy(), [0.25] * 3)
    joint.armature = 0.1
    np.testing.assert_allclose(joint.armature.numpy(), [0.1] * 3)
    sim.control_step()
    sim.close()


@pytest.mark.parametrize("gains_at_build", [True, False])
def test_panda_tracks_fixed_targets_on_cpu(gains_at_build: bool) -> None:
    sim, scene = _make_sim(2)
    panda = _panda_builder(scene, gains=gains_at_build).build("panda")
    sim.compile_physical_scene()
    if not gains_at_build:
        for joint in panda.active_joints:
            joint.set_drive_properties(STIFFNESS, DAMPING, FORCE_LIMIT)

    targets = np.tile(PANDA_REST, (2, 1))
    targets[0, :7] += 0.1
    targets[1, :7] -= 0.1
    targets[:, 7:] = [[0.02, 0.02], [0.03, 0.03]]
    panda.qpos = PANDA_REST
    panda.set_joint_drive_targets(targets)
    for _ in range(120):  # 2 s at 60 Hz control, 240 Hz physics
        sim.control_step()
    error = np.abs(panda.qpos.numpy() - targets)
    assert error.max() < 1e-3, error.max(axis=0)
    sim.close()


# ---------------------------------------------------------------------------- #
# Roots
# ---------------------------------------------------------------------------- #
def test_fixed_root_pose_moves_the_whole_robot() -> None:
    sim, scene = _make_sim(2)
    panda = _panda_builder(scene).build("panda")
    sim.compile_physical_scene()
    panda.qpos = PANDA_REST
    panda.set_joint_drive_targets(PANDA_REST)
    hand_before = panda.find_link_by_name("panda_hand").pose.numpy()

    new_root = Pose([0.0, 0.5, 0.2], [0.0, 0.0, 0.0, 1.0])
    panda.set_root_pose(new_root, env_idx=[1])
    np.testing.assert_allclose(
        panda.root_pose.numpy(),
        [[*PANDA_POSITION, 0, 0, 0, 1], [0.0, 0.5, 0.2, 0, 0, 0, 1]],
        atol=1e-7,
    )
    hand = panda.find_link_by_name("panda_hand").pose.numpy()
    np.testing.assert_array_equal(hand[0], hand_before[0])
    np.testing.assert_allclose(
        hand[1, :3] - hand_before[1, :3], [0.615, 0.5, 0.2], atol=1e-6
    )
    for _ in range(10):
        sim.control_step()
    np.testing.assert_allclose(
        panda.links[0].pose.numpy()[1], [0.0, 0.5, 0.2, 0, 0, 0, 1], atol=1e-6
    )
    np.testing.assert_allclose(
        panda.find_link_by_name("panda_hand").pose.numpy()[:, :3],
        hand[:, :3],
        atol=1e-4,
    )
    with pytest.raises(ValueError, match="fixed root"):
        panda.root_linear_velocity = [0.0, 0.0, 1.0]
    with pytest.raises(ValueError, match="not the root"):
        panda.links[3].pose = new_root
    sim.close()


def test_floating_root_articulation() -> None:
    sim, scene = _make_sim(2)
    builder = scene.create_articulation_builder()
    base = builder.create_link_builder()
    base.set_name("base").add_box_collision(half_size=(0.1, 0.1, 0.1))
    arm = builder.create_link_builder(base)
    arm.set_name("arm").add_box_collision(
        pose=Pose([0.2, 0.0, 0.0]), half_size=(0.2, 0.02, 0.02)
    )
    arm.set_joint_properties(
        RevoluteJointRecord(
            name="hinge",
            limits=(-1.0, 1.0),
            pose_in_parent=PoseRecord(
                position=(0.1, 0.0, 0.0),
                orientation=(0.0, -0.70710678, 0.0, 0.70710678),
            ),
            pose_in_child=PoseRecord(orientation=(0.0, -0.70710678, 0.0, 0.70710678)),
            drive=DriveRecord(mode="position_velocity", stiffness=10.0, damping=1.0),
        )
    )
    builder.set_initial_pose(Pose([0.0, 0.0, 1.0]))
    chain = builder.build("chain")
    sim.compile_physical_scene()

    assert not chain.fixed_root_link
    assert chain.dof == 1
    assert chain.joints[0].type == "free"
    np.testing.assert_allclose(
        chain.root_pose.numpy(), [[0, 0, 1, 0, 0, 0, 1]] * 2, atol=1e-7
    )

    # Rotate env 1 by 90 degrees about z and bend the hinge (about the z-axis).
    quarter = [0.0, 0.0, 0.70710678, 0.70710678]
    chain.set_root_pose(Pose([1.0, 2.0, 3.0], quarter), env_idx=[1])
    chain.qpos = [[0.0], [0.5]]
    root = chain.root_pose.numpy()
    np.testing.assert_allclose(root[1], [1, 2, 3, *quarter], atol=1e-6)
    arm_pose = chain.links[1].pose.numpy()
    np.testing.assert_allclose(arm_pose[0, :3], [0.1, 0.0, 1.0], atol=1e-6)
    np.testing.assert_allclose(arm_pose[1, :3], [1.0, 2.1, 3.0], atol=1e-6)
    yaw = 2.0 * np.arctan2(arm_pose[1, 5], arm_pose[1, 6])
    assert yaw == pytest.approx(np.pi / 2 + 0.5, abs=1e-5)

    chain.root_linear_velocity = [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]
    chain.set_root_angular_velocity([0.0, 0.0, 2.0], env_idx=[0])
    np.testing.assert_allclose(
        chain.root_linear_velocity.numpy(), [[0, 0, 1], [1, 0, 0]], atol=1e-6
    )
    np.testing.assert_allclose(
        chain.root_angular_velocity.numpy(), [[0, 0, 2], [0, 0, 0]], atol=1e-6
    )
    chain.joints[1].drive_velocity_target = 0.1
    sim.control_step()
    sim.close()


# ---------------------------------------------------------------------------- #
# Errors
# ---------------------------------------------------------------------------- #
def test_articulation_errors_before_and_after_compile() -> None:
    sim, scene = _make_sim(2)
    panda = _panda_builder(scene).build("panda")
    with pytest.raises(RuntimeError, match="compile the scene first"):
        panda.qpos  # noqa: B018
    with pytest.raises(ValueError, match="already exists"):
        _panda_builder(scene).build("panda")
    restricted = _panda_builder(scene, "restricted")
    restricted.set_scene_idxs([0])
    with pytest.raises(NotImplementedError, match="M6"):
        restricted.build()
    sim.compile_physical_scene()
    with pytest.raises(RuntimeError, match="after the scene is compiled"):
        _panda_builder(scene, "late").build()
    sim.close()


# ---------------------------------------------------------------------------- #
# GPU acceptance
# ---------------------------------------------------------------------------- #
def _require_cuda() -> None:
    if not wp.is_cuda_available():
        pytest.skip("CUDA is not available")


@pytest.mark.gpu_sim
def test_panda_loads_in_1024_gpu_envs_and_matches_newton_add_urdf() -> None:
    _require_cuda()
    sim, scene = _make_sim(1024, "cuda:0")
    _add_props(scene)
    panda = _panda_builder(scene).build("panda")
    sim.compile_physical_scene()

    qpos = _random_qpos(np.random.default_rng(1024), 1024)
    panda.qpos = qpos
    np.testing.assert_array_equal(panda.qpos.numpy(), qpos)
    view = ArticulationView(sim.model, "panda")
    np.testing.assert_array_equal(
        view.get_dof_positions(sim.state).numpy().reshape(1024, 9), qpos
    )
    _assert_matches_reference(panda, qpos, PANDA_POSITION, "cuda:0")

    edited = qpos.copy()
    edited[[3, 500]] = PANDA_REST
    panda.set_qpos(PANDA_REST, env_idx=[3, 500])
    np.testing.assert_array_equal(panda.qpos.numpy(), edited)
    sim.close()


@pytest.mark.gpu_sim
@pytest.mark.parametrize("num_envs", [1, 1024])
def test_panda_tracks_fixed_targets_within_2_seconds_on_gpu(num_envs: int) -> None:
    _require_cuda()
    sim, scene = _make_sim(num_envs, "cuda:0")
    _add_props(scene)
    panda = _panda_builder(scene, gains=False).build("panda")
    sim.compile_physical_scene()
    for joint in panda.active_joints:
        joint.set_drive_properties(STIFFNESS, DAMPING, FORCE_LIMIT)

    rng = np.random.default_rng(num_envs)
    offsets = np.where(rng.random((num_envs, 7)) < 0.5, -0.1, 0.1).astype(np.float32)
    targets = np.tile(PANDA_REST, (num_envs, 1))
    targets[:, :7] += offsets
    targets[:, 7:] = 0.02
    panda.qpos = PANDA_REST
    panda.qvel = np.zeros(9, dtype=np.float32)
    panda.set_joint_drive_targets(targets)
    for _ in range(120):  # 2 s at 60 Hz control, 240 Hz physics
        sim.control_step()
    error = np.abs(panda.qpos.numpy() - targets)
    assert error.max() < 1e-3, error.max(axis=0)
    sim.close()
