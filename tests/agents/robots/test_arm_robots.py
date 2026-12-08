# Verifies the robot arms copied from ManiSkill 3 in Empty-v1 with 1 and 1024
# environments: their links against Newton's own URDF importer, their rest keyframe
# and two seconds of tracking a fixed joint position target.

from typing import Any, cast

import newton
import numpy as np
import pytest
import warp as wp

from mani_skill.agents.base_agent import BaseAgent
from mani_skill.agents.robots import SO100
from mani_skill.envs.make import make
from mani_skill.envs.tasks.empty import EmptyEnv
from mani_skill.sim.core.entities.articulation import Articulation

Array = np.ndarray[Any, Any]

TARGET_OFFSETS: dict[str, list[float]] = {
    "xarm6_nogripper": [0.3, 0.3, -0.3, 0.3, -0.3, 0.3],
    "so100": [0.3, 0.3, -0.3, -0.3, 0.3, 0.3],
}
"""Joint targets relative to the rest keyframe, inside the joint limits."""
SECONDS = 2.0
TRACKING_TOLERANCE = 1e-3
POSE_TOLERANCE = 1e-5


def _numpy(value: Any) -> Array:
    return cast(Array, value.numpy())


def _short(label: str) -> str:
    return label.split("/")[-1]


def _reference_link_poses(
    urdf_path: str, joint_names: list[str], qpos: Array, device: str
) -> dict[str, Array]:
    """Load the URDF with Newton's importer, run FK and return link poses by name."""
    robot: Any = newton.ModelBuilder()
    robot.add_urdf(
        urdf_path,
        xform=wp.transform((0.0, 0.0, 0.0), wp.quat_identity()),
        floating=False,
        collapse_fixed_joints=False,
        enable_self_collisions=False,
    )
    scene = newton.ModelBuilder()
    scene.replicate(robot, copy_count=qpos.shape[0], spacing=(0.0, 0.0, 0.0))
    model: Any = scene.finalize(device=device)

    column = {name: index for index, name in enumerate(joint_names)}
    joint_q = _numpy(model.joint_q).copy()
    q_start = _numpy(model.joint_q_start)
    joint_world = _numpy(model.joint_world)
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
    body_q = _numpy(state.body_q)
    body_world = _numpy(model.body_world)
    poses: dict[str, Array] = {}
    for body, label in enumerate(model.body_label):
        poses.setdefault(_short(label), np.zeros((qpos.shape[0], 7)))[
            body_world[body]
        ] = body_q[body]
    return poses


def _pose_errors(actual: Array, expected: Array) -> tuple[float, float]:
    """Return the largest position (m) and rotation (rad) differences."""
    actual = actual.astype(np.float64)
    expected = expected.astype(np.float64)
    position = np.linalg.norm(actual[:, :3] - expected[:, :3], axis=1)
    qa = actual[:, 3:] / np.linalg.norm(actual[:, 3:], axis=1, keepdims=True)
    qb = expected[:, 3:] / np.linalg.norm(expected[:, 3:], axis=1, keepdims=True)
    # Relative rotation conj(qa) * qb; its angle is 2 * atan2(|xyz|, |w|).
    w = np.sum(qa * qb, axis=1)
    xyz = (
        qa[:, 3:4] * qb[:, :3] - qb[:, 3:4] * qa[:, :3] - np.cross(qa[:, :3], qb[:, :3])
    )
    rotation = 2.0 * np.arctan2(np.linalg.norm(xyz, axis=1), np.abs(w))
    return float(position.max()), float(rotation.max())


def _check_links_match_newton_importer(
    agent: BaseAgent, robot: Articulation, num_envs: int
) -> None:
    limits = _numpy(robot.get_qlimits())[0]
    rng = np.random.default_rng(num_envs)
    qpos = rng.uniform(
        np.clip(limits[:, 0], -np.pi, np.pi),
        np.clip(limits[:, 1], -np.pi, np.pi),
        size=(num_envs, robot.dof),
    ).astype(np.float32)
    robot.set_qpos(qpos)
    names = [joint.name for joint in robot.active_joints]
    device = str(cast(Any, robot.get_qpos()).device)
    urdf_path = type(agent).urdf_path
    assert urdf_path is not None
    expected = _reference_link_poses(urdf_path, names, qpos, device)
    assert set(expected) == set(robot.links_map)
    for link in robot.links:
        position, rotation = _pose_errors(_numpy(link.pose), expected[link.name])
        assert position < POSE_TOLERANCE, (link.name, position)
        assert rotation < POSE_TOLERANCE, (link.name, rotation)


def _check_robot(uid: str, num_envs: int, physics_backend: str) -> None:
    env = make(
        "Empty-v1",
        obs_mode="none",
        num_envs=num_envs,
        physics_backend=physics_backend,
        render_backend=physics_backend.replace("mj_warp", "warp"),
        robot_uids=uid,
    )
    assert isinstance(env, EmptyEnv)
    agent = env.agent
    assert agent is not None and agent.uid == uid
    robot = agent.robot
    assert env.action_space.shape == (num_envs, robot.dof)

    _check_links_match_newton_importer(agent, robot, num_envs)

    env.reset()
    rest = np.asarray(agent.keyframes["rest"].qpos, dtype=np.float32)
    np.testing.assert_allclose(
        _numpy(robot.get_qpos()), np.tile(rest, (num_envs, 1)), atol=1e-6
    )
    target = rest + np.asarray(TARGET_OFFSETS[uid], dtype=np.float32)
    limits = _numpy(robot.get_qlimits())[0]
    assert np.all((target > limits[:, 0]) & (target < limits[:, 1]))
    for _ in range(round(SECONDS * env.sim_config.control_freq)):
        env.step(target)
    error = np.abs(_numpy(robot.get_qpos()) - target)
    env.scene.close()
    assert error.max() < TRACKING_TOLERANCE, error.max(axis=0)


@pytest.mark.parametrize("uid", sorted(TARGET_OFFSETS))
def test_robot_in_one_env(uid: str) -> None:
    _check_robot(uid, 1, "newton.mj_warp:cpu")


@pytest.mark.gpu_sim
@pytest.mark.parametrize("uid", sorted(TARGET_OFFSETS))
def test_robot_in_1024_envs(uid: str) -> None:
    if not wp.is_cuda_available():
        pytest.skip("CUDA is not available")
    _check_robot(uid, 1024, "newton.mj_warp:cuda")


def _check_so100_tcp(num_envs: int, physics_backend: str) -> None:
    env = make(
        "Empty-v1",
        obs_mode="none",
        num_envs=num_envs,
        physics_backend=physics_backend,
        render_backend=physics_backend.replace("mj_warp", "warp"),
        robot_uids="so100",
    )
    agent = env.agent
    assert isinstance(agent, SO100)
    qpos = np.array(
        [[0.3, -0.5, 0.8, 0.2, -0.4, 0.5], [-0.2, 0.4, -0.6, -0.3, 0.7, -0.9]]
    )
    agent.robot.set_qpos(np.resize(qpos, (num_envs, 6)).astype(np.float32))
    pose = agent.tcp_pose
    assert str(cast(Any, pose.raw_pose).device) == str(
        cast(Any, agent.robot.get_qpos()).device
    )
    tcp = _numpy(pose)
    tip1 = _numpy(agent.finger1_tip.pose)
    tip2 = _numpy(agent.finger2_tip.pose)
    jaw = _numpy(agent.finger1_link.pose)
    np.testing.assert_allclose(tcp[:, :3], 0.5 * (tip1[:, :3] + tip2[:, :3]), atol=1e-7)
    np.testing.assert_array_equal(tcp[:, 3:], jaw[:, 3:])
    # The jaws are apart, so the midpoint is not a tip.
    assert np.linalg.norm(tip1[:, :3] - tip2[:, :3], axis=1).min() > 1e-3
    env.scene.close()


def test_so100_tcp_is_between_the_jaw_tips() -> None:
    _check_so100_tcp(2, "newton.mj_warp:cpu")


@pytest.mark.gpu_sim
def test_so100_tcp_is_between_the_jaw_tips_on_gpu() -> None:
    if not wp.is_cuda_available():
        pytest.skip("CUDA is not available")
    _check_so100_tcp(1024, "newton.mj_warp:cuda")
