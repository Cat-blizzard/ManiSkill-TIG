# The speed scenes' joint targets come from a DH model of the Panda: it must agree with
# MS4's forward kinematics, and the targets must stay inside the joint limits.

import numpy as np

from benchmarks.scenes import throughput
from benchmarks.scenes.env import ParityEnv, SceneSpec


def test_dh_model_matches_ms4_forward_kinematics() -> None:
    env = ParityEnv(
        SceneSpec(
            name="dh", robot="panda", robot_position=(0.0, 0.0, 0.0), ground=False
        ),
        num_envs=1,
        device="cpu",
        control_mode="pd_joint_pos",
    )
    try:
        env.reset()
        assert env.agent is not None
        robot = env.agent.robot
        tcp = robot.find_link_by_name("panda_hand_tcp")
        rng = np.random.default_rng(0)
        for _ in range(5):
            arm = np.asarray(throughput.REST) + rng.uniform(-0.4, 0.4, 7)
            qpos = np.concatenate([arm, [0.04, 0.04]]).astype(np.float32)
            robot.set_qpos(qpos[None])
            pose = tcp.pose.numpy()[0]
            position, _ = throughput.panda_tcp(arm)
            assert np.abs(pose[:3] - position).max() < 1e-5
    finally:
        env.close()


def test_motions_stay_inside_the_joint_limits() -> None:
    low = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
    high = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])
    for motion in (
        throughput.t1_motion(),
        throughput.t2_motion(),
        throughput.t3_motion(),
    ):
        assert motion.shape == (throughput.PERIOD, 8)
        assert (motion[:, :7] > low).all() and (motion[:, :7] < high).all()
    # T2 keeps the TCP 8 cm above the cube; T3 presses on the stack.
    for row in throughput.t2_motion():
        position, rotation = throughput.panda_tcp(row)
        z = position[2] + throughput.ROBOT_POSITION[2]
        assert abs(z - (2 * throughput.CUBE_HALF + 0.08)) < 1e-6
        assert abs(rotation[2, 2] + 1) < 1e-6
