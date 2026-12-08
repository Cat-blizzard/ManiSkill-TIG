"""Replay frozen Panda position targets in the MS3 / PhysX CPU reference scene."""

import argparse
from pathlib import Path

import numpy as np
from grasp_cases import case_spec
from ms3 import GraspScene, pose_xyzw
from replay import panda_action, run_replay


def replay_ms3(plan_path, output_path, case=None):
    spec = case_spec(case)
    env = GraspScene(spec)
    try:
        env.reset(seed=0)
        spawn, mass = env.check_spawn()
        env.settle()
        agent = env.agent
        gripper = agent.controller.controllers["gripper"].config
        joints = {joint.name: joint._objs[0] for joint in agent.robot.active_joints}
        arm = [joints[name] for name in agent.arm_joint_names]
        fingers = [joints[name] for name in agent.gripper_joint_names]
        drive_joints = [*arm, fingers[0]]

        def read_state():
            return {
                **env.state(),
                "left_pose": pose_xyzw(agent.finger1_link.pose),
                "right_pose": pose_xyzw(agent.finger2_link.pose),
                # Net world-frame force on each finger from the cube, last physics substep.
                "left_contact_force_n": env.scene.get_pairwise_contact_forces(
                    agent.finger1_link, env.cube
                )[0].numpy(),
                "right_contact_force_n": env.scene.get_pairwise_contact_forces(
                    agent.finger2_link, env.cube
                )[0].numpy(),
                "drive_target": [
                    float(joint.get_drive_target().item()) for joint in drive_joints
                ],
            }

        def step(qtarget):
            action = panda_action(qtarget, gripper.lower, gripper.upper)
            env.step(np.asarray(action, dtype=np.float32))

        run_replay(
            plan_path,
            output_path,
            "ms3",
            read_state,
            step,
            finger_armatures=[float(joint.armature.item()) for joint in fingers],
            case=case,
            cube_mass_kg=mass,
            initial_cube_pose=spawn,
        )
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case")
    args = parser.parse_args()
    replay_ms3(args.plan, args.output, args.case)
