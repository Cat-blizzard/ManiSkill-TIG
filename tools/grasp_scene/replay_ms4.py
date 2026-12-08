"""Replay absolute Panda joint commands on the settled Newton grasp fixture."""

import argparse
import json
from pathlib import Path

from ms4 import settled_scene, snapshot
from replay import panda_action, run_replay


def replay(spec, plan_path, output_path, finger_armature):
    with settled_scene(spec, finger_armature) as (sim, robot, cube, fixture):
        left = robot.robot.find_link_by_name("panda_leftfinger")
        right = robot.robot.find_link_by_name("panda_rightfinger")
        primary_joints = [*robot.arm_joint_names, robot.gripper_joint_names[0]]
        gripper = robot.controller.controllers["gripper"].joint_target_table()

        def read_state():
            return {
                **snapshot(robot, cube),
                "left_pose": left.pose.numpy()[0].tolist(),
                "right_pose": right.pose.numpy()[0].tolist(),
                "drive_target": robot.robot.get_drive_targets(primary_joints).numpy()[
                    0
                ],
            }

        def step(qtarget):
            robot.set_action(panda_action(qtarget, gripper.low[0], gripper.high[0]))
            sim.control_step()

        run_replay(
            plan_path,
            output_path,
            "ms4" if finger_armature is None else "ms4a",
            read_state,
            step,
            finger_armatures=fixture["solver_finger_armatures"],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--finger-armature", type=float)
    args = parser.parse_args()
    spec = json.loads(
        Path(__file__).with_name("scene.json").read_text(encoding="utf-8")
    )
    replay(spec, args.plan, args.output, args.finger_armature)
