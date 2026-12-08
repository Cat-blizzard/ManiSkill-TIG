"""Measure the shared Panda scene in ManiSkill 3 / SAPIEN PhysX on CPU."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import sapien
import torch
from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.envs.tasks.empty_env import EmptyEnv


def vector(value):
    return np.asarray(value).ravel().tolist()


def pose_xyzw(pose):
    """Convert SAPIEN's wxyz quaternion to the shared result convention."""
    w, x, y, z = vector(pose.q)
    return [*vector(pose.p), x, y, z, w]


class GraspScene(EmptyEnv):
    def __init__(self, spec):
        self.settings = spec
        super().__init__(
            robot_uids="panda",
            num_envs=1,
            obs_mode="none",
            reward_mode="none",
            control_mode="pd_joint_pos",
            sim_backend="physx_cpu",
            render_backend="none",
            sim_config=dict(
                sim_freq=spec["physics_hz"],
                control_freq=spec["control_hz"],
                scene_config=dict(gravity=spec["gravity_m_s2"]),
            ),
        )

    def _load_agent(self, options):
        pose = sapien.Pose(self.settings["robot_base_xyz_m"])
        BaseEnv._load_agent(self, options, pose)

    def cube_spawn_pose(self):
        half_yaw = np.deg2rad(self.settings.get("cube_yaw_deg", 0)) / 2
        return sapien.Pose(
            self.settings["cube_spawn_xyz_m"],
            [np.cos(half_yaw), 0, 0, np.sin(half_yaw)],
        )

    def _load_scene(self, options):
        spec = self.settings
        friction = spec["surface_friction"]
        material = sapien.physx.PhysxMaterial(friction, friction, spec["restitution"])
        table = self.scene.create_actor_builder()
        table.add_box_collision(half_size=spec["table_half_size_m"], material=material)
        table.initial_pose = sapien.Pose(spec["table_center_xyz_m"])
        self.table = table.build_static(name="table")

        cube = self.scene.create_actor_builder()
        cube.add_box_collision(
            half_size=[spec["cube_half_size_m"]] * 3,
            density=spec["cube_density_kg_m3"],
            material=material,
        )
        cube.initial_pose = self.cube_spawn_pose()
        self.cube = cube.build(name="cube")

        friction = spec["finger_friction"]
        pad = sapien.physx.PhysxMaterial(friction, friction, spec["restitution"])
        for finger in (self.agent.finger1_link, self.agent.finger2_link):
            for shape in finger._objs[0].collision_shapes:
                shape.physical_material = pad

    def _initialize_episode(self, env_idx, options):
        qpos = torch.tensor(self.settings["initial_qpos"], dtype=torch.float32)
        self.agent.reset(qpos[None, :])
        self.cube.set_pose(self.cube_spawn_pose())
        self.cube.set_linear_velocity([0, 0, 0])
        self.cube.set_angular_velocity([0, 0, 0])

    def state(self):
        return {
            "cube_pose": pose_xyzw(self.cube.pose),
            "tcp_pose": pose_xyzw(self.agent.tcp.pose),
            "qpos": vector(self.agent.robot.get_qpos()),
        }

    def check_spawn(self):
        """Read the pre-contact PhysX pose and mass back before any settling step."""
        pose = np.asarray(pose_xyzw(self.cube.pose))
        np.testing.assert_allclose(
            pose[:3], self.settings["cube_spawn_xyz_m"], rtol=0, atol=1e-7
        )
        half_yaw = np.deg2rad(self.settings.get("cube_yaw_deg", 0)) / 2
        expected_q = np.array([0, 0, np.sin(half_yaw), np.cos(half_yaw)])
        # Antipodal quaternions represent the same orientation.
        q = pose[3:] if pose[3:] @ expected_q >= 0 else -pose[3:]
        np.testing.assert_allclose(q, expected_q, rtol=0, atol=1e-6)
        mass = float(self.cube._bodies[0].mass)
        expected_mass = (2 * self.settings["cube_half_size_m"]) ** 3 * self.settings[
            "cube_density_kg_m3"
        ]
        np.testing.assert_allclose(mass, expected_mass, rtol=2e-6, atol=1e-9)
        return pose, mass

    def settle(self):
        """Hold the reference configuration while the cube settles on the table."""
        gripper = self.agent.controller.controllers["gripper"].config
        qpos = self.settings["initial_qpos"]
        if qpos[7] != qpos[8]:
            raise ValueError("Panda's mimic controller requires equal finger targets")
        finger_action = (
            2 * (qpos[7] - gripper.lower) / (gripper.upper - gripper.lower) - 1
        )
        hold = np.array([*qpos[:7], finger_action], dtype=np.float32)
        for _ in range(self.settings["settle_steps"]):
            self.step(hold)


def box_info(shape):
    material = shape.physical_material
    return dict(
        half_size_m=vector(shape.half_size),
        pose=pose_xyzw(shape.local_pose),
        static_friction=material.static_friction,
        dynamic_friction=material.dynamic_friction,
        restitution=material.restitution,
        patch_radius_m=shape.patch_radius,
        min_patch_radius_m=shape.min_patch_radius,
        contact_offset_m=shape.contact_offset,
        rest_offset_m=shape.rest_offset,
    )


def measure(env):
    spec = env.settings
    env.reset(seed=0)
    env.check_spawn()
    agent = env.agent
    robot = agent.robot
    cube_body = env.cube._bodies[0]
    cube = box_info(cube_body.collision_shapes[0])
    table = box_info(env.table._bodies[0].collision_shapes[0])
    finger_shapes = {}
    for side, finger in (("left", agent.finger1_link), ("right", agent.finger2_link)):
        finger_shapes[side] = [
            box_info(shape) for shape in finger._objs[0].collision_shapes
        ]
    joints = {joint.name: joint._objs[0] for joint in robot.active_joints}
    table_pose = pose_xyzw(env.table.pose)
    base_pose = pose_xyzw(robot.pose)
    result = dict(
        backend="ms3_physx_cpu",
        versions={"mani_skill": version("mani_skill"), "sapien": version("sapien")},
        cube_half_size_m=cube["half_size_m"],
        cube_mass_kg=cube_body.mass,
        table_half_size_m=table["half_size_m"],
        table_center_xyz_m=table_pose[:3],
        table_pose=table_pose,
        robot_base_xyz_m=base_pose[:3],
        robot_base_pose=base_pose,
        cube_friction=cube["static_friction"],
        table_friction=table["static_friction"],
        cube_shape=cube,
        table_shape=table,
        cube_restitution=cube["restitution"],
        table_restitution=table["restitution"],
        finger_frictions=[
            shapes[0]["static_friction"] for shapes in finger_shapes.values()
        ],
        finger_armatures=[
            vector(joints[name].armature)[0] for name in agent.gripper_joint_names
        ],
        finger_shapes=finger_shapes,
        physics_hz=round(1.0 / env.scene.px.timestep),
        control_hz=env.control_freq,
        settle_steps=spec["settle_steps"],
        gravity_m_s2=vector(env.scene.px.get_config().gravity),
        initial=env.state(),
    )

    env.settle()
    result["settled"] = {
        **env.state(),
        "cube_linear_velocity_m_s": vector(env.cube.linear_velocity),
        "cube_angular_velocity_rad_s": vector(env.cube.angular_velocity),
    }
    return result


def main():
    from grasp_cases import case_spec

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case")
    args = parser.parse_args()
    spec = case_spec(args.case)
    env = GraspScene(spec)
    try:
        result = measure(env)
    finally:
        env.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
