"""Build and settle the shared grasp scene with ManiSkill 4 and Newton MJWarp."""

import argparse
import json
from contextlib import contextmanager
from copy import deepcopy
from importlib.metadata import version
from pathlib import Path

import newton
import numpy as np

from mani_skill.agents.robots import Panda
from mani_skill.envs.scene import ManiSkillScene
from mani_skill.sim.core.builders.records import PhysicalMaterialRecord
from mani_skill.sim.core.pose import Pose
from mani_skill.sim.newton.sim import NewtonSim, NewtonSimConfig


class ScenePanda(Panda):
    """Use the experiment's finger material for this instance only."""

    def __init__(self, scene, spec):
        self.urdf_config = deepcopy(Panda.urdf_config)
        self.urdf_config["_materials"]["gripper"].update(
            static_friction=spec["finger_friction"],
            dynamic_friction=spec["finger_friction"],
            restitution=spec["restitution"],
        )
        super().__init__(
            scene, spec["control_hz"], initial_pose=Pose(spec["robot_base_xyz_m"])
        )


def add_box(scene, name, pose, half_size, material, density, static=False):
    builder = scene.create_actor_builder()
    builder.set_initial_pose(pose)
    builder.add_box_collision(half_size=half_size, material=material, density=density)
    return builder.build_static(name) if static else builder.build(name)


def snapshot(robot, cube):
    return {
        "cube_pose": cube.pose.numpy()[0].tolist(),
        "tcp_pose": robot.tcp_pose.numpy()[0].tolist(),
        "qpos": robot.robot.get_qpos().numpy()[0].tolist(),
    }


@contextmanager
def settled_scene(spec, finger_armature, device="cpu"):
    """Build and verify the shared fixture, then keep its settled state live."""
    cfg = NewtonSimConfig(
        spacing=0.0, sim_freq=spec["physics_hz"], control_freq=spec["control_hz"]
    )
    sim = NewtonSim(num_envs=1, cfg=cfg, physics_device=device)
    scene = ManiSkillScene(physics_sim=sim, render_sim=sim)
    robot = ScenePanda(scene, spec)
    surface = PhysicalMaterialRecord(
        static_friction=spec["surface_friction"],
        dynamic_friction=spec["surface_friction"],
        restitution=spec["restitution"],
    )
    table = add_box(
        scene,
        "table",
        Pose(spec["table_center_xyz_m"]),
        spec["table_half_size_m"],
        surface,
        density=0.0,
        static=True,
    )
    half_yaw = 0.5 * np.deg2rad(spec.get("cube_yaw_deg", 0.0))
    cube_quaternion = [0.0, 0.0, float(np.sin(half_yaw)), float(np.cos(half_yaw))]
    cube = add_box(
        scene,
        "cube",
        Pose(spec["cube_spawn_xyz_m"], cube_quaternion),
        [spec["cube_half_size_m"]] * 3,
        surface,
        spec["cube_density_kg_m3"],
    )
    sim.compile_physical_scene()
    try:
        robot.initialize()
        finger_joints = [
            robot.robot.find_joint_by_name(n) for n in robot.gripper_joint_names
        ]
        if finger_armature is not None:
            for joint in finger_joints:
                joint.set_armature(finger_armature)
        # MJWarp owns the live inertia used in stepping; map Newton joint DOFs
        # through the solver rather than assuming identical joint ordering.
        solver = sim._solver
        solver_dof_map = solver.mjc_dof_to_newton_dof.numpy()[0]
        solver_armature = solver.mjw_model.dof_armature.numpy()[0]
        armatures = [float(j.get_armature().numpy()[0]) for j in finger_joints]
        solver_armatures = []
        for joint in finger_joints:
            newton_dof = joint.articulation._dofs.numpy()[0, joint.active_index]
            (solver_dof,) = np.flatnonzero(solver_dof_map == newton_dof)
            solver_armatures.append(float(solver_armature[solver_dof]))
        np.testing.assert_allclose(solver_armatures, armatures)
        if finger_armature is not None:
            np.testing.assert_allclose(solver_armatures, finger_armature)
        robot.reset(np.array(spec["initial_qpos"], dtype=np.float32))
        spawn = cube.pose.numpy()[0]
        np.testing.assert_allclose(
            spawn[:3], spec["cube_spawn_xyz_m"], rtol=0, atol=1e-6
        )
        # A quaternion and its negation encode the same orientation.
        sign = -1 if np.dot(spawn[3:], cube_quaternion) < 0 else 1
        np.testing.assert_allclose(sign * spawn[3:], cube_quaternion, rtol=0, atol=1e-6)

        model = sim.model
        shape_body = model.shape_body.numpy()
        collision = (
            model.shape_flags.numpy() & int(newton.ShapeFlags.COLLIDE_SHAPES)
        ) != 0
        scale = model.shape_scale.numpy()
        transform = model.shape_transform.numpy()
        mu = model.shape_material_mu.numpy()
        restitution = model.shape_material_restitution.numpy()
        shape_type = model.shape_type.numpy()
        cube_body = int(cube.physics_actor._body_indices.numpy()[0])
        (cube_shape,) = np.flatnonzero(collision & (shape_body == cube_body))
        (table_shape,) = table.physics_actor._shape_indices.numpy()[0]
        finger_shapes = {}
        for side in ("left", "right"):
            link = robot.robot.find_link_by_name(f"panda_{side}finger")
            body = int(link.body_indices.numpy()[0])
            shapes = []
            for i in np.flatnonzero(collision & (shape_body == body)):
                if shape_type[i] != int(newton.GeoType.BOX):
                    raise ValueError(
                        f"Unexpected {side} finger collision geometry: {shape_type[i]}"
                    )
                shapes.append(
                    {
                        "half_size_m": scale[i].tolist(),
                        "pose": transform[i].tolist(),
                        "friction": float(mu[i]),
                        "restitution": float(restitution[i]),
                    }
                )
            if len(shapes) != 4:
                raise ValueError(
                    f"Expected four collision boxes on {side} finger, found {len(shapes)}"
                )
            np.testing.assert_allclose(
                [s["friction"] for s in shapes], spec["finger_friction"]
            )
            finger_shapes[side] = shapes

        table_pose = transform[table_shape].tolist()
        base_pose = robot.robot.root_pose.numpy()[0].tolist()
        gravity = model.gravity.numpy()[0].tolist()
        np.testing.assert_allclose(gravity, spec["gravity_m_s2"], atol=1e-5)
        data = {
            "backend": f"MS4 Newton MJWarp {'GPU' if model.device.is_cuda else 'CPU'}",
            "physics_device": str(model.device),
            "cuda_graph": sim._control_step_graph is not None,
            "newton_version": version("newton"),
            "mujoco_warp_version": version("mujoco-warp"),
            "settle_steps": spec["settle_steps"],
            "physics_hz": cfg.sim_freq,
            "control_hz": cfg.control_freq,
            "gravity_m_s2": gravity,
            "cube_half_size_m": scale[cube_shape].tolist(),
            "cube_mass_kg": float(model.body_mass.numpy()[cube_body]),
            "table_half_size_m": scale[table_shape].tolist(),
            "table_center_xyz_m": table_pose[:3],
            "table_pose": table_pose,
            "robot_base_xyz_m": base_pose[:3],
            "robot_base_pose": base_pose,
            "cube_friction": float(mu[cube_shape]),
            "table_friction": float(mu[table_shape]),
            "cube_restitution": float(restitution[cube_shape]),
            "table_restitution": float(restitution[table_shape]),
            "finger_shapes": finger_shapes,
            "finger_frictions": [
                shapes[0]["friction"] for shapes in finger_shapes.values()
            ],
            "finger_armatures": armatures,
            "solver_finger_armatures": solver_armatures,
            "initial": snapshot(robot, cube),
        }
        for _ in range(spec["settle_steps"]):
            sim.control_step()
        data["settled"] = {
            **snapshot(robot, cube),
            "cube_linear_velocity_m_s": cube.linear_velocity.numpy()[0].tolist(),
            "cube_angular_velocity_rad_s": cube.angular_velocity.numpy()[0].tolist(),
        }
        yield sim, robot, cube, data
    finally:
        sim.close()


def measure(spec, finger_armature):
    with settled_scene(spec, finger_armature) as (_, _, _, data):
        return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--finger-armature",
        type=float,
        default=0.0,
        help="Experiment value (0.0 reproduces the original M1 baseline)",
    )
    args = parser.parse_args()
    spec = json.loads(
        Path(__file__).with_name("scene.json").read_text(encoding="utf-8")
    )
    result = measure(spec, args.finger_armature)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
