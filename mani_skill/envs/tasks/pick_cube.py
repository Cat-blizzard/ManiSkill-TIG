# Defines the PickCube task and its tabletop workspace.

import math
from collections.abc import Sequence
from typing import Any, cast

import numpy as np
import warp as wp
from numpy.typing import NDArray

from mani_skill import PACKAGE_ASSET_DIR
from mani_skill.agents.robots.panda.panda import Panda
from mani_skill.envs.base_env import BaseEnv, EpisodeInfo, StateDict, no_reset_options
from mani_skill.envs.registry import register_env
from mani_skill.sim.core import Pose
from mani_skill.sim.core.base_sim import BaseSimConfig

_TABLE_MODEL_FILE = str(PACKAGE_ASSET_DIR / "table.glb")
_TABLE_HEIGHT = 0.9196429
_TABLE_ORIENTATION = (0.0, 0.0, 0.70710678, 0.70710678)


@register_env("PickCube-v1")
class PickCube(BaseEnv):
    """Move a small cube to a sampled 3D goal with the Panda gripper."""

    _episode_arrays = ("goal_pos",)
    default_robot_uids = "panda"
    max_episode_steps = 50
    cube_half_size = 0.02
    cube_spawn_half_size = 0.1
    max_goal_height = 0.3
    goal_thresh = 0.025
    static_thresh = 0.2
    grasp_min_force = 0.5
    grasp_max_angle = 85.0
    robot_init_qpos_noise = 0.02

    @property
    def _default_sim_config(self) -> BaseSimConfig:
        # Preserve the existing MuJoCo Warp viewer preference. Other backends
        # choose their own defaults when binding the shared task configuration.
        if self.backend.physics_backend == "newton.mj_warp":
            from mani_skill.sim.newton.sim import NewtonSimConfig

            return NewtonSimConfig(viewer_backend="viser")
        return super()._default_sim_config

    def _load_agent(self, initial_agent_poses: Any = None) -> None:
        self._robot_start = (
            Pose((-0.615, 0.0, 0.0))
            if initial_agent_poses is None
            else Pose.create(initial_agent_poses)
        )
        super()._load_agent(self._robot_start)
        if not isinstance(self.agent, Panda):
            raise ValueError("PickCube-v1 currently supports the Panda robot")

    def _load_scene(self) -> None:
        super()._load_scene()

        table_builder = self.scene.create_actor_builder()
        table_builder.add_box_collision(
            pose=Pose((0.0, 0.0, _TABLE_HEIGHT / 2)),
            half_size=(2.418 / 2, 1.209 / 2, _TABLE_HEIGHT / 2),
        )
        table_builder.add_visual_from_file(
            filename=_TABLE_MODEL_FILE,
            scale=(1.75, 1.75, 1.75),
            pose=Pose(q=_TABLE_ORIENTATION),
        )
        table_pose = Pose((-0.12, 0.0, -_TABLE_HEIGHT), q=_TABLE_ORIENTATION)
        table_builder.set_initial_pose(table_pose)
        self.table = table_builder.build_kinematic(name="table-workspace")
        self._table_start = table_pose.to(self.scene.physics_sim.physics_device)

        builder = self.scene.create_actor_builder()
        builder.add_plane_collision(
            pose=Pose((0.0, 0.0, -_TABLE_HEIGHT)),
        )
        builder.add_plane_visual(
            pose=Pose((0.0, 0.0, -_TABLE_HEIGHT)),
            width=0.0,
            length=0.0,
        )
        builder.build_shared_static(name="plane")

        builder = self.scene.create_actor_builder()
        half_size = (self.cube_half_size,) * 3
        builder.add_box_collision(half_size=half_size)
        builder.add_box_visual(half_size=half_size)
        builder.set_initial_pose(Pose((0.0, 0.0, self.cube_half_size)))
        self.cube = builder.build(name="cube")
        self.goal_pos = np.zeros((self.num_envs, 3), dtype=np.float32)

    @no_reset_options
    def _initialize_episode(
        self,
        env_idx: Sequence[int] | None = None,
        options: dict[str, Any] | None = None,
    ) -> None:
        agent = cast(Panda, self.agent)
        worlds = list(range(self.num_envs)) if env_idx is None else list(env_idx)
        rest = agent.keyframes["rest"].qpos
        assert rest is not None
        qpos = np.broadcast_to(rest, (len(worlds), len(rest))).copy()
        arm_dof = len(agent.arm_joint_names)
        positions = np.zeros((len(worlds), 3), dtype=np.float32)
        orientations = np.zeros((len(worlds), 4), dtype=np.float32)
        for row, world in enumerate(worlds):
            rng = self._batched_episode_rng[world]
            qpos[row, :arm_dof] += rng.normal(0, self.robot_init_qpos_noise, arm_dof)
            positions[row, :2] = rng.uniform(
                -self.cube_spawn_half_size, self.cube_spawn_half_size, 2
            )
            yaw_half = rng.uniform(-math.pi / 2, math.pi / 2)
            orientations[row, 2] = math.sin(yaw_half)
            orientations[row, 3] = math.cos(yaw_half)
            self.goal_pos[world, :2] = rng.uniform(
                -self.cube_spawn_half_size, self.cube_spawn_half_size, 2
            )
            self.goal_pos[world, 2] = self.cube_half_size + rng.uniform(
                0, self.max_goal_height
            )
        positions[:, 2] = self.cube_half_size
        device = self.cube.physics_sim.physics_device
        self.cube.set_pose(Pose(positions, q=orientations, device=device), worlds)
        zero = cast(
            "wp.array[wp.vec3f]",
            wp.array(
                [(0.0, 0.0, 0.0)],
                dtype=wp.vec3f,
                device=device,
            ),
        )
        self.cube.set_linear_velocity(zero, worlds)
        self.cube.set_angular_velocity(zero, worlds)
        self.table.set_pose(self._table_start, worlds)
        self.table.set_linear_velocity(zero, worlds)
        self.table.set_angular_velocity(zero, worlds)
        # Moving the fixed base notifies the solver of a model change. Avoid that
        # cost on ordinary resets, where only the articulated joints moved.
        if np.any(agent.robot.pose.numpy()[worlds] != self._robot_start.numpy()):
            agent.robot.set_root_pose(self._robot_start, worlds)
        agent.reset(qpos, worlds)

    def get_task_config(self) -> dict[str, Any]:
        return {
            "success": {
                "goal_distance_le_m": self.goal_thresh,
                "max_abs_arm_velocity_le_rad_s": self.static_thresh,
                "requires_grasp": False,
            },
            "grasp": {
                "min_force_per_finger_n": self.grasp_min_force,
                "max_opening_angle_deg": self.grasp_max_angle,
            },
            "cube_half_size_m": self.cube_half_size,
            "cube_spawn_half_size_m": self.cube_spawn_half_size,
            "max_goal_height_above_cube_center_m": self.max_goal_height,
            "robot_init_qpos_noise_rad": self.robot_init_qpos_noise,
        }

    def evaluate(self) -> EpisodeInfo:
        agent = cast(Panda, self.agent)
        cube = self.cube.pose.numpy()[:, :3]
        is_obj_placed = np.linalg.norm(self.goal_pos - cube, axis=1) <= self.goal_thresh
        qvel = cast(NDArray[np.float32], agent.robot.get_qvel().numpy())[
            :, : len(agent.arm_joint_names)
        ]
        is_robot_static = np.max(np.abs(qvel), axis=1) <= self.static_thresh
        return {
            "success": is_obj_placed & is_robot_static,
            "is_obj_placed": is_obj_placed,
            "is_robot_static": is_robot_static,
            "is_grasped": agent.is_grasping(
                self.cube,
                min_force=self.grasp_min_force,
                max_angle=self.grasp_max_angle,
            ),
        }

    def _get_obs_extra(self, info: EpisodeInfo) -> dict[str, NDArray[Any]]:
        agent = cast(Panda, self.agent)
        tcp = agent.tcp_pose.numpy()
        cube = self.cube.pose.numpy()
        return {
            "is_grasped": info["is_grasped"].copy(),
            "tcp_pose": tcp,
            "goal_pos": self.goal_pos.copy(),
            "obj_pose": cube,
            "tcp_to_obj_pos": cube[:, :3] - tcp[:, :3],
            "obj_to_goal_pos": self.goal_pos - cube[:, :3],
        }

    def compute_dense_reward(
        self, state: StateDict, info: EpisodeInfo
    ) -> NDArray[np.float32]:
        extra = state["extra"]
        reach_dist = np.linalg.norm(extra["tcp_to_obj_pos"], axis=1)
        goal_dist = np.linalg.norm(extra["obj_to_goal_pos"], axis=1)
        agent = cast(Panda, self.agent)
        qvel = state["agent"]["qvel"][:, : len(agent.arm_joint_names)]
        arm_speed = np.linalg.norm(qvel, axis=1)
        reaching = 1 - np.tanh(5 * reach_dist)
        placing = (2 - np.tanh(5 * goal_dist)) * info["is_grasped"]
        static = (1 - np.tanh(5 * arm_speed)) * info["is_obj_placed"]
        return np.where(info["success"], 5, reaching + placing + static).astype(
            np.float32
        )

    def compute_normalized_dense_reward(
        self, state: StateDict, info: EpisodeInfo
    ) -> NDArray[np.float32]:
        return self.compute_dense_reward(state, info) / np.float32(5)
