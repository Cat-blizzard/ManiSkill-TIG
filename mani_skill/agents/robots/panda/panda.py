# Defines the Franka Panda arm with its parallel gripper, configured as in ManiSkill 3.

from __future__ import annotations

from dataclasses import replace

import numpy as np
from numpy.typing import NDArray

from mani_skill import PACKAGE_ASSET_DIR
from mani_skill.agents.base_agent import BaseAgent, ControllerConfigs, Keyframe
from mani_skill.agents.controllers.pd_joint_pos import (
    PDJointPosControllerConfig,
    PDJointPosMimicControllerConfig,
)
from mani_skill.agents.registration import register_agent
from mani_skill.sim.core.builders.records import PoseRecord
from mani_skill.sim.core.entities.actor import Actor
from mani_skill.sim.core.entities.link import Link
from mani_skill.sim.core.pose import Pose


@register_agent()
class Panda(BaseAgent):
    """Franka Emika Panda. Assets, gains and keyframes are ManiSkill 3's.

    The arm supports ``pd_joint_pos`` and the normalized, relative
    ``pd_joint_delta_pos``.
    """

    uid = "panda"
    urdf_path = str(PACKAGE_ASSET_DIR / "robots" / "panda" / "panda_v2.urdf")
    urdf_config = dict(
        _materials=dict(
            gripper=dict(static_friction=2.0, dynamic_friction=2.0, restitution=0.0)
        ),
        link=dict(
            panda_leftfinger=dict(
                material="gripper", patch_radius=0.1, min_patch_radius=0.1
            ),
            panda_rightfinger=dict(
                material="gripper", patch_radius=0.1, min_patch_radius=0.1
            ),
        ),
    )

    keyframes = dict(
        rest=Keyframe(
            qpos=np.array(
                [
                    0.0,
                    np.pi / 8,
                    0,
                    -np.pi * 5 / 8,
                    0,
                    np.pi * 3 / 4,
                    np.pi / 4,
                    0.04,
                    0.04,
                ]
            ),
            pose=PoseRecord(),
        )
    )

    arm_joint_names = [
        "panda_joint1",
        "panda_joint2",
        "panda_joint3",
        "panda_joint4",
        "panda_joint5",
        "panda_joint6",
        "panda_joint7",
    ]
    gripper_joint_names = [
        "panda_finger_joint1",
        "panda_finger_joint2",
    ]
    ee_link_name = "panda_hand_tcp"

    arm_stiffness = 1e3
    arm_damping = 1e2
    arm_force_limit = 100

    gripper_stiffness = 1e3
    gripper_damping = 1e2
    gripper_force_limit = 100

    tcp: Link
    """The tool center point link."""

    @property
    def _controller_configs(self) -> dict[str, ControllerConfigs]:
        arm_pd_joint_pos = PDJointPosControllerConfig(
            self.arm_joint_names,
            lower=None,
            upper=None,
            stiffness=self.arm_stiffness,
            damping=self.arm_damping,
            force_limit=self.arm_force_limit,
            normalize_action=False,
        )
        arm_pd_joint_delta_pos = replace(
            arm_pd_joint_pos,
            lower=-0.1,
            upper=0.1,
            use_delta=True,
            normalize_action=True,
        )
        gripper_pd_joint_pos = PDJointPosMimicControllerConfig(
            self.gripper_joint_names,
            lower=-0.01,  # a trick to have force when the object is thin
            upper=0.04,
            stiffness=self.gripper_stiffness,
            damping=self.gripper_damping,
            force_limit=self.gripper_force_limit,
            mimic={"panda_finger_joint2": {"joint": "panda_finger_joint1"}},
        )
        return dict(
            pd_joint_pos=dict(arm=arm_pd_joint_pos, gripper=gripper_pd_joint_pos),
            pd_joint_delta_pos=dict(
                arm=arm_pd_joint_delta_pos, gripper=gripper_pd_joint_pos
            ),
        )

    def _after_init(self) -> None:
        self.tcp = self.robot.find_link_by_name(self.ee_link_name)
        self._fingers = (
            self.robot.find_link_by_name("panda_leftfinger"),
            self.robot.find_link_by_name("panda_rightfinger"),
        )

    def is_grasping(
        self, actor: Actor, min_force: float = 0.5, max_angle: float = 85.0
    ) -> NDArray[np.bool_]:
        """Check each finger's force from the actor against its opening direction."""
        pushing: list[NDArray[np.bool_]] = []
        for finger, sign in zip(self._fingers, (1, -1), strict=True):
            force = self.scene.get_pairwise_contact_forces(finger, actor)
            magnitude = np.linalg.norm(force, axis=-1)
            x, y, z, w = finger.pose.numpy()[:, 3:].T
            # The rotated local +Y axis points outwards on the left finger.
            direction = sign * np.stack(
                (2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w)),
                axis=-1,
            )
            projected = (force * direction).sum(axis=-1)
            direction_length = np.linalg.norm(direction, axis=-1)
            denominator = np.maximum(magnitude * direction_length, 1e-12)
            cosine = np.clip(projected / denominator, -1.0, 1.0)
            angle = np.rad2deg(np.arccos(cosine))
            pushing.append((magnitude >= min_force) & (angle <= max_angle))
        return pushing[0] & pushing[1]

    @property
    def tcp_pose(self) -> Pose:
        """Pose of the tool center point in every environment."""
        return self.tcp.pose
