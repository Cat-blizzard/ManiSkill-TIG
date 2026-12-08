# Defines the Franka Panda arm with its parallel gripper, configured as in ManiSkill 3.

from __future__ import annotations

from dataclasses import replace

import numpy as np

from mani_skill import PACKAGE_ASSET_DIR
from mani_skill.agents.base_agent import BaseAgent, ControllerConfigs, Keyframe
from mani_skill.agents.controllers.pd_joint_pos import (
    PDJointPosControllerConfig,
    PDJointPosMimicControllerConfig,
)
from mani_skill.agents.registration import register_agent
from mani_skill.sim.core.builders.articulation import ArticulationBuilder
from mani_skill.sim.core.builders.records import PoseRecord
from mani_skill.sim.core.entities.link import Link
from mani_skill.sim.core.pose import Pose


@register_agent()
class Panda(BaseAgent):
    """Franka Emika Panda. Assets, gains and keyframes are ManiSkill 3's.

    Only the ``pd_joint_pos`` control mode is available; the others come with milestone
    M3.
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

    def _load_articulation_builder(
        self, initial_pose: Pose | None
    ) -> ArticulationBuilder:
        """Apply the finger inertia used for Panda contact in the Newton backend."""
        builder = super()._load_articulation_builder(initial_pose)
        if self.scene.physics_sim.id == "newton":
            for link in builder.link_builders:
                joint = link.joint_record
                if joint.name in self.gripper_joint_names:
                    # Reflected inertia in kg for these two prismatic joints.
                    # It reduces pad penetration during grasp closure at 240 Hz.
                    link.set_joint_properties(replace(joint, armature=0.1))
        return builder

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
            pd_joint_pos=dict(arm=arm_pd_joint_pos, gripper=gripper_pd_joint_pos)
        )

    def _after_init(self) -> None:
        self.tcp = self.robot.find_link_by_name(self.ee_link_name)

    @property
    def tcp_pose(self) -> Pose:
        """Pose of the tool center point in every environment."""
        return self.tcp.pose
