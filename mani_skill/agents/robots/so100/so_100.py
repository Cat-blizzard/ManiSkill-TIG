# Defines the SO100 arm (SO-ARM100) with its one-joint gripper, configured as in
# ManiSkill 3.
# pyright: basic, reportIndexIssue=false, reportArgumentType=false
# pyright: reportReturnType=false, reportAttributeAccessIssue=false
# pyright: reportOperatorIssue=false

from __future__ import annotations

from typing import Any

import numpy as np
import warp as wp

from mani_skill import PACKAGE_ASSET_DIR
from mani_skill.agents.base_agent import BaseAgent, ControllerConfigs, Keyframe
from mani_skill.agents.controllers.pd_joint_pos import PDJointPosControllerConfig
from mani_skill.agents.registration import register_agent
from mani_skill.sim.core.builders.records import PoseRecord
from mani_skill.sim.core.entities.link import Link
from mani_skill.sim.core.pose import Pose

_BASE_YAW = PoseRecord(
    orientation=(0.0, 0.0, float(np.sin(np.pi / 4)), float(np.cos(np.pi / 4)))
)
"""The keyframes' root pose: a quarter turn about z."""


@wp.kernel
def _tcp_pose_kernel(
    tip1: wp.array[wp.transformf],
    tip2: wp.array[wp.transformf],
    finger: wp.array[wp.transformf],
    out: wp.array[wp.transformf],
):
    i = wp.tid()
    position = 0.5 * (
        wp.transform_get_translation(tip1[i]) + wp.transform_get_translation(tip2[i])
    )
    out[i] = wp.transform(position, wp.transform_get_rotation(finger[i]))


@register_agent()
class SO100(BaseAgent):
    """SO100 (SO-ARM100): five arm joints and a gripper joint. Assets, gains and
    keyframes are ManiSkill 3's; see ``assets/robots/so100/PROVENANCE.md``.

    Only the ``pd_joint_pos`` control mode is available; the others come with milestone
    M3.
    """

    uid = "so100"
    urdf_path = str(PACKAGE_ASSET_DIR / "robots" / "so100" / "so100.urdf")
    urdf_config = dict(
        _materials=dict(
            gripper=dict(static_friction=2.0, dynamic_friction=2.0, restitution=0.0)
        ),
        link=dict(
            Fixed_Jaw=dict(material="gripper", patch_radius=0.1, min_patch_radius=0.1),
            Moving_Jaw=dict(material="gripper", patch_radius=0.1, min_patch_radius=0.1),
        ),
    )

    keyframes = dict(
        rest=Keyframe(
            qpos=np.array([0, -1.5708, 1.5708, 0.66, 0, -1.1]),
            pose=_BASE_YAW,
        ),
        zero=Keyframe(qpos=np.zeros(6), pose=_BASE_YAW),
    )

    arm_joint_names = [
        "shoulder_pan",
        "shoulder_lift",
        "elbow_flex",
        "wrist_flex",
        "wrist_roll",
    ]
    gripper_joint_names = ["gripper"]

    finger1_link: Link
    finger2_link: Link
    finger1_tip: Link
    finger2_tip: Link

    @property
    def _controller_configs(self) -> dict[str, ControllerConfigs]:
        # ManiSkill 3 lists the robot's active joints, which are these six in this
        # order; the robot does not exist yet when the drives are set.
        pd_joint_pos = PDJointPosControllerConfig(
            self.arm_joint_names + self.gripper_joint_names,
            lower=None,
            upper=None,
            stiffness=[1e3] * 6,
            damping=[1e2] * 6,
            force_limit=100,
            normalize_action=False,
        )
        return dict(pd_joint_pos=pd_joint_pos)

    def _after_init(self) -> None:
        self.finger1_link = self.robot.find_link_by_name("Fixed_Jaw")
        self.finger2_link = self.robot.find_link_by_name("Moving_Jaw")
        self.finger1_tip = self.robot.find_link_by_name("Fixed_Jaw_tip")
        self.finger2_tip = self.robot.find_link_by_name("Moving_Jaw_tip")

    @property
    def tcp_pose(self) -> Pose:
        """The midpoint of the two jaw tips, oriented like the fixed jaw."""
        tip1 = self.finger1_tip.pose.raw_pose
        tip2 = self.finger2_tip.pose.raw_pose
        finger = self.finger1_link.pose.raw_pose
        out: Any = wp.empty_like(tip1)
        wp.launch(
            _tcp_pose_kernel,
            dim=tip1.shape[0],
            inputs=[tip1, tip2, finger],
            outputs=[out],
            device=tip1.device,
        )
        return Pose.create(out, device=out.device, copy=False)
