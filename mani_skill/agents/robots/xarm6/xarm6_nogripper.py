# Defines the UFactory xArm6 arm without gripper, configured as in ManiSkill 3.

from __future__ import annotations

import numpy as np

from mani_skill import PACKAGE_ASSET_DIR
from mani_skill.agents.base_agent import BaseAgent, ControllerConfigs, Keyframe
from mani_skill.agents.controllers.pd_joint_pos import PDJointPosControllerConfig
from mani_skill.agents.registration import register_agent
from mani_skill.sim.core.builders.records import PoseRecord
from mani_skill.sim.core.entities.link import Link


@register_agent()
class XArm6NoGripper(BaseAgent):
    """UFactory xArm6 with a flange and no gripper. Assets, gains and keyframes are
    ManiSkill 3's; see ``assets/robots/xarm6/PROVENANCE.md``.

    Only the ``pd_joint_pos`` control mode is available; the others come with milestone
    M3.
    """

    uid = "xarm6_nogripper"
    urdf_path = str(PACKAGE_ASSET_DIR / "robots" / "xarm6" / "xarm6_nogripper.urdf")

    keyframes = dict(
        rest=Keyframe(
            qpos=np.array(
                [
                    1.56280772e-03,
                    -1.10912404e00,
                    -9.71343926e-02,
                    1.52969832e-04,
                    1.20606723e00,
                    1.66234924e-03,
                ]
            ),
            pose=PoseRecord(),
        ),
        zeros=Keyframe(qpos=np.zeros(6), pose=PoseRecord()),
    )

    arm_joint_names = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]

    arm_stiffness = 1000
    arm_damping = [50, 50, 50, 50, 50, 50]
    arm_friction = [0.1, 0.1, 0.1, 0.1, 0.1, 0.1]
    arm_force_limit = 100

    ee_link_name = "link6"

    tcp: Link
    """The end-effector link."""

    @property
    def _controller_configs(self) -> dict[str, ControllerConfigs]:
        pd_joint_pos = PDJointPosControllerConfig(
            self.arm_joint_names,
            lower=None,
            upper=None,
            stiffness=self.arm_stiffness,
            damping=self.arm_damping,
            friction=self.arm_friction,
            force_limit=self.arm_force_limit,
            normalize_action=False,
        )
        return dict(pd_joint_pos=pd_joint_pos)

    def _after_init(self) -> None:
        self.tcp = self.robot.find_link_by_name(self.ee_link_name)
