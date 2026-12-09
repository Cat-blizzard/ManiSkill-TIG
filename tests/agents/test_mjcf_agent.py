# Checks an agent made from an MJCF file: the file's articulation is loaded with its
# joints in MuJoCo's order, its floor is left out with a warning, urdf_config materials
# apply, and the joint position controller drives the axes of a two-axis body.

import logging
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from mani_skill.agents import BaseAgent
from mani_skill.agents.base_agent import ControllerConfigs
from mani_skill.agents.controllers import PDJointPosControllerConfig
from mani_skill.envs.scene import ManiSkillScene
from mani_skill.sim.core.builders.records import (
    MultiAxisJointRecord,
    PhysicalMaterialRecord,
)
from mani_skill.sim.newton.sim import NewtonSim, NewtonSimConfig

Array = np.ndarray[Any, Any]

TOY_MJCF = """
<mujoco>
  <compiler angle="radian"/>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 0.1"/>
    <body name="base" pos="0 0 0.1">
      <geom type="box" size="0.05 0.05 0.05" mass="2"/>
      <body name="upper" pos="0 0 0.1">
        <joint name="yaw" axis="0 0 1" range="-2 2"/>
        <joint name="pitch" axis="0 1 0" range="-1.5 1.5"/>
        <geom type="capsule" fromto="0 0 0 0 0 0.2" size="0.03" mass="1"/>
        <body name="tip" pos="0 0 0.2">
          <joint name="slide" type="slide" axis="0 0 1" range="0 0.1"/>
          <geom type="sphere" size="0.03" mass="0.2"/>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""
JOINTS = ["yaw", "pitch", "slide"]


class MjcfToyAgent(BaseAgent):
    """A fixed base, a two-axis shoulder and a slider, read from MJCF."""

    uid = "mjcf_toy"
    urdf_config = dict(
        _materials=dict(grip=dict(static_friction=2.0, dynamic_friction=1.5)),
        link=dict(tip=dict(material="grip")),
    )

    @property
    def _controller_configs(self) -> dict[str, ControllerConfigs]:
        arm = PDJointPosControllerConfig(
            JOINTS,
            lower=None,
            upper=None,
            stiffness=1e4,
            damping=1e3,
            force_limit=1e3,
            normalize_action=False,
        )
        return dict(pd_joint_pos=dict(arm=arm))


def _numpy(value: Any) -> Array:
    return cast(Array, value.numpy())


def test_agent_from_mjcf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "toy.xml"
    path.write_text(TOY_MJCF)
    monkeypatch.setattr(MjcfToyAgent, "mjcf_path", str(path))
    sim = NewtonSim(num_envs=2, cfg=NewtonSimConfig(spacing=1.0))
    scene = ManiSkillScene(physics_sim=sim, render_sim=sim)
    with caplog.at_level(logging.WARNING):
        agent = MjcfToyAgent(scene, control_freq=sim.cfg.control_freq)
    assert caplog.text.count("only the articulation is loaded") == 1
    assert "the actors 'world' are not" in caplog.text

    assert agent.movable_joint_names == JOINTS
    links = {link.link_name: link for link in agent._builder.link_builders}
    upper = links["upper"].joint_record
    assert isinstance(upper, MultiAxisJointRecord)
    assert [axis.name for axis in upper.axes] == ["yaw", "pitch"]
    assert all(axis.drive is not None for axis in upper.axes)
    assert [axis.limits for axis in upper.axes] == [(-2.0, 2.0), (-1.5, 1.5)]
    assert links["tip"].collision_records[0].material == PhysicalMaterialRecord(
        static_friction=2.0, dynamic_friction=1.5, restitution=0.0
    )

    sim.compile_physical_scene()
    agent.initialize()
    robot = agent.robot
    assert [joint.name for joint in robot.active_joints] == JOINTS
    target = np.array([[0.3, -0.2, 0.05], [-0.4, 0.5, 0.02]], dtype=np.float32)
    agent.set_action(target)
    # Two seconds; the slowest pole of the overdamped drives is stiffness / damping =
    # 10 per second, and the links do not feel gravity.
    for _ in range(2 * sim.cfg.control_freq):
        sim.control_step()
    np.testing.assert_allclose(_numpy(robot.get_qpos()), target, atol=1e-4)
    sim.close()
