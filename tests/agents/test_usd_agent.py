# Checks an agent made from a USD file: the file's articulation is loaded with its
# joints in file order, its floor is left out with a warning, urdf_config materials
# apply, and the joint position controller drives the axes of a two-axis body.

import logging
import math
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from mani_skill.agents import BaseAgent
from mani_skill.agents.base_agent import ControllerConfigs
from mani_skill.agents.controllers import PDJointPosControllerConfig
from mani_skill.envs.scene import ManiSkillScene
from mani_skill.sim.core.builders.records import (
    FixedJointRecord,
    MultiAxisJointRecord,
    PhysicalMaterialRecord,
)
from mani_skill.sim.newton.sim import NewtonSim, NewtonSimConfig

Array = np.ndarray[Any, Any]


def _body(name: str, z: float, mass: float, shape: str, root: bool = False) -> str:
    schemas = '"PhysicsRigidBodyAPI", "PhysicsMassAPI"'
    if root:
        schemas += ', "PhysicsArticulationRootAPI"'
    return f"""
    def Xform "{name}" (prepend apiSchemas = [{schemas}])
    {{
        double3 xformOp:translate = (0, 0, {z})
        uniform token[] xformOpOrder = ["xformOp:translate"]
        float physics:mass = {mass}
{shape}
    }}"""


def _joint(kind: str, name: str, body0: str, body1: str, z: float, extra: str) -> str:
    return f"""
    def Physics{kind}Joint "{name}"
    {{
        rel physics:body0 = </World/{body0}>
        rel physics:body1 = </World/{body1}>
        point3f physics:localPos0 = (0, 0, {z})
        point3f physics:localPos1 = (0, 0, 0)
{extra}
    }}"""


def _limits(axis: str, lower: float, upper: float) -> str:
    return f"""        uniform token physics:axis = "{axis}"
        float physics:lowerLimit = {lower!r}
        float physics:upperLimit = {upper!r}"""


TOY_USD = (
    """#usda 1.0
(
    defaultPrim = "World"
    metersPerUnit = 1
    kilogramsPerUnit = 1
    upAxis = "Z"
)

def Xform "World"
{
    def Plane "floor" (prepend apiSchemas = ["PhysicsCollisionAPI"])
    {
        double width = 4
        double length = 4
    }"""
    + _body(
        "base",
        0.1,
        2.0,
        '        def Cube "box" (prepend apiSchemas = ["PhysicsCollisionAPI"])\n'
        "        {\n            double size = 0.1\n        }",
        root=True,
    )
    + _body(
        "upper",
        0.2,
        1.0,
        '        def Capsule "rod" (prepend apiSchemas = ["PhysicsCollisionAPI"])\n'
        "        {\n            double radius = 0.03\n            double height = 0.2\n"
        "            double3 xformOp:translate = (0, 0, 0.1)\n"
        '            uniform token[] xformOpOrder = ["xformOp:translate"]\n        }',
    )
    + _body(
        "tip",
        0.4,
        0.2,
        '        def Sphere "ball" (prepend apiSchemas = ["PhysicsCollisionAPI"])\n'
        "        {\n            double radius = 0.03\n        }",
    )
    + """
    def PhysicsFixedJoint "anchor"
    {
        rel physics:body1 = </World/base>
        point3f physics:localPos0 = (0, 0, 0.1)
    }"""
    + _joint(
        "Revolute",
        "yaw",
        "base",
        "upper",
        0.1,
        _limits("Z", -math.degrees(2.0), math.degrees(2.0)),
    )  # fmt: skip
    + _joint(
        "Revolute",
        "pitch",
        "base",
        "upper",
        0.1,
        _limits("Y", -math.degrees(1.5), math.degrees(1.5)),
    )  # fmt: skip
    + _joint("Prismatic", "slide", "upper", "tip", 0.2, _limits("Z", 0.0, 0.1))
    + "\n}\n"
)
JOINTS = ["yaw", "pitch", "slide"]


class UsdToyAgent(BaseAgent):
    """A fixed base, a two-axis shoulder and a slider, read from USD."""

    uid = "usd_toy"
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


def test_agent_from_usd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "toy.usda"
    path.write_text(TOY_USD)
    monkeypatch.setattr(UsdToyAgent, "usd_path", str(path))
    sim = NewtonSim(num_envs=2, cfg=NewtonSimConfig(spacing=1.0))
    scene = ManiSkillScene(physics_sim=sim, render_sim=sim)
    with caplog.at_level(logging.WARNING):
        agent = UsdToyAgent(scene, control_freq=sim.cfg.control_freq)
    assert caplog.text.count("only the articulation is loaded") == 1
    assert "the actors 'floor' are not" in caplog.text

    assert agent.movable_joint_names == JOINTS
    links = {link.link_name: link for link in agent._builder.link_builders}
    assert isinstance(links["base"].joint_record, FixedJointRecord)
    upper = links["upper"].joint_record
    assert isinstance(upper, MultiAxisJointRecord)
    assert [axis.name for axis in upper.axes] == ["yaw", "pitch"]
    # The limits are written in single-precision degrees.
    assert [axis.limits for axis in upper.axes] == [
        pytest.approx((-2.0, 2.0), rel=1e-6),
        pytest.approx((-1.5, 1.5), rel=1e-6),
    ]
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
