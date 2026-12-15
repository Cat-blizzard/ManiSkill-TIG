# Verifies the agent layer: action spaces, action conversion, drives and the PD joint
# position controllers, on a small generated robot with a mimic gripper.

import sys
import types
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import numpy as np
import pytest
import warp as wp

from mani_skill.agents import REGISTERED_AGENTS, BaseAgent, BoxSpec, register_agent
from mani_skill.agents.base_agent import ControllerConfigs, Keyframe
from mani_skill.agents.controllers import (
    PDJointPosController,
    PDJointPosControllerConfig,
    PDJointPosMimicController,
    PDJointPosMimicControllerConfig,
)
from mani_skill.agents.controllers.base_controller import (
    JointTargetTable,
    JointTargetWriter,
    as_action_rows,
)
from mani_skill.agents.spaces import concatenate
from mani_skill.envs.scene import ManiSkillScene
from mani_skill.sim.core.builders.records import PhysicalMaterialRecord, PoseRecord
from mani_skill.sim.newton.sim import NewtonSim, NewtonSimConfig

Array = np.ndarray[Any, Any]

_BOX_LINK = """
  <link name="{name}">
    <inertial><mass value="{mass}"/>
      <inertia ixx="{i}" iyy="{i}" izz="{i}" ixy="0" ixz="0" iyz="0"/></inertial>
    <collision><geometry><box size="{size} {size} {size}"/></geometry></collision>
  </link>"""

TOY_URDF = (
    '<robot name="toy">'
    + _BOX_LINK.format(name="base", mass=2.0, i=0.01, size=0.1)
    + _BOX_LINK.format(name="link1", mass=1.0, i=0.01, size=0.08)
    + _BOX_LINK.format(name="link2", mass=0.5, i=0.005, size=0.06)
    + _BOX_LINK.format(name="finger_left", mass=0.05, i=1e-5, size=0.02)
    + _BOX_LINK.format(name="finger_right", mass=0.05, i=1e-5, size=0.02)
    + _BOX_LINK.format(name="flap", mass=0.1, i=1e-4, size=0.03)
    + """
  <joint name="joint1" type="revolute"><parent link="base"/><child link="link1"/>
    <origin xyz="0 0 0.1"/><axis xyz="0 0 1"/>
    <limit lower="-2" upper="2" effort="50" velocity="2"/></joint>
  <joint name="joint2" type="revolute"><parent link="link1"/><child link="link2"/>
    <origin xyz="0 0 0.2"/><axis xyz="0 1 0"/>
    <limit lower="-1.5" upper="1.5" effort="50" velocity="2"/></joint>
  <joint name="finger_joint1" type="prismatic"><parent link="link2"/>
    <child link="finger_left"/><origin xyz="0 0 0.1"/><axis xyz="0 1 0"/>
    <limit lower="0" upper="0.04" effort="20" velocity="0.2"/></joint>
  <joint name="finger_joint2" type="prismatic"><parent link="link2"/>
    <child link="finger_right"/><origin xyz="0 0 0.1"/><axis xyz="0 -1 0"/>
    <limit lower="0" upper="0.04" effort="20" velocity="0.2"/>
    <mimic joint="finger_joint1"/></joint>
  <joint name="passive" type="revolute"><parent link="base"/><child link="flap"/>
    <origin xyz="0.2 0 0"/><axis xyz="1 0 0"/>
    <limit lower="-0.5" upper="0.5" effort="5" velocity="1"/></joint>
</robot>
"""
)
QPOS_ORDER = ["joint1", "joint2", "finger_joint1", "finger_joint2", "passive"]
REST = np.array([0.1, -0.2, 0.02, 0.02, 0.0], dtype=np.float32)


class ToyAgent(BaseAgent):
    """Two revolute joints, a mimic gripper and a joint no controller drives."""

    uid = "toy"
    disable_self_collisions = True
    urdf_config = dict(
        _materials=dict(
            grip=dict(static_friction=2.0, dynamic_friction=1.5, restitution=0.0)
        ),
        link=dict(
            finger_left=dict(material="grip", patch_radius=0.1, min_patch_radius=0.1)
        ),
    )
    keyframes = dict(rest=Keyframe(pose=PoseRecord(), qpos=REST))

    @property
    def _controller_configs(self) -> dict[str, ControllerConfigs]:
        arm = PDJointPosControllerConfig(
            ["joint1", "joint2"],
            lower=None,
            upper=None,
            stiffness=1e3,
            damping=1e2,
            force_limit=100,
            normalize_action=False,
        )
        gripper = PDJointPosMimicControllerConfig(
            ["finger_joint1", "finger_joint2"],
            lower=-0.01,
            upper=0.04,
            stiffness=1e3,
            damping=1e2,
            force_limit=100,
            friction=0.5,
        )
        return dict(pd_joint_pos=dict(arm=arm, gripper=gripper))


@pytest.fixture
def toy_urdf(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    path = tmp_path / "toy.urdf"
    path.write_text(TOY_URDF)
    monkeypatch.setattr(ToyAgent, "urdf_path", str(path))
    return str(path)


def _numpy(value: Any) -> Array:
    return cast(Array, value.numpy())


def _make_agent(
    num_envs: int, device: str | None = None, cls: type[BaseAgent] = ToyAgent
) -> tuple[NewtonSim, BaseAgent]:
    sim = NewtonSim(
        num_envs=num_envs, cfg=NewtonSimConfig(spacing=0.0), physics_device=device
    )
    scene = ManiSkillScene(physics_sim=sim, render_sim=sim)
    agent = cls(scene, control_freq=sim.cfg.control_freq)
    sim.compile_physical_scene()
    agent.initialize()
    return sim, agent


# ---------------------------------------------------------------------------- #
# Spaces and actions
# ---------------------------------------------------------------------------- #
def test_box_spec_bounds_batching_and_concatenation() -> None:
    box = BoxSpec.create(-1.0, [1.0, 2.0, 3.0])
    assert box.shape == (3,)
    assert box.dtype == np.float32
    np.testing.assert_array_equal(box.low, [-1.0, -1.0, -1.0])
    assert box.contains([0.0, 2.0, -1.0])
    assert not box.contains([0.0, 2.5, -1.0])
    assert not box.contains([0.0, 0.0])
    batched = box.batched(4)
    assert batched.shape == (4, 3)
    np.testing.assert_array_equal(batched.high[3], [1.0, 2.0, 3.0])
    assert BoxSpec.create(0.0, 1.0, (2,)) == BoxSpec.create([0.0, 0.0], [1.0, 1.0])

    flat, mapping = concatenate(
        {"arm": box, "gripper": BoxSpec.create(-1.0, 1.0, (1,))}
    )
    assert flat.shape == (4,)
    assert mapping == {"arm": (0, 3), "gripper": (3, 4)}
    with pytest.raises(ValueError, match="above"):
        BoxSpec.create(1.0, 0.0, (2,))


def test_box_spec_converts_to_gymnasium_lazily(monkeypatch: pytest.MonkeyPatch) -> None:
    """Construct a spec without Gymnasium, then convert after it becomes available."""
    # Collection can cache the exact submodule imported by to_gymnasium().
    monkeypatch.setitem(sys.modules, "gymnasium", None)
    monkeypatch.setitem(sys.modules, "gymnasium.spaces", None)
    box = BoxSpec.create(-1.0, 1.0, (2,))
    with pytest.raises(ImportError, match=r"mani-skill\[gymnasium\]"):
        box.to_gymnasium()

    calls: list[tuple[Array, Array, Any]] = []
    gymnasium = types.ModuleType("gymnasium")
    spaces = types.ModuleType("gymnasium.spaces")

    def fake_box(low: Array, high: Array, dtype: Any) -> str:
        calls.append((low, high, dtype))
        return "box"

    spaces.Box = fake_box  # pyright: ignore[reportAttributeAccessIssue]
    gymnasium.spaces = spaces  # pyright: ignore[reportAttributeAccessIssue]
    monkeypatch.setitem(sys.modules, "gymnasium", gymnasium)
    monkeypatch.setitem(sys.modules, "gymnasium.spaces", spaces)
    assert box.to_gymnasium() == "box"
    np.testing.assert_array_equal(calls[0][0], [-1.0, -1.0])
    assert calls[0][2] is np.float32


class _DLPackOnly:
    """An array that only exposes DLPack, like a torch tensor."""

    def __init__(self, array: Any) -> None:
        self._array = array

    def __dlpack__(self, **kwargs: Any) -> Any:
        return self._array.__dlpack__(**kwargs)

    def __dlpack_device__(self) -> Any:
        return self._array.__dlpack_device__()


def test_actions_are_converted_to_float32_rows() -> None:
    cpu = wp.get_device("cpu")
    single = [0.5, -1.0, 2.0]
    rows, stride = as_action_rows(single, 4, 3, cpu)
    assert stride == 0 and _numpy(rows).shape == (1, 3) and rows.dtype == wp.float32
    np.testing.assert_array_equal(_numpy(rows), [single])

    batch = np.arange(12, dtype=np.float64).reshape(4, 3)
    actions: list[Any] = [
        batch,
        batch.tolist(),
        wp.array(batch, dtype=wp.float64, device="cpu"),
        wp.array(batch.astype(np.float32), dtype=wp.float32, device="cpu"),
        _DLPackOnly(wp.array(batch.astype(np.float32), dtype=wp.float32, device="cpu")),
    ]
    for action in actions:
        rows, stride = as_action_rows(action, 4, 3, cpu)
        assert stride == 1 and rows.dtype == wp.float32
        np.testing.assert_array_equal(_numpy(rows), batch)

    # One environment: (dim,) and (1, dim) are the same action.
    rows, stride = as_action_rows(np.ones((1, 3)), 1, 3, cpu)
    assert stride == 0
    for bad in (np.ones(2), np.ones((3, 3)), np.ones((4, 3, 1))):
        with pytest.raises(ValueError, match="expected"):
            as_action_rows(bad, 4, 3, cpu)


# ---------------------------------------------------------------------------- #
# Agent
# ---------------------------------------------------------------------------- #
def test_agent_sets_drives_gravity_and_materials_before_building(toy_urdf: str) -> None:
    sim = NewtonSim(num_envs=1, cfg=NewtonSimConfig(spacing=0.0))
    scene = ManiSkillScene(physics_sim=sim, render_sim=sim)
    agent = ToyAgent(scene, control_freq=60)
    links = {link.link_name: link for link in agent._builder.link_builders}

    assert agent.movable_joint_names == QPOS_ORDER
    for link in agent._builder.link_builders:
        assert link.disable_gravity
    joint1 = links["link1"].joint_record.drive
    assert joint1 is not None and joint1.mode == "position"
    assert (joint1.stiffness, joint1.damping, joint1.force_limit) == (1e3, 1e2, 100.0)
    finger2 = links["finger_right"].joint_record.drive
    assert finger2 is not None and finger2.mode == "position"
    # The URDF loader drives every movable joint; joints no controller drives lose it.
    assert links["flap"].joint_record.drive is None
    # URDF damping stays the joint's passive damping.
    assert links["link1"].joint_record.damping == 0.0

    material = links["finger_left"].collision_records[0].material
    assert material == PhysicalMaterialRecord(
        static_friction=2.0, dynamic_friction=1.5, restitution=0.0
    )
    assert links["finger_right"].collision_records[0].material is None

    sim.compile_physical_scene()
    mu = _numpy(sim.model.shape_material_mu)
    np.testing.assert_allclose(
        np.unique(mu), [PhysicalMaterialRecord().static_friction, 2.0]
    )
    with pytest.raises(RuntimeError, match="initialize"):
        agent.set_action(np.zeros(3))
    agent.initialize()
    assert agent.control_mode == "pd_joint_pos"
    sim.close()


def test_agent_rejects_unknown_urdf_config(toy_urdf: str) -> None:
    sim = NewtonSim(num_envs=1, cfg=NewtonSimConfig(spacing=0.0))
    scene = ManiSkillScene(physics_sim=sim, render_sim=sim)

    class Unknown(ToyAgent):
        urdf_config = dict(link=dict(finger_left=dict(texture="x")))

    class Missing(ToyAgent):
        urdf_config = dict(link=dict(finger_left=dict(material="none")))

    with pytest.raises(ValueError, match="unknown urdf_config keys"):
        Unknown(scene, control_freq=60)
    with pytest.raises(ValueError, match="undefined material"):
        Missing(scene, control_freq=60)
    with pytest.raises(ValueError, match="not a control mode"):
        ToyAgent(scene, control_freq=60, control_mode="pd_ee_pose")


def test_pd_joint_pos_targets_and_drive_properties(toy_urdf: str) -> None:
    sim, agent = _make_agent(3)
    robot = agent.robot

    space = agent.single_action_space
    np.testing.assert_allclose(space.low, [-2.0, -1.5, -1.0])
    np.testing.assert_allclose(space.high, [2.0, 1.5, 1.0])
    assert agent.action_space.shape == (3, 3)

    for name in ("joint1", "joint2", "finger_joint1", "finger_joint2"):
        joint = robot.active_joints_map[name]
        np.testing.assert_allclose(_numpy(joint.get_stiffness()), 1e3)
        np.testing.assert_allclose(_numpy(joint.get_damping()), 1e2)
        np.testing.assert_allclose(_numpy(joint.get_force_limit()), 100.0)
    np.testing.assert_allclose(
        _numpy(robot.active_joints_map["joint1"].get_friction()), 0.0
    )
    np.testing.assert_allclose(
        _numpy(robot.active_joints_map["finger_joint2"].get_friction()), 0.5
    )

    # One action for every environment. Arm targets are raw and not clipped; the
    # gripper action 0 is the middle of [-0.01, 0.04].
    agent.set_action([0.5, 3.0, 0.0])
    targets = _numpy(robot.get_drive_targets(QPOS_ORDER[:4]))
    np.testing.assert_allclose(targets, [[0.5, 3.0, 0.015, 0.015]] * 3, atol=1e-7)

    # One action per environment: gripper actions are clipped to [-1, 1].
    agent.set_action(
        np.array([[0.1, 0.2, -5.0], [0.3, 0.4, 1.0], [0.5, 0.6, 0.5]], np.float32)
    )
    targets = _numpy(robot.get_drive_targets(QPOS_ORDER[:4]))
    np.testing.assert_allclose(
        targets,
        [
            [0.1, 0.2, -0.01, -0.01],
            [0.3, 0.4, 0.04, 0.04],
            [0.5, 0.6, 0.0275, 0.0275],
        ],
        atol=1e-7,
    )
    with pytest.raises(ValueError, match="expected"):
        agent.set_action(np.zeros(4))
    sim.close()


def test_agent_reset_holds_the_joint_positions(toy_urdf: str) -> None:
    sim, agent = _make_agent(2)
    robot = agent.robot
    other = REST + np.array([0.3, 0.2, 0.01, 0.01, 0.0], dtype=np.float32)

    agent.reset(REST)
    agent.reset(other, env_idx=[1])
    expected = np.stack([REST, other])
    np.testing.assert_allclose(_numpy(robot.get_qpos()), expected, atol=1e-7)
    np.testing.assert_array_equal(_numpy(robot.get_qvel()), 0.0)
    np.testing.assert_array_equal(_numpy(robot.get_qf()), 0.0)
    np.testing.assert_allclose(
        _numpy(robot.get_drive_targets(QPOS_ORDER[:4])), expected[:, :4], atol=1e-7
    )
    for _ in range(30):
        sim.control_step()
    np.testing.assert_allclose(_numpy(robot.get_qpos()), expected, atol=1e-3)
    sim.close()


def test_legacy_absolute_and_delta_tables_keep_their_joint_rows(toy_urdf: str) -> None:
    sim, agent = _make_agent(2)
    try:
        robot = agent.robot
        agent.reset(REST)
        robot.set_qpos([0.3, 0.4, 0.02, 0.02, 0.0], env_idx=[1])
        # Legacy controllers construct the original seven columns positionally.
        absolute = JointTargetTable(["joint1"], [0], [False], [-1], [1], [1], [0])
        delta = JointTargetTable(
            ["joint2"], [0], [False], [-1], [1], [1], [0], ["joint2"]
        )
        combined = JointTargetTable()
        combined.extend(absolute, 0)
        combined.extend(delta, 1)
        assert combined.reference_joint == [None, "joint2"]
        writer = JointTargetWriter(combined, robot, 2)
        writer.write(*as_action_rows([0.4, 0.1], 2, 2, writer.device))
        np.testing.assert_allclose(
            _numpy(robot.get_drive_targets(["joint1", "joint2"])),
            [[0.4, -0.1], [0.4, 0.5]],
            atol=1e-7,
        )
        with pytest.raises(ValueError, match="action width"):
            writer.write(*as_action_rows([0.4], 2, 1, writer.device))
        combined.reference_joint.pop()
        with pytest.raises(ValueError, match="reference_joint"):
            JointTargetWriter(combined, robot, 2)
        with pytest.raises(ValueError, match="reference_joint"):
            absolute.extend(combined, 1)
        assert absolute.joint_names == ["joint1"]
        absolute.offset.clear()
        with pytest.raises(ValueError, match="offset"):
            JointTargetWriter(absolute, robot, 2)
    finally:
        sim.close()


def test_mimic_delta_uses_controlling_joint_position(toy_urdf: str) -> None:
    sim, agent = _make_agent(1)
    try:
        robot = agent.robot
        # Order the joints differently from the articulation and give them different
        # positions so mistakenly reading the follower's position changes the target.
        joint_names = ["finger_joint2", "finger_joint1"]
        config = PDJointPosMimicControllerConfig(
            joint_names,
            lower=-0.02,
            upper=0.02,
            stiffness=1e3,
            damping=1e2,
            use_delta=True,
            normalize_action=False,
            mimic={
                "finger_joint2": {
                    "joint": "finger_joint1",
                    "multiplier": -0.5,
                    "offset": 0.035,
                }
            },
        )
        controller = PDJointPosMimicController(config, robot, 1, 60, 240)
        robot.set_qpos([0.1, -0.2, 0.01, 0.02, 0.0])
        controller.set_action([0.015])
        np.testing.assert_allclose(
            _numpy(robot.get_drive_targets(joint_names)), [[0.0225, 0.025]], atol=1e-7
        )
    finally:
        sim.close()


def test_unsupported_pd_joint_pos_options_raise(toy_urdf: str) -> None:
    sim, agent = _make_agent(1)
    unsupported: list[dict[str, Any]] = [
        dict(use_target=True),
        dict(interpolate=True),
        dict(drive_mode="acceleration"),
    ]
    for options in unsupported:
        config = PDJointPosControllerConfig(
            ["joint1"], None, None, stiffness=1.0, damping=1.0, **options
        )
        with pytest.raises(NotImplementedError, match="M3"):
            PDJointPosController(config, agent.robot, 1, 60, 240)
    config = PDJointPosControllerConfig(
        ["flap"], None, None, stiffness=1.0, damping=1.0
    )
    with pytest.raises(ValueError, match="not active joints"):
        PDJointPosController(config, agent.robot, 1, 60, 240)
    sim.close()


@patch.dict(REGISTERED_AGENTS)
def test_register_agent() -> None:
    @register_agent()
    class Registered(BaseAgent):
        uid = "test-registered-agent"

    assert REGISTERED_AGENTS["test-registered-agent"].agent_cls is Registered

    @register_agent()
    class Duplicate(BaseAgent):
        uid = "test-registered-agent"

    assert REGISTERED_AGENTS["test-registered-agent"].agent_cls is Registered

    @register_agent(override=True)
    class Override(BaseAgent):
        uid = "test-registered-agent"

    assert REGISTERED_AGENTS["test-registered-agent"].agent_cls is Override
    assert Duplicate.uid == Override.uid


@pytest.mark.gpu_sim
def test_pd_joint_pos_accepts_device_arrays_on_gpu(toy_urdf: str) -> None:
    if not wp.is_cuda_available():
        pytest.skip("CUDA is not available")
    sim, agent = _make_agent(8, "cuda:0")
    actions = np.tile(np.array([0.2, -0.3, 1.0], np.float32), (8, 1))
    actions[:, 0] += np.arange(8, dtype=np.float32) * 0.01
    expected = np.stack(
        [actions[:, 0], actions[:, 1], np.full(8, 0.04), np.full(8, 0.04)], axis=1
    )
    device_actions = cast(Any, wp.array(actions, dtype=wp.float32, device="cuda:0"))

    class CudaArray:
        """An array that only exposes ``__cuda_array_interface__``, like CuPy."""

        def __init__(self, array: Any) -> None:
            self.__cuda_array_interface__: Any = array.__cuda_array_interface__

    for action in (
        device_actions,
        CudaArray(device_actions),
        _DLPackOnly(device_actions),
    ):
        agent.set_action(np.zeros(3, np.float32))
        agent.set_action(action)
        targets = _numpy(agent.robot.get_drive_targets(QPOS_ORDER[:4]))
        np.testing.assert_allclose(targets, expected, atol=1e-7)
    sim.close()
