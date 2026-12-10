# Builds the MJCF feature file on Newton: every builder compiles, joint columns follow
# the file's joints, Newton's forward kinematics at the keyframe matches MuJoCo's, and the
# scene steps without blowing up.

from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import pytest
import warp as wp
from scipy.spatial.transform import Rotation

from mani_skill.envs.scene import ManiSkillScene
from mani_skill.sim.core.pose import Pose
from mani_skill.sim.newton.sim import NewtonSim, NewtonSimConfig

FEATURES = Path(__file__).parents[2] / "assets" / "mjcf" / "features.xml"

FK_TOLERANCE = 1e-5
"""Position [m] and angle [rad] tolerance of Newton's float32 forward kinematics
against MuJoCo's float64 (design 5, oracle 2)."""


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu_sim)]
)
@pytest.mark.parametrize("excluded", [False, True])
def test_cross_entity_exclusions_match_detected_contacts(
    tmp_path: Path, device: str, excluded: bool
) -> None:
    if device == "cuda" and not wp.is_cuda_available():
        pytest.skip("CUDA is not available")
    contact = (
        '<contact><exclude body1="ball" body2="ball_stop"/>'
        '<exclude body1="tip" body2="tip_stop"/></contact>'
        if excluded
        else ""
    )
    path = tmp_path / "exclude.xml"
    path.write_text(
        f"""<mujoco>
  <worldbody>
    <body name="ball" pos="0 0 1">
      <freejoint/>
      <geom name="ball_shape" type="sphere" size="0.1"/>
    </body>
    <body name="ball_stop" pos="0.15 0 1">
      <geom name="ball_stop_shape" type="sphere" size="0.1"/>
    </body>
    <body name="base" pos="2 0 1">
      <body name="tip">
        <joint type="slide" axis="1 0 0"/>
        <geom name="tip_shape" type="sphere" size="0.1"/>
      </body>
    </body>
    <body name="tip_stop" pos="2.15 0 1">
      <geom name="tip_stop_shape" type="sphere" size="0.1"/>
    </body>
  </worldbody>
  {contact}
</mujoco>
"""
    )
    reference = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(reference)
    mujoco.mj_forward(reference, data)
    assert data.ncon == (0 if excluded else 2)

    sim = NewtonSim(num_envs=2, physics_device=device)
    try:
        scene = ManiSkillScene(physics_sim=sim, render_sim=sim)
        parsed = scene.create_mjcf_loader().parse(str(path))
        (arm,) = parsed["articulation_builders"]
        (ball,) = parsed["actor_builders"]
        ball_stop, tip_stop = parsed["static_actor_builders"]
        # Runtime names are allowed to differ from the ones in the source.
        arm.set_name("renamed_robot").build()
        ball.build("renamed_ball")
        ball_stop.build_shared_static()
        tip_stop.set_scene_idxs([1]).build_static()
        # An identical fixture from a different builder remains collidable in
        # world 0, even though its label and pose match the excluded fixture.
        sibling = scene.create_actor_builder()
        sibling.collision_records = tip_stop.collision_records.copy()
        sibling.initial_pose = tip_stop.initial_pose
        sibling.set_scene_idxs([0]).build_static("unfiltered_stop")
        sim.compile_physical_scene()
        sim.control_step()

        contacts: Any = sim._contacts  # pyright: ignore[reportPrivateUsage]
        count = int(contacts.rigid_contact_count.numpy()[0])
        shape_pairs = zip(
            contacts.rigid_contact_shape0.numpy()[:count],
            contacts.rigid_contact_shape1.numpy()[:count],
            strict=True,
        )
        model: Any = sim.model
        worlds = model.shape_world.numpy()
        pairs = {
            (
                frozenset((model.shape_label[a], model.shape_label[b])),
                max(worlds[a], worlds[b]),
            )
            for a, b in shape_pairs
        }
        expected = {(frozenset(("tip_shape", "tip_stop_shape")), 0)}
        if not excluded:
            expected.update(
                {
                    (frozenset(("ball_shape", "ball_stop_shape")), 0),
                    (frozenset(("ball_shape", "ball_stop_shape")), 1),
                    (frozenset(("tip_shape", "tip_stop_shape")), 1),
                }
            )
        assert pairs == expected
        assert count == len(expected)
    finally:
        sim.close()


@pytest.mark.parametrize("device", ["cpu"])
def test_feature_file_builds_and_steps_on_newton(device: str) -> None:
    sim = NewtonSim(num_envs=2, cfg=NewtonSimConfig(spacing=0.0), physics_device=device)
    scene = ManiSkillScene(physics_sim=sim, render_sim=sim)
    parsed = scene.create_mjcf_loader().parse(str(FEATURES))
    articulations = {b.name: b.build() for b in parsed["articulation_builders"]}
    actors = {b.name: b.build(b.name) for b in parsed["actor_builders"]}
    for builder in parsed["kinematic_actor_builders"]:
        builder.build_kinematic(builder.name)
    for builder in parsed["static_actor_builders"]:
        builder.build_static(builder.name)
    sim.compile_physical_scene()

    model = mujoco.MjModel.from_xml_path(str(FEATURES))
    data = mujoco.MjData(model)
    key = parsed["keyframes"]["home"]
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_kinematics(model, data)
    for name, articulation in articulations.items():
        builder = next(b for b in parsed["articulation_builders"] if b.name == name)
        assert [
            j.name for j in articulation.active_joints
        ] == builder.movable_joint_names
        articulation.qpos = np.tile(key.qpos[name].astype(np.float32), (2, 1))
        for link in articulation.links:
            if link.name == "world" or "__" in link.name:
                continue
            body = model.body(link.name).id
            pose = np.asarray(link.pose.numpy(), dtype=np.float64)
            for env in range(2):
                error = np.abs(pose[env, :3] - data.xpos[body]).max()
                assert error < FK_TOLERANCE, (link.name, error)
                rotation = Rotation.from_quat(pose[env, 3:])
                expected = Rotation.from_quat(np.roll(data.xquat[body], -1))
                assert (rotation.inv() * expected).magnitude() < FK_TOLERANCE, link.name

    for _ in range(50):
        sim.control_step()
    for articulation in articulations.values():
        assert np.isfinite(np.asarray(articulation.qpos.numpy())).all()
    assert np.isfinite(np.asarray(actors["ball"].pose.numpy())).all()
    sim.close()


def test_collidable_mocap_has_no_dofs_and_follows_its_pose(tmp_path: Path) -> None:
    path = tmp_path / "mocap.xml"
    path.write_text(
        '<mujoco><worldbody><body name="target" mocap="true" pos="0 0 1">'
        '<geom type="box" size=".1 .1 .1" mass="2"/>'
        "</body></worldbody></mujoco>"
    )
    sim = NewtonSim(physics_device="cpu")
    try:
        scene = ManiSkillScene(physics_sim=sim, render_sim=sim)
        builder = scene.create_mjcf_loader().parse(str(path))[
            "kinematic_actor_builders"
        ][0]
        assert builder.mass_properties is not None and builder.mass_properties.mass == 2
        actor = builder.build_kinematic("target")
        sim.compile_physical_scene()
        model = sim._solver.mj_model
        body = model.body("target").id
        assert model.body_mocapid[body] >= 0 and model.body_jntnum[body] == 0
        actor.set_pose(Pose([1, 2, 3]))
        for _ in range(10):
            sim.control_step()
        np.testing.assert_allclose(actor.pose.numpy()[0, :3], [1, 2, 3], atol=1e-6)
    finally:
        sim.close()
