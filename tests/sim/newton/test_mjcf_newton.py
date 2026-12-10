# Builds the MJCF feature file on Newton: every builder compiles, joint columns follow
# the file's joints, Newton's forward kinematics at the keyframe matches MuJoCo's, and the
# scene steps without blowing up.

from pathlib import Path

import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from mani_skill.envs.scene import ManiSkillScene
from mani_skill.sim.core.pose import Pose
from mani_skill.sim.newton.sim import NewtonSim, NewtonSimConfig

FEATURES = Path(__file__).parents[2] / "assets" / "mjcf" / "features.xml"

FK_TOLERANCE = 1e-5
"""Position [m] and angle [rad] tolerance of Newton's float32 forward kinematics
against MuJoCo's float64 (design 5, oracle 2)."""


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
