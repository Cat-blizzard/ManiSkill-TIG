"""Contracts for the opt-in Newton SolverSteel backend."""

import json
from typing import Any, cast

import numpy as np
import pytest
import warp as wp

from mani_skill.envs import make
from mani_skill.envs.scene import ManiSkillScene
from mani_skill.envs.tasks.pick_cube import PickCube
from mani_skill.sim.core import Pose
from mani_skill.sim.core.base_sim import BaseSimConfig
from mani_skill.sim.core.builders.records import PhysicalMaterialRecord
from mani_skill.sim.newton.sim import NewtonSim, NewtonSimConfig
from mani_skill.sim.newton.steel import SteelSimConfig

DEVICES = ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu_sim)]


@pytest.mark.parametrize(
    "option",
    [
        {"solver_iterations": 0},
        {"free_body_angular_damping": -1},
        {"free_body_linear_damping": float("inf")},
        {"contacts_per_world": -1},
        {"free_body_constraint_max": False},
        {"articulation_constraint_max": 1.2},
        {"friction_anchor_beta": float("nan")},
        {"friction_anchor_beta": -0.1},
        {"enable_joint_velocity_limits": 1},
        {"check_capacity": None},
    ],
)
def test_invalid_steel_options(option: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match=next(iter(option))):
        SteelSimConfig(**option)


def test_solver_selection_is_unambiguous() -> None:
    with pytest.raises(TypeError, match="SteelSimConfig"):
        make(
            "PickCube-v1", physics_backend="newton.steel", sim_config=NewtonSimConfig()
        )
    with pytest.raises(TypeError, match="newton.steel"):
        make(
            "PickCube-v1", physics_backend="newton.mj_warp", sim_config=SteelSimConfig()
        )
    with pytest.raises(TypeError, match="integrator"):
        bad: dict[str, Any] = {"integrator": "discrete"}
        SteelSimConfig(**bad)
    for config in (None, BaseSimConfig(sim_freq=100, control_freq=20)):
        env = make("Empty-v1", physics_backend="newton.steel", sim_config=config)
        try:
            env.step(None)
            runtime = env.get_runtime_config()
            assert runtime["backend"]["physics_backend"] == "newton.steel"
            assert (
                runtime["simulation"]["compiled"]["solver_implementation"]
                == "SolverSteel"
            )
            assert runtime["simulation"]["physics_steps_per_control"] == (
                4 if config is None else 5
            )
        finally:
            env.close()


def test_reject_unsupported_materials_and_engine_settings() -> None:
    sim = NewtonSim(cfg=SteelSimConfig(), physics_device="cpu")
    try:
        scene = ManiSkillScene(physics_sim=sim, render_sim=sim)
        builder = scene.create_actor_builder()
        builder.add_box_collision(
            half_size=(0.02,) * 3, engine_params={"mujoco:condim": 4}
        )
        with pytest.raises(ValueError, match="mujoco:condim"):
            builder.build("a")
        builder = scene.create_actor_builder()
        builder.add_box_collision(
            half_size=(0.02,) * 3,
            material=PhysicalMaterialRecord(static_friction=1.0, dynamic_friction=0.5),
        )
        with pytest.raises(ValueError, match="single friction"):
            builder.build("b")
    finally:
        sim.close()


@pytest.mark.parametrize("device", DEVICES)
def test_steel_runtime_support_reset_and_snapshot(device: str) -> None:
    if device.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    env = PickCube(
        num_envs=3,
        physics_backend=f"newton.steel:{device}",
        control_mode="pd_joint_delta_pos",
        sim_config=SteelSimConfig(
            sim_freq=100,
            control_freq=20,
            solver_iterations=24,
            collide_every_substep=True,
        ),
    )
    try:
        sim = env.scene.physics_sim
        start, _ = env.reset(seed=127)
        action = np.zeros((3, 8), dtype=np.float32)
        action[:, 7] = 1
        obs = start
        for _ in range(5):
            obs, *_ = env.step(action)
        obs = cast(np.ndarray, obs)
        start = cast(np.ndarray, start)
        # Drive the arm to its *current* position. With gravity compensation
        # outside the solver the arm must not start falling between ticks.
        np.testing.assert_allclose(obs[:, :7], start[:, :7], atol=1e-5)
        np.testing.assert_allclose(obs[:, 9:16], 0, atol=1e-5)
        cfg = env.get_runtime_config()
        assert json.loads(json.dumps(cfg, allow_nan=False)) == cfg
        assert cfg["simulation"]["contact_force_sample"] == "last_physics_step"
        assert cfg["simulation"]["collision_refresh_hz"] == 100
        compiled = cfg["simulation"]["compiled"]
        assert compiled["model_device"] == device
        assert compiled["cuda_graph"] == device.startswith("cuda")
        assert compiled["solver_iterations"] == 24
        assert compiled["drive_mode"] == "rows"
        assert compiled["integrator"] == "symplectic_euler"
        assert compiled["gravity_compensated_bodies"] > 0
        np.testing.assert_allclose(
            compiled["free_body_angular_damping_range"], [0.05, 0.05]
        )
        assert compiled["free_body_linear_damping_range"] == [0.0, 0.0]
        assert compiled["rigid_contact_capacity_total"] == 3 * 1024
        high = compiled["constraint_row_watermarks"]
        assert (
            0
            < high["articulation_raw_high_water"]
            <= compiled["articulation_constraint_max"]
        )
        assert high["articulation_overflow_world_steps"] == 0
        forces = sim.get_pairwise_contact_forces(env.cube, env.table)
        np.testing.assert_allclose(forces[:, 2], 0.064 * 9.81, atol=1e-4)
        np.testing.assert_allclose(
            sim.get_pairwise_contact_forces(env.table, env.cube), -forces, atol=1e-6
        )
        before = env.capture_episode()
        expected = env.step(action)[0].copy()
        env.restore_episode(before)
        env.reset(env_idx=[2, 0])
        now = sim.get_pairwise_contact_forces(env.cube, env.table)
        np.testing.assert_array_equal(now[[2, 0]], 0)
        np.testing.assert_allclose(now[1], forces[1], atol=1e-6)
        np.testing.assert_allclose(env.step(action)[0][1], expected[1], atol=2e-5)
        env.reset(seed=321)
        env.restore_episode(before)
        np.testing.assert_array_equal(env.elapsed_steps, [5, 5, 5])
        np.testing.assert_allclose(
            sim.get_pairwise_contact_forces(env.cube, env.table), forces, atol=1e-6
        )
        np.testing.assert_allclose(env.step(action)[0], expected, atol=2e-5)
        assert env.agent is not None
        with pytest.raises(ValueError, match="joint friction"):
            env.agent.robot.find_joint_by_name("panda_joint1").set_friction(1.0)
    finally:
        env.close()


@pytest.mark.parametrize("deferred", [False, True])
def test_steel_capacity_loss_cannot_hide_behind_a_reset(deferred: bool) -> None:
    env = PickCube(
        physics_backend="newton.steel",
        sim_config=SteelSimConfig(articulation_constraint_max=32),
    )
    try:
        sim = cast(NewtonSim, env.scene.physics_sim)
        with pytest.raises(RuntimeError, match="capacity"):
            if deferred:
                with sim.defer_capacity_checks():
                    env.step(None)
                    env.reset()
            else:
                env.step(None)
        assert env.get_observation_clock()["scene_generation"] == 1
        env.reset()
        assert env.scene.physics_sim is sim
        sim.check_capacity()
        # Clearing the affected rows cannot make an undersized workspace fit.
        with pytest.raises(RuntimeError, match="capacity"):
            env.step(None)
    finally:
        env.close()


@pytest.mark.parametrize("device", DEVICES)
def test_deferred_steel_loss_rejects_reset_before_any_writes(device: str) -> None:
    if device.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    env = PickCube(
        num_envs=3,
        physics_backend=f"newton.steel:{device}",
        sim_config=SteelSimConfig(articulation_constraint_max=256),
    )
    try:
        initial, _ = env.reset(seed=9)
        initial = cast(np.ndarray, initial)
        clean = env.capture_episode()
        sim = cast(NewtonSim, env.scene.physics_sim)
        assert sim._steel is not None
        env.step(None)
        before = env.get_obs()
        assert isinstance(before, np.ndarray)
        before = before.copy()
        clock = env.get_observation_clock()
        rng = [r.bit_generator.state for r in env._batched_episode_rng]
        with pytest.raises(RuntimeError, match=r"worlds \[0\]"):
            with sim.defer_capacity_checks():
                # Only world zero reports a dropped row. No task hook should run,
                # even when the caller would reset a different world.
                overflow = sim._steel.solver.constraint_overflow
                flags = overflow.numpy().copy()
                flags[0] = True
                overflow.assign(flags)
                with pytest.raises(RuntimeError, match=r"worlds \[0\]"):
                    sim.reset_episode([0])
                with pytest.raises(RuntimeError, match=r"worlds \[0\]"):
                    env.reset(env_idx=[2], seed=77)
                assert env.get_observation_clock() == clock
                assert rng == [r.bit_generator.state for r in env._batched_episode_rng]
                np.testing.assert_array_equal(env.get_obs(), before)
                with pytest.raises(RuntimeError, match=r"worlds \[0\]"):
                    env.reset(seed=88, reconfigure=True)

        assert env.scene.physics_sim is sim
        assert env.get_observation_clock() == clock
        assert rng == [r.bit_generator.state for r in env._batched_episode_rng]
        # Snapshots restore episode state without hiding capacity errors.
        env.restore_episode(clean)
        np.testing.assert_array_equal(env.get_obs(), initial)
        with pytest.raises(RuntimeError, match=r"worlds \[0\]"):
            sim.check_capacity()
        env.reset(env_idx=[0])
        sim.check_capacity()
        recovered = env.get_obs()
        assert isinstance(recovered, np.ndarray)
        np.testing.assert_array_equal(recovered[1:], initial[1:])
        env.restore_episode(clean)
        env.step(None)
        assert env.get_observation_clock()["scene_generation"] == 1
    finally:
        env.close()


@pytest.mark.parametrize("device", DEVICES)
def test_last_tick_force_and_graph_match_manual_steps(device: str) -> None:
    if device.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    # Arrange a contact part-way through a control step. Its mean and its
    # final force differ, which makes a sample from the wrong tick visible.
    env = PickCube(
        physics_backend=f"newton.steel:{device}",
        sim_config=SteelSimConfig(collide_every_substep=True),
    )
    try:
        env.reset(seed=4)
        sim = cast(NewtonSim, env.scene.physics_sim)
        env.cube.pose = Pose((0.35, 0.3, 0.026))
        before = env.capture_episode()
        samples: list[float] = []
        for _ in range(16):
            sim.physics_step()
            samples.append(
                float(sim.get_pairwise_contact_forces(env.cube, env.table)[0, 2])
            )
        assert max(samples) - min(samples) > 1.0
        state = env.get_obs()
        assert isinstance(state, np.ndarray)
        manual = state.copy()
        env.restore_episode(before)
        for tick in range(3, 16, 4):
            sim.control_step()
            force = sim.get_pairwise_contact_forces(env.cube, env.table)[0, 2]
            assert force == pytest.approx(samples[tick], abs=2e-4)
        replayed = env.get_obs()
        assert isinstance(replayed, np.ndarray)
        np.testing.assert_allclose(replayed, manual, atol=2e-5)
    finally:
        env.close()


@pytest.mark.parametrize("device", DEVICES)
def test_restore_steel_sliding_friction_history(device: str) -> None:
    if device.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    env = PickCube(
        num_envs=3,
        physics_backend=f"newton.steel:{device}",
        sim_config=SteelSimConfig(collide_every_substep=True),
    )
    try:
        sim = cast(NewtonSim, env.scene.physics_sim)
        env.cube.linear_velocity = wp.array(
            [[0.06, 0, 0.0], [0, 0.075, 0.0], [-0.06, 0, 0.0]],
            dtype=wp.vec3f,
            device=device,
        )
        sim.physics_step()
        saved = env.capture_episode()
        force = sim.get_pairwise_contact_forces(env.cube, env.table)
        assert force[0, 0] < 0 and force[1, 1] < 0 and force[2, 0] > 0
        sim.physics_step()
        expected = cast(np.ndarray, env.cube.linear_velocity.numpy()).copy()
        expected_force = sim.get_pairwise_contact_forces(env.cube, env.table)
        env.restore_episode(saved)
        env.reset(env_idx=[0, 2])
        sim.physics_step()
        np.testing.assert_allclose(
            cast(np.ndarray, env.cube.linear_velocity.numpy())[1],
            expected[1],
            atol=1e-5,
        )
        np.testing.assert_allclose(
            sim.get_pairwise_contact_forces(env.cube, env.table)[1],
            expected_force[1],
            atol=1e-4,
        )
        env.reset()
        env.restore_episode(saved)
        sim.physics_step()
        np.testing.assert_allclose(
            cast(np.ndarray, env.cube.linear_velocity.numpy()), expected, atol=1e-5
        )
        np.testing.assert_allclose(
            sim.get_pairwise_contact_forces(env.cube, env.table),
            expected_force,
            atol=1e-4,
        )
    finally:
        env.close()


@pytest.mark.parametrize("device", DEVICES)
def test_steel_ordering_is_local_to_one_environment(device: str) -> None:
    if device.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    default = wp.config.deterministic
    cfg = SteelSimConfig(deterministic_solve=True)
    env = PickCube(
        num_envs=4,
        physics_backend=f"newton.steel:{device}",
        sim_config=cfg,
        control_mode="pd_joint_delta_pos",
    )
    try:
        actual = env.get_runtime_config()["simulation"]["compiled"]
        assert actual["solver_determinism"] == "RUN_TO_RUN"
        assert actual["deterministic_contacts"] is True
        sequence = (
            np.random.default_rng(48).uniform(-1, 1, (10, 4, 8)).astype(np.float32)
        )

        def repeat():
            env.reset(seed=102)
            return np.stack([env.step(a)[0].copy() for a in sequence])

        first, second = repeat(), repeat()
        np.testing.assert_array_equal(first, second)
    finally:
        env.close()
    assert wp.config.deterministic == default
    assert not SteelSimConfig().deterministic_solve


@pytest.mark.parametrize("device", DEVICES)
def test_passive_slider_uses_steel_limit_rows_without_mujoco_attributes(
    device: str,
) -> None:
    from mani_skill.sim.core.builders.records import PrismaticJointRecord

    if device.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    sim = NewtonSim(num_envs=2, cfg=SteelSimConfig(), physics_device=device)
    try:
        scene = ManiSkillScene(physics_sim=sim, render_sim=sim)
        b = scene.create_articulation_builder()
        base = b.create_link_builder()
        base.set_name("base").add_box_collision(half_size=(0.05,) * 3)
        link = b.create_link_builder(base)
        link.set_name("slider").set_mass_and_inertia(1.0, inertia=(0.01,) * 3)
        link.set_joint_properties(
            PrismaticJointRecord(name="slide", limits=(-1.0, 0.1))
        )
        robot = b.build("slider_rig", fix_root_link=True)
        sim.compile_physical_scene()
        robot.set_qvel(np.ones((2, 1), np.float32))
        for _ in range(10):
            sim.control_step()
        np.testing.assert_allclose(
            cast(np.ndarray, robot.get_qpos().numpy()), 0.1, atol=1e-3
        )
        np.testing.assert_allclose(
            cast(np.ndarray, robot.get_qvel().numpy()), 0.0, atol=1e-2
        )
    finally:
        sim.close()
