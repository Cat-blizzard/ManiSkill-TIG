import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import warp as wp

from mani_skill.envs import make
from mani_skill.sim.newton.sim import NewtonSimConfig


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu_sim)]
)
def test_live_config(device: str) -> None:
    if device.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("requires CUDA")
    env = make("PickCube-v1", physics_backend=f"newton.mj_warp:{device}")
    try:
        before = env.get_obs()
        cfg = env.get_runtime_config()
        assert json.loads(json.dumps(cfg, allow_nan=False)) == cfg
        assert cfg["env_id"] == "PickCube-v1"
        assert env.agent is not None and env.agent.urdf_path is not None
        digest = hashlib.sha256(Path(env.agent.urdf_path).read_bytes()).hexdigest()
        assert cfg["robot_description_sha256"]["urdf"] == digest
        cfg["robot_description_sha256"].clear()
        assert env.get_runtime_config()["robot_description_sha256"]["urdf"] == digest
        assert cfg["requested"]["control_mode"] is None
        assert cfg["control_mode"] == "pd_joint_pos"
        assert cfg["episode"]["max_steps"] == 50
        assert cfg["episode"]["seconds"] == pytest.approx(50 / 60)
        mapping = cfg["single_action"]["joint_targets"]
        assert mapping["input_unit"] == ["rad"] * 7 + ["normalized"] * 2
        assert mapping["source"][-2:] == [7, 7]
        assert mapping["target_unit"][-2:] == ["m", "m"]
        sim = cfg["simulation"]
        assert sim["config"]["deterministic_contacts"] is False
        assert sim["compiled"]["deterministic_contacts"] is False
        assert sim["compiled"]["integrator"] == "implicitfast"
        assert sim["compiled"]["solver_tolerance_range"] == pytest.approx([1e-6] * 2)
        assert sim["compiled"]["line_search_tolerance_range"] == pytest.approx(
            [1e-2] * 2
        )
        assert sim["compiled"]["warmstart_enabled"]
        assert sim["compiled"]["iteration_warning_prints"] == {
            "ITERATIONS": True,
            "LS_ITERATIONS": True,
        }
        if not sim["compiled"]["capacity_check"]:
            assert sim["iteration_flags_since_compile"] is None
        assert sim["compiled"]["model_device"] == device
        assert sim["compiled"]["cuda_graph"] == device.startswith("cuda")
        assert sim["compiled"]["render_device"] is None
        assert sim["physics_steps_per_control"] == 4
        assert sim["collision_refresh_hz"] == 60
        assert sim["config"]["use_cuda_graph"]
        cfg["requested"].clear()
        mapping["low"][0] = 123
        assert env.get_runtime_config()["requested"]
        assert (
            env.get_runtime_config()["single_action"]["joint_targets"]["low"][0] != 123
        )
        np.testing.assert_array_equal(before, env.get_obs())
        assert env.elapsed_steps.tolist() == [0]
    finally:
        env.close()
    with pytest.raises(RuntimeError, match="closed"):
        env.get_runtime_config()


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu_sim)]
)
def test_contact_order_is_explicit_and_survives_rebuild(device: str) -> None:
    bad: Any = 1
    with pytest.raises(ValueError, match="deterministic_contacts"):
        NewtonSimConfig(deterministic_contacts=bad)
    env = make(
        "PickCube-v1",
        num_envs=3,
        physics_backend=f"newton.mj_warp:{device}",
        sim_config=NewtonSimConfig(deterministic_contacts=True, check_capacity=True),
    )
    try:
        for rebuild in (False, True):
            env.reset(seed=21, reconfigure=rebuild)
            env.step(None)
            env.reset(seed=43, env_idx=[2, 0])
            env.step(None)
            info = env.get_runtime_config()["simulation"]
            assert info["config"]["deterministic_contacts"] is True
            assert info["compiled"]["deterministic_contacts"] is True
            assert info["compiled"]["cuda_graph"] == device.startswith("cuda")
            assert info["compiled"]["capacity_check"] is True
    finally:
        env.close()


def test_configured_clock_and_solver(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MANISKILL_NEWTON_CHECK_CAPACITY", "1")
    cfg = NewtonSimConfig(
        integrator="discrete",
        collide_every_substep=True,
        solver_iterations=17,
        line_search_iterations=7,
        solver_tolerance=1e-5,
        line_search_tolerance=1e-4,
        contacts_per_world=128,
        constraint_rows_per_world=512,
    )
    env = make(
        "PickCube-v1",
        physics_backend="newton.mj_warp",
        num_envs=2,
        control_mode="pd_joint_delta_pos",
        sim_config=cfg,
    )
    try:
        env.max_episode_steps = 150
        env.step(None)
        report = env.get_runtime_config()
        assert report["episode"]["seconds"] == 2.5
        assert report["requested"]["initial_max_episode_steps"] == 50
        target = report["single_action"]["joint_targets"]
        assert target["reference_joint"] == target["joint_names"][:7] + [None, None]
        assert target["high"][0] == pytest.approx(0.1)
        sim = report["simulation"]
        assert sim["collision_refresh_hz"] == 240
        assert sim["config"]["check_capacity"] is None
        assert sim["compiled"]["solver_tolerance_range"] == pytest.approx([1e-5] * 2)
        assert sim["compiled"]["line_search_tolerance_range"] == pytest.approx(
            [1e-4] * 2
        )
        assert sim["iteration_flags_since_compile"]["world_steps"] == 8
        for key, value in {
            "solver_iterations": 17,
            "line_search_iterations": 7,
            "rigid_contact_capacity_total": 256,
            "constraint_rows_per_world": 512,
            "integrator": "discrete",
            "capacity_check": True,
        }.items():
            assert sim["compiled"][key] == value
    finally:
        env.close()


@pytest.mark.parametrize("raw", ["", "true", " 1", "2"])
def test_invalid_capacity_setting_requires_an_explicit_choice(
    monkeypatch: pytest.MonkeyPatch, raw: str
) -> None:
    key = "MANISKILL_NEWTON_CHECK_CAPACITY"
    monkeypatch.setenv(key, raw)
    with pytest.raises(ValueError, match=f"{key} must be 0 or 1"):
        make("PickCube-v1", physics_backend="newton.mj_warp:cpu")
    # Explicit configuration wins, even on a host with a malformed variable.
    env = make(
        "PickCube-v1",
        physics_backend="newton.mj_warp:cpu",
        sim_config=NewtonSimConfig(check_capacity=True),
    )
    try:
        assert env.get_runtime_config()["simulation"]["compiled"]["capacity_check"]
    finally:
        env.close()


def test_iteration_summary_requires_an_active_monitor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = NewtonSimConfig(iteration_warnings="summary")
    monkeypatch.setenv("MANISKILL_NEWTON_CHECK_CAPACITY", "0")
    with pytest.raises(ValueError, match="check_capacity"):
        make("PickCube-v1", physics_backend="newton.mj_warp:cpu", sim_config=cfg)
    monkeypatch.setenv("MANISKILL_NEWTON_CHECK_CAPACITY", "1")
    env = make("PickCube-v1", physics_backend="newton.mj_warp:cpu", sim_config=cfg)
    try:
        env.step(None)
        sim = env.get_runtime_config()["simulation"]
        assert sim["compiled"]["capacity_check"]
        assert not any(sim["compiled"]["iteration_warning_prints"].values())
        assert sim["iteration_flags_since_compile"]["world_steps"] == 4
    finally:
        env.close()


def test_live_drive_settings_and_horizon() -> None:
    env = make(
        "PickCube-v1",
        num_envs=2,
        max_episode_steps=3,
        physics_backend="newton.mj_warp:cpu",
        control_mode="pd_joint_delta_pos",
    )
    try:
        assert env.agent is not None
        joint = env.agent.robot.find_joint_by_name("panda_joint1")
        joint.set_drive_properties(501.0, 17.0, 37.0, env_idx=[1])
        config = env.get_runtime_config()
        assert config["episode"]["seconds"] == pytest.approx(0.05)
        assert config["requested"]["max_episode_steps"] == 3
        assert config["task"]["success"]["goal_distance_le_m"] == 0.025
        drive = config["single_action"]["articulation_drives"][0]
        assert drive["joint"] == "panda_joint1"
        assert drive["world_0"]["force_limit"] == 100.0
        assert drive["overrides"]["1"]["force_limit"] == 37.0
        assert drive["overrides"]["1"]["damping"] == 17.0
        assert json.loads(json.dumps(config, allow_nan=False)) == config
        for i in range(3):
            np.testing.assert_array_equal(env.step(None)[3], [i == 2] * 2)
    finally:
        env.close()


@pytest.mark.parametrize("steps", [0, -1, True, 1.25])
def test_bad_episode_limit(steps: int) -> None:
    with pytest.raises(ValueError, match="max_episode_steps"):
        make("PickCube-v1", max_episode_steps=steps)


def test_reject_silent_solver_tolerance_clamp() -> None:
    with pytest.raises(
        ValueError, match="solver_tolerance=1e-09 but MuJoCo Warp compiled"
    ):
        make(
            "PickCube-v1",
            physics_backend="newton.mj_warp:cpu",
            sim_config=NewtonSimConfig(solver_tolerance=1e-9),
        )
