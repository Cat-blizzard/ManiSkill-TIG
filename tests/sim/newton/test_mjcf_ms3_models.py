# ManiSkill 3's hopper and humanoid, read by MS4's MJCF loader, simulate for one second
# on a ground plane without NaNs: the hopper's torso is a multi-axis joint (two slides
# and a hinge), the humanoid has multi-axis joints and feet split into intermediate links.

from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from mani_skill.envs.scene import ManiSkillScene
from mani_skill.sim.newton.sim import NewtonSim, NewtonSimConfig

ASSETS = Path(__file__).resolve().parents[2] / "assets" / "mjcf" / "ms3"
MODELS = ["hopper_mujoco", "humanoid"]


def _simulate(
    model: str, num_envs: int, device: str
) -> dict[str, np.ndarray[Any, Any]]:
    sim = NewtonSim(
        num_envs=num_envs, cfg=NewtonSimConfig(spacing=4.0), physics_device=device
    )
    scene = ManiSkillScene(physics_sim=sim, render_sim=sim)
    ground = scene.create_actor_builder()
    ground.add_plane_collision()
    ground.build_static("ground")
    articulation = scene.create_mjcf_loader().load(str(ASSETS / f"{model}.xml"))
    sim.compile_physical_scene()
    start = cast(np.ndarray[Any, Any], articulation.qpos.numpy()).copy()
    for _ in range(sim.cfg.control_freq):
        sim.control_step()
    out = {
        "start": start,
        "qpos": cast(np.ndarray[Any, Any], articulation.qpos.numpy()),
        "qvel": cast(np.ndarray[Any, Any], articulation.qvel.numpy()),
    }
    sim.close()
    return out


def _check(state: dict[str, np.ndarray[Any, Any]]) -> None:
    assert np.isfinite(state["qpos"]).all()
    assert np.isfinite(state["qvel"]).all()
    # One second under gravity moves the model.
    assert np.abs(state["qpos"] - state["start"]).max() > 1e-3


@pytest.mark.parametrize("model", MODELS)
def test_ms3_model_simulates_one_second_on_the_cpu(model: str) -> None:
    _check(_simulate(model, num_envs=1, device="cpu"))


@pytest.mark.gpu_sim
@pytest.mark.parametrize("model", MODELS)
def test_ms3_model_simulates_one_second_on_the_gpu(model: str) -> None:
    _check(_simulate(model, num_envs=4, device="cuda"))
