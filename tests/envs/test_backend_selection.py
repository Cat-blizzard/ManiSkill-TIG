"""Binding errors must fail before any physics or rendering resources are allocated."""

from typing import Any

import pytest

from mani_skill.envs import make
from mani_skill.sim.core.utils.backend import parse_sim_and_render_backend
from mani_skill.sim.newton.sim import NewtonSimConfig


@pytest.mark.parametrize(
    "backend",
    [
        "newton.nonexistent_backend:cpu",
        "newton.warp:cpu",
        "newton.mj_warp:cuad",
        "newton.mj_warp:cpu:0",
        "newton.mj_warp:cuda:1:bad",
        "newton.mj_warp:cuda:-1",
        "newton.mj_warp:cuda:",
        "newton.mj_warp:cuda:x",
        "newton.mj_warp:",
        "physx_cpu",
    ],
)
def test_invalid_physics_name(backend: str) -> None:
    with pytest.raises(ValueError, match="physics_backend.*newton.mj_warp"):
        make("PickCube-v1", physics_backend=backend)


def test_backend_pair() -> None:
    with pytest.warns(FutureWarning, match="legacy alias"):
        old = parse_sim_and_render_backend("newton.mujoco_warp:cpu", None)
    assert old == parse_sim_and_render_backend("newton.mj_warp", "newton.warp")
    assert old.physics_device_id == old.render_device_id == "cpu"
    cuda = parse_sim_and_render_backend("newton.mj_warp:cuda:2", None)
    assert cuda.render_device_id == "cuda:2"
    assert (
        parse_sim_and_render_backend(
            "newton.mj_warp:cuda", "newton.warp:cuda:0"
        ).physics_device_id
        == "cuda:0"
    )
    with pytest.raises(ValueError, match="same device"):
        make(
            "Empty-v1",
            physics_backend="newton.mj_warp:cpu",
            render_backend="newton.warp:cuda",
        )
    with pytest.raises(ValueError, match="render_backend.*newton.warp"):
        make("Empty-v1", render_backend="newton.fake")
    with pytest.raises(NotImplementedError, match="rgb_array"):
        make(
            "PickCube-v1", physics_backend="newton.mj_warp:cpu", render_mode="rgb_array"
        )


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("sim_freq", 240.0),
        ("control_freq", True),
        ("spacing", float("nan")),
        ("contacts_per_world", 0),
        ("contacts_per_world", -1),
        ("contacts_per_world", True),
        ("use_cuda_graph", 1),
        ("check_capacity", "False"),
        ("collide_every_substep", "false"),
        ("viewer_backend", "missing"),
        ("correct_static_surface_slip", True),
    ],
)
def test_invalid_sim_options(name: str, value: Any) -> None:
    with pytest.raises(ValueError):
        NewtonSimConfig(**{name: value})
