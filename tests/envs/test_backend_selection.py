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


@pytest.mark.parametrize(
    ("backend", "other", "solver_name"),
    [
        ("newton.mj_warp:cpu", "newton.steel:cpu", "SolverMuJoCo"),
        ("newton.steel:cpu", "newton.mj_warp:cpu", "SolverSteel"),
    ],
)
def test_rebuild_keeps_bound_backend_clock_and_solver(
    backend: str, other: str, solver_name: str
) -> None:
    from mani_skill.sim.core.base_sim import BaseSimConfig
    from mani_skill.sim.newton.steel import SteelSimConfig

    request = BaseSimConfig(sim_freq=100, control_freq=20)
    env = make("PickCube-v1", physics_backend=backend, sim_config=request)
    try:
        original = env.scene.physics_sim
        bound = env.sim_config
        assert bound is original.cfg
        assert isinstance(
            bound, SteelSimConfig if "steel" in backend else NewtonSimConfig
        )
        # A frozen dataclass alone does not prevent replacing the whole object.
        other_cfg = SteelSimConfig() if "steel" in other else NewtonSimConfig()
        for owner, key, value in (
            (env, "backend", parse_sim_and_render_backend(other, None)),
            (env, "sim_config", other_cfg),
            (original, "cfg", BaseSimConfig()),
            (original, "timestep", 0.5),
        ):
            with pytest.raises(AttributeError, match=key):
                setattr(owner, key, value)

        for rebuild in (False, True):
            if rebuild:
                env.reset(reconfigure=True)
                assert env.scene.physics_sim is not original
            sim = env.scene.physics_sim
            assert env.sim_config is sim.cfg is bound
            assert env.scene.render_sim is sim
            env.step(None)
            runtime = env.get_runtime_config()
            readback = runtime["simulation"]
            assert runtime["backend"]["physics_backend"] == backend.split(":")[0]
            assert readback["compiled"]["solver_implementation"] == solver_name
            assert readback["physics_steps_per_control"] == 5
            assert readback["physics_dt_seconds"] == pytest.approx(1 / 100)
            assert sim.sim_time == pytest.approx(1 / 20)
            assert runtime["episode"]["seconds"] == pytest.approx(2.5)
            assert runtime["requested"]["sim_config"] == {
                "spacing": 2.0,
                "sim_freq": 100,
                "control_freq": 20,
            }
    finally:
        env.close()
