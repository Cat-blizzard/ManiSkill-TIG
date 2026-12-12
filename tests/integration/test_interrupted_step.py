"""An interrupted solve must never look like a committed observation."""

from typing import Any, cast
from unittest.mock import Mock

import numpy as np
import pytest
import warp as wp

from mani_skill.envs import make
from mani_skill.envs.tasks.pick_cube import PickCube
from mani_skill.vision.newton_source import NewtonSource


@pytest.mark.parametrize("solver", ["mj_warp", "steel"])
@pytest.mark.parametrize(
    "interrupt",
    ["manual", "odd", "even", pytest.param("graph", marks=pytest.mark.gpu_sim)],
)
def test_restore_after_incomplete_step(
    interrupt: str, solver: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    graph = interrupt == "graph"
    if graph and not wp.is_cuda_available():
        pytest.skip("CUDA required")
    device = "cuda:0" if graph else "cpu"
    env = make("PickCube-v1", physics_backend=f"newton.{solver}:{device}", num_envs=2)
    try:
        assert isinstance(env, PickCube)
        env.reset(seed=22)
        sim: Any = env.scene.physics_sim
        source = NewtonSource(env)
        saved = env.capture_episode()
        clock = env.get_observation_clock()
        input_buffer = sim.state
        expected = env.step(None)
        env.restore_episode(saved)
        launch = cast(Any, wp).capture_launch if graph else sim._integrate_tick
        advance = sim.physics_step if interrupt == "manual" else env.step_action

        def contact_force() -> None:
            env.scene.get_pairwise_contact_forces(env.cube, env.table)

        def fail() -> None:
            ticks = 0

            def inject(*args: Any, **kwargs: Any) -> None:
                nonlocal ticks
                launch(*args, **kwargs)
                if not graph:
                    contact_force()  # Probes can still read each finished tick.
                ticks += 1
                if ticks == (2 if interrupt == "even" else 1):
                    raise RuntimeError("injected after solve")

            with monkeypatch.context() as patch:
                if graph:
                    patch.setattr(wp, "capture_launch", inject)
                else:
                    patch.setattr(sim, "_integrate_tick", inject)
                with pytest.raises(RuntimeError, match="injected"):
                    advance()

        fail()
        assert sim.physics_steps == clock["physics_steps"]
        for read in (
            env.get_observation_clock,
            sim.get_geometry_sources,
            source.read,
            env.get_obs,
            env.get_info,
            env.evaluate,
            contact_force,
            env.capture_episode,
        ):
            with pytest.raises(RuntimeError, match="interrupted"):
                read()
        with monkeypatch.context() as patch:
            patch.setattr(sim, "_viewer", Mock())
            with pytest.raises(RuntimeError, match="interrupted"):
                env.render_human()
        for step in (sim.physics_step, sim.control_step):
            with pytest.raises(RuntimeError, match="interrupted"):
                step()
        with pytest.raises(RuntimeError, match="interrupted"):
            env.reset(env_idx=[1])
        env.restore_episode(saved)
        assert sim.state is input_buffer
        assert env.get_observation_clock() == clock
        assert source.read().time == clock["sim_time_seconds"]
        actual = env.step(None)
        for got, want in zip(actual[:4], expected[:4], strict=True):
            np.testing.assert_allclose(got, want, atol=2e-5, rtol=0)

        fail()
        env.reset(seed=22, reconfigure=True)
        assert env.get_observation_clock()["scene_generation"] == 2
        with pytest.raises(RuntimeError, match="closed|reconfigured"):
            source.read()
    finally:
        env.close()
