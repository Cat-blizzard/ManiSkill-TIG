# Verifies that PickCube-v1 simulates its cube on the default Newton backends.

from typing import Any, cast

import numpy as np
import pytest
import warp as wp

from mani_skill.envs.make import make
from mani_skill.envs.tasks.pick_cube import PickCube
from mani_skill.sim.core import Pose
from mani_skill.sim.core.base_sim import BaseSimConfig
from mani_skill.sim.newton.sim import NewtonSimConfig

pytestmark = pytest.mark.gpu_sim


def _cube_heights(env: PickCube) -> np.ndarray:
    """Return the cube height of every parallel environment."""
    return env.cube.pose.numpy()[:, 2]


def test_make_accepts_a_complete_simulation_config() -> None:
    cfg = NewtonSimConfig(
        sim_freq=120,
        control_freq=60,
        collide_every_substep=True,
        solver_iterations=60,
        line_search_iterations=20,
    )
    env = make("PickCube-v1", sim_config=cfg)
    try:
        assert env.sim_config is cfg
        assert env.scene.physics_sim.cfg is cfg
        opt = cast(Any, env.scene.physics_sim)._solver.mj_model.opt
        assert (opt.iterations, opt.ls_iterations) == (60, 20)
        env.step(None)
        assert env.scene.physics_sim.sim_time == pytest.approx(1 / 60)
    finally:
        env.close()


def test_base_sim_config_inherits_newton_backend_defaults() -> None:
    base = BaseSimConfig(sim_freq=120, control_freq=40, spacing=3.5)
    env = make("PickCube-v1", sim_config=base)
    try:
        resolved = env.scene.physics_sim.cfg
        assert isinstance(resolved, NewtonSimConfig)
        assert (resolved.sim_freq, resolved.control_freq, resolved.spacing) == (
            120,
            40,
            3.5,
        )
        assert resolved.viewer_backend == NewtonSimConfig.viewer_backend
    finally:
        env.close()


@pytest.fixture(autouse=True)
def _require_cuda() -> None:
    """Skip when no CUDA device is visible, since the default backends run on CUDA."""
    if not wp.is_cuda_available():
        pytest.skip("CUDA is not available")


def test_pick_cube_rests_on_table_in_every_env() -> None:
    env = make("PickCube-v1", obs_mode="none", num_envs=4)
    assert isinstance(env, PickCube)
    np.testing.assert_allclose(_cube_heights(env), env.cube_half_size, atol=1e-6)
    for _ in range(60):
        env.step(None)
    np.testing.assert_allclose(_cube_heights(env), env.cube_half_size, atol=2e-3)
    env.scene.close()


def test_pick_cube_dropped_cube_falls_and_settles_in_every_env() -> None:
    env = make("PickCube-v1", obs_mode="none", num_envs=4)
    assert isinstance(env, PickCube)
    # This point is over the table and outside the default Panda's reach.
    env.cube.pose = Pose((0.35, 0.30, 0.30))
    env.step(None)
    after_one_step = _cube_heights(env)
    # A real free fall: lower than the start, far above the table after 1/60 s.
    assert np.all((after_one_step > 0.25) & (after_one_step < 0.30))
    for _ in range(90):
        env.step(None)
    np.testing.assert_allclose(_cube_heights(env), env.cube_half_size, atol=2e-3)
    env.scene.close()


def test_pick_cube_env_poses_are_local_to_each_env() -> None:
    env = make("PickCube-v1", obs_mode="none", num_envs=3)
    assert isinstance(env, PickCube)
    z = env.cube_half_size
    positions = [[0.1, 0.0, z], [0.0, 0.1, z], [-0.1, 0.0, z]]
    env.cube.pose = Pose(positions)
    for _ in range(30):
        env.step(None)
    np.testing.assert_allclose(
        env.cube.pose.numpy()[:, :3],
        positions,
        atol=2e-3,
    )
    env.scene.close()
