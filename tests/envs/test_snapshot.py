"""Episode replay must restore controls, contacts and sampling, not just poses."""

import numpy as np
import pytest
import warp as wp

from mani_skill.envs.tasks.pick_cube import PickCube
from mani_skill.sim.newton.sim import NewtonSimConfig


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu_sim)]
)
def test_snapshot_restores_next_step_and_partial_reset(device: str) -> None:
    if device.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    env = PickCube(
        num_envs=2,
        physics_backend=f"newton.mj_warp:{device}",
        control_mode="pd_joint_delta_pos",
        sim_config=NewtonSimConfig(integrator="discrete", collide_every_substep=True),
    )
    try:
        sim = env.scene.physics_sim
        env.reset(seed=127)
        action = np.full((2, 8), 0.05, dtype=np.float32)
        for _ in range(3):
            env.step(action)
        time = sim.sim_time
        forces = sim.get_pairwise_contact_forces(env.cube, env.table).copy()
        assert np.all(forces[:, 2] > 0)
        before = env.capture_episode()
        expected = env.step(None)
        expected_draw, _ = env.reset(env_idx=[1])
        env.step(-action)
        env.reset(seed=994)
        for _ in range(2):
            env.restore_episode(before)
            assert sim.sim_time == time
            np.testing.assert_array_equal(env.elapsed_steps, [3, 3])
            np.testing.assert_allclose(
                sim.get_pairwise_contact_forces(env.cube, env.table), forces, atol=1e-6
            )
            actual = env.step(None)
            for a, b in zip(actual[:4], expected[:4], strict=True):
                np.testing.assert_allclose(a, b, atol=2e-5)
            for key, value in expected[4].items():
                np.testing.assert_array_equal(actual[4][key], value)
            draw, _ = env.reset(env_idx=[1])
            np.testing.assert_allclose(draw, expected_draw, atol=2e-5)
        env.reset(reconfigure=True)
        with pytest.raises(ValueError, match="original"):
            env.restore_episode(before)
    finally:
        env.close()
