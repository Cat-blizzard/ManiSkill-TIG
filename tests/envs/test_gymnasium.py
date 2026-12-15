"""Run with the optional gymnasium dependency, independent of MS3."""

import numpy as np
import pytest

from mani_skill.envs import make

gym = pytest.importorskip("gymnasium", minversion="1.3.0")
pytestmark = pytest.mark.usefixtures("preserve_random_state")


def test_gymnasium_env_checker() -> None:
    from importlib import import_module

    checker = import_module("gymnasium.utils.env_checker")

    from mani_skill.envs.gymnasium import GymnasiumEnv

    raw = make(
        "PickCube-v1",
        physics_backend="newton.mj_warp:cpu",
        control_mode="pd_joint_delta_pos",
    )
    try:
        env = GymnasiumEnv(raw)
        assert isinstance(env, gym.Env)
        checker.check_env(env, skip_render_check=True)
    finally:
        raw.close()


def test_gymnasium_episode_boundary() -> None:
    from mani_skill.envs.gymnasium import GymnasiumEnv

    raw = make("PickCube-v1", physics_backend="newton.mj_warp:cpu", max_episode_steps=1)
    try:
        env = GymnasiumEnv(raw)
        with env:
            a = env.action_space.sample()
            with pytest.raises(gym.error.ResetNeeded):
                env.step(a)
            obs, info = env.reset(seed=55)
            assert env.observation_space.contains(obs)
            assert obs.shape == (42,)
            assert info["elapsed_steps"] == 0
            with pytest.raises(ValueError, match="unbatched"):
                env.step(a[None, :])
            _, reward, terminated, truncated, info = env.step(a)
            assert isinstance(reward, float)
            assert terminated is False and truncated is True
            assert info["elapsed_steps"] == 1
            with pytest.raises(gym.error.ResetNeeded):
                env.step(a)
            with pytest.raises(ValueError, match="indexed"):
                env.reset(options={"reset_mask": np.array([False])})
            assert np.array_equal(env.reset(seed=55)[0], obs)
    finally:
        raw.close()


def test_gymnasium_checks_action_before_casting_or_stepping() -> None:
    from mani_skill.envs.gymnasium import GymnasiumEnv

    raw = make(
        "PickCube-v1",
        physics_backend="newton.mj_warp:cpu",
        control_mode="pd_joint_delta_pos",
    )
    env = GymnasiumEnv(raw)
    with env:
        env.reset(seed=55)
        clock = raw.get_observation_clock()
        valid = np.zeros(8, dtype=np.float32)
        wrong_dtype = valid.astype(np.float64)
        for value in (wrong_dtype, valid + np.nan, valid + np.inf, valid + 2):
            assert not env.action_space.contains(value)
            with pytest.raises(ValueError, match="action_space"):
                env.step(value)
            assert raw.get_observation_clock() == clock
        assert env.action_space.contains(valid)
        assert env.step(valid)[4]["elapsed_steps"] == 1


def test_gymnasium_no_silent_batch_squeeze() -> None:
    from mani_skill.envs.gymnasium import GymnasiumEnv

    raw = make("PickCube-v1", physics_backend="newton.mj_warp:cpu", num_envs=2)
    try:
        with pytest.raises(ValueError, match="one episodic world"):
            GymnasiumEnv(raw)
    finally:
        raw.close()
