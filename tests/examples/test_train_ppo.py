import pytest


def test_gae_bootstraps_timeouts_without_carrying_the_reset_episode_reward():
    torch = pytest.importorskip("torch")
    from examples.baselines.ppo.ppo import _advantages

    # At step zero the first world terminates, the second times out, and the
    # third continues. The first two observations are those seen before reset.
    rewards = torch.tensor([[1.0, 1.0, 1.0], [10.0, 10.0, 10.0]])
    values = torch.zeros_like(rewards)
    final_values = torch.tensor([[4.0, 4.0, 0.0], [0.0, 0.0, 0.0]])
    terminated = torch.tensor([[True, False, False], [True, True, True]])
    truncated = torch.tensor([[False, True, False], [False, False, False]])
    advantage = _advantages(
        rewards, values, final_values, terminated, truncated, gamma=0.5, gae_lambda=1.0
    )

    torch.testing.assert_close(
        advantage, torch.tensor([[1.0, 3.0, 6.0], [10.0, 10.0, 10.0]])
    )
