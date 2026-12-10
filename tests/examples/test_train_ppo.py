import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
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


def test_held_out_eval_counts_first_episodes_without_changing_training(
    tmp_path, monkeypatch
):
    torch = pytest.importorskip("torch")
    from examples.baselines.ppo import ppo

    # A small policy exercises the actual PPO loop without spending time on matrix initialization.
    monkeypatch.setattr(ppo, "_mlp", ppo._linear)

    class Env:
        max_episode_steps = 2
        single_observation_space = SimpleNamespace(shape=(1,))
        single_action_space = SimpleNamespace(
            shape=(1,),
            low=np.array([-2], dtype=np.float32),
            high=np.array([3], dtype=np.float32),
        )

        def __init__(self, n):
            self.elapsed = np.zeros(n, dtype=np.int64)
            self.actions = []
            self.seeds = []
            self.closed = False
            torch.rand(8)

        def reset(self, *, seed=None, options=None):
            if seed is not None:
                self.seeds.append(seed)
                # Mirror a backend that seeds Torch's process-wide generator on reset.
                torch.manual_seed(seed)
            ids = slice(None) if options is None else options["env_idx"]
            self.elapsed[ids] = 0
            return self.elapsed[:, None].astype(np.float32), {}

        def step(self, action):
            self.actions.append(action.copy())
            self.elapsed += 1
            if self.elapsed.size == 3:
                term = np.array([True, True, False]) & (self.elapsed == 1)
                # World 1 failed before this synthetic success and must stay failed.
                success = self.elapsed == [1, 2, 2]
                grasped = self.elapsed == [1, 2, -1]
            else:
                term = np.array([True, False]) & (self.elapsed == 1)
                success = term
                grasped = term
            return (
                self.elapsed[:, None].astype(np.float32),
                action[:, 0],
                term,
                self.elapsed >= self.max_episode_steps,
                {"success": success, "is_grasped": grasped},
            )

        def close(self):
            self.closed = True

    envs = []

    def create_env(args, num_envs):
        env = Env(num_envs)
        envs.append(env)
        return env

    args = ppo.Args(
        output_dir=tmp_path / "eval",
        device="cpu",
        num_envs=2,
        rollout_steps=2,
        updates=3,
        update_epochs=1,
        num_minibatches=1,
        eval_num_envs=3,
        eval_every=2,
        eval_seed=100,
        success_threshold=0.5,
        checkpoint_every=1,
    )
    ppo.train(args, env_factory=create_env)
    baseline = replace(
        args, output_dir=tmp_path / "baseline", eval_num_envs=0, checkpoint_every=0
    )
    ppo.train(baseline, env_factory=create_env)

    train_env, eval_env, baseline_env = envs
    assert all(env.closed for env in envs)
    np.testing.assert_array_equal(train_env.actions, baseline_env.actions)
    assert train_env.seeds == baseline_env.seeds == [args.seed]
    assert eval_env.seeds == [args.eval_seed] * 3

    eval_log = args.output_dir / "eval_metrics.jsonl"
    records = [json.loads(line) for line in eval_log.read_text().splitlines()]
    assert [record["update"] for record in records] == [0, 2, 3]
    assert [record["environment_steps"] for record in records] == [0, 8, 12]
    for i, record in enumerate(records):
        assert record["successes"] == 2
        assert record["episodes"] == 3
        assert record["success_rate"] == pytest.approx(2 / 3)
        assert record["grasped_episodes"] == 1
        first, second = eval_env.actions[2 * i : 2 * i + 2]
        assert record["mean_episode_return"] == pytest.approx(
            (first.sum(dtype=np.float64) + second[2, 0]) / 3
        )
        assert record["transitions_to_threshold"] == 0
    config = json.loads((args.output_dir / "config.json").read_text())
    assert config["action_low"] == [-2]
    assert config["action_high"] == [3]
    checkpoints = args.output_dir / "checkpoints"
    assert sorted(path.name for path in checkpoints.iterdir()) == [
        "update_000001.pt",
        "update_000002.pt",
    ]
    assert torch.load(checkpoints / "update_000002.pt")["environment_steps"] == 8
    assert torch.load(args.output_dir / "policy.pt")["environment_steps"] == 12
    assert not (baseline.output_dir / "eval_metrics.jsonl").exists()
    assert not (baseline.output_dir / "checkpoints").exists()
