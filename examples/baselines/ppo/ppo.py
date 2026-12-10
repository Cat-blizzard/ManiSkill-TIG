"""Train state PPO through the public PickCube-v1 interface.

Requires PyTorch on the selected device and ManiSkill with the Newton backend.
The actor-critic and clipped objective follow the ManiSkill 3 state PPO example.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TextIO, cast

import numpy as np
import torch
import torch.nn as nn
from numpy.typing import NDArray
from torch import Tensor

from mani_skill import __version__

if TYPE_CHECKING:
    from mani_skill.envs import BaseEnv

FloatArray = NDArray[np.float32]


@dataclass(frozen=True)
class Args:
    output_dir: Path
    """New directory for run configuration, metrics, and policy checkpoint."""
    device: Literal["cpu", "cuda"] = "cuda"
    num_envs: int = 16
    rollout_steps: int = 64
    updates: int = 2
    seed: int = 7
    learning_rate: float = 3e-4
    update_epochs: int = 4
    num_minibatches: int = 4
    gamma: float = 0.8
    gae_lambda: float = 0.9


def _linear(in_size: int, out_size: int, gain: float = 2**0.5) -> nn.Linear:
    layer = nn.Linear(in_size, out_size)
    nn.init.orthogonal_(layer.weight, gain)  # pyright: ignore[reportUnknownMemberType, reportArgumentType]
    nn.init.zeros_(layer.bias)
    return layer


def _mlp(in_size: int, out_size: int, output_gain: float) -> nn.Sequential:
    return nn.Sequential(
        _linear(in_size, 256),
        nn.Tanh(),
        _linear(256, 256),
        nn.Tanh(),
        _linear(256, 256),
        nn.Tanh(),
        _linear(256, out_size, output_gain),
    )


class ActorCritic(nn.Module):
    def __init__(self, obs_size: int, action_size: int):
        super().__init__()  # pyright: ignore[reportUnknownMemberType]
        self.actor_mean = _mlp(obs_size, action_size, 0.01 * 2**0.5)
        self.actor_logstd = nn.Parameter(torch.full((action_size,), -0.5))
        self.critic = _mlp(obs_size, 1, 1.0)

    def value(self, obs: Tensor) -> Tensor:
        return cast(Tensor, self.critic(obs)).squeeze(-1)

    def policy(
        self, obs: Tensor, latent: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        mean = cast(Tensor, self.actor_mean(obs))
        distribution = torch.distributions.Normal(mean, self.actor_logstd.exp())
        if latent is None:
            latent = distribution.sample()
        return latent, cast(Tensor, distribution.log_prob(latent)).sum(-1)


def _observation(value: object, shape: tuple[int, ...]) -> FloatArray:
    array = np.asarray(value, dtype=np.float32)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"expected a finite state observation with shape {shape}")
    return array


def _advantages(
    rewards: Tensor,
    values: Tensor,
    final_values: Tensor,
    terminated: Tensor,
    truncated: Tensor,
    gamma: float,
    gae_lambda: float,
) -> Tensor:
    """Bootstrap from the observation before reset, and stop traces at every reset."""
    deltas = rewards + gamma * final_values * ~terminated - values
    continues = ~(terminated | truncated)
    advantages = torch.empty_like(rewards)
    next_advantage = torch.zeros_like(rewards[0])
    for step in reversed(range(len(rewards))):
        next_advantage = (
            deltas[step] + gamma * gae_lambda * continues[step] * next_advantage
        )
        advantages[step] = next_advantage
    return advantages


def train(args: Args) -> None:
    from mani_skill.envs import make

    if min(args.num_envs, args.rollout_steps, args.updates, args.update_epochs) < 1:
        raise ValueError(
            "environment, rollout, update, and epoch counts must be positive"
        )
    batch_size = args.num_envs * args.rollout_steps
    if args.num_minibatches < 1 or batch_size % args.num_minibatches:
        raise ValueError("num_minibatches must divide num_envs * rollout_steps")
    if args.learning_rate <= 0 or not (
        0 <= args.gamma <= 1 and 0 <= args.gae_lambda <= 1
    ):
        raise ValueError("use a positive learning rate and gamma/GAE lambda in [0, 1]")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("PyTorch cannot see a CUDA device")
    device = torch.device(args.device)
    torch.manual_seed(args.seed)  # pyright: ignore[reportUnknownMemberType]

    args.output_dir.mkdir(parents=True)
    config = {
        **asdict(args),
        "env_id": "PickCube-v1",
        "obs_mode": "state",
        "reward_mode": "normalized_dense",
        "physics_backend": f"newton.mj_warp:{args.device}",
        "render_backend": f"newton.warp:{args.device}",
        "torch": str(torch.__version__),
        "maniskill": __version__,
        "numpy": np.__version__,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "torch_device": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else "cpu",
    }
    env = make(
        "PickCube-v1",
        obs_mode="state",
        reward_mode="normalized_dense",
        num_envs=args.num_envs,
        physics_backend=f"newton.mj_warp:{args.device}",
        render_backend=f"newton.warp:{args.device}",
    )
    try:
        config.update(
            observation_shape=env.observation_space.shape,
            action_shape=env.action_space.shape,
            max_episode_steps=env.max_episode_steps,
        )
        (args.output_dir / "config.json").write_text(
            json.dumps(config, indent=2, default=str) + "\n", encoding="utf-8"
        )
        with (args.output_dir / "metrics.jsonl").open("w", encoding="utf-8") as metrics:
            _train_loop(env, args, device, metrics)
    finally:
        env.close()


def _train_loop(
    env: BaseEnv, args: Args, device: torch.device, metrics: TextIO
) -> None:
    obs_space = env.single_observation_space
    action_space = env.single_action_space
    if len(obs_space.shape) != 1 or len(action_space.shape) != 1:
        raise ValueError("state PPO requires flat observation and action spaces")
    low = torch.as_tensor(action_space.low, device=device, dtype=torch.float32)
    high = torch.as_tensor(action_space.high, device=device, dtype=torch.float32)
    if not bool((torch.isfinite(low) & torch.isfinite(high) & (low < high)).all()):
        raise ValueError("state PPO requires finite, nonempty action intervals")
    n = args.num_envs
    obs_size, action_size = obs_space.shape[0], action_space.shape[0]
    obs_shape = (n, obs_size)
    agent = ActorCritic(obs_size, action_size).to(device)
    optimizer = torch.optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5)
    first_params = torch.nn.utils.parameters_to_vector(
        agent.actor_mean.parameters()
    ).detach()
    shape = (args.rollout_steps, n)
    states = torch.empty((*shape, obs_size), device=device)
    latents = torch.empty((*shape, action_size), device=device)
    old_logprobs = torch.empty(shape, device=device)
    rewards = torch.empty(shape, device=device)
    values = torch.empty(shape, device=device)
    final_values = torch.empty(shape, device=device)
    terminated = torch.empty(shape, device=device, dtype=torch.bool)
    truncated = torch.empty(shape, device=device, dtype=torch.bool)
    elapsed_rewards = np.zeros(n)
    elapsed_steps = np.zeros(n, dtype=np.int64)
    optimizer_steps = 0
    start = time.perf_counter()
    initial_obs, _ = env.reset(seed=args.seed)
    obs = _observation(initial_obs, obs_shape)

    for update in range(1, args.updates + 1):
        episode_returns: list[float] = []
        episode_lengths: list[int] = []
        successes = reset_calls = partial_reset_calls = 0
        with torch.no_grad():
            for step in range(args.rollout_steps):
                x = torch.as_tensor(obs, device=device)
                latent, logprob = agent.policy(x)
                states[step], latents[step], old_logprobs[step] = x, latent, logprob
                values[step] = agent.value(x)
                # PPO ratios in latent space also apply to the fixed tanh/affine transform.
                action = torch.lerp(low, high, 0.5 * (latent.tanh() + 1))
                obs_raw, reward_raw, term_raw, trunc_raw, info = env.step(
                    action.cpu().numpy()
                )
                obs = _observation(obs_raw, obs_shape)
                reward = np.asarray(reward_raw, dtype=np.float32)
                term = np.asarray(term_raw, dtype=np.bool_)
                trunc = np.asarray(trunc_raw, dtype=np.bool_)
                if any(x.shape != (n,) for x in (reward, term, trunc)):
                    raise ValueError(
                        "environment must return batched reward and done vectors"
                    )
                if not np.isfinite(reward).all():
                    raise ValueError("environment returned non-finite rewards")
                rewards[step] = torch.as_tensor(reward, device=device)
                terminated[step] = torch.as_tensor(term, device=device)
                truncated[step] = torch.as_tensor(trunc, device=device)
                final_values[step] = agent.value(torch.as_tensor(obs, device=device))
                elapsed_rewards += reward
                elapsed_steps += 1
                done = term | trunc
                ids = np.flatnonzero(done)
                if ids.size:
                    success = np.asarray(info["success"], dtype=np.bool_)
                    successes += int(success[ids].sum())
                    episode_returns.extend(elapsed_rewards[ids].tolist())
                    episode_lengths.extend(elapsed_steps[ids].tolist())
                    elapsed_rewards[ids] = 0
                    elapsed_steps[ids] = 0
                    untouched = obs[~done]
                    new_obs, _ = env.reset(options={"env_idx": ids.tolist()})
                    obs = _observation(new_obs, obs_shape)
                    if not np.array_equal(obs[~done], untouched):
                        raise RuntimeError(
                            "reset modified the state of an unfinished environment"
                        )
                    reset_calls += 1
                    partial_reset_calls += int(ids.size < n)

            advantages = _advantages(
                rewards,
                values,
                final_values,
                terminated,
                truncated,
                args.gamma,
                args.gae_lambda,
            )
            returns = (advantages + values).flatten()
            advantages = advantages.flatten()
            advantages = (advantages - advantages.mean()) / (
                advantages.std(unbiased=False) + 1e-8
            )
        x_flat, actions_flat = states.flatten(0, 1), latents.flatten(0, 1)
        old_flat = old_logprobs.flatten()
        minibatch_size = len(x_flat) // args.num_minibatches
        losses = torch.zeros(2, device=device)
        for _ in range(args.update_epochs):
            permutation = torch.randperm(len(x_flat), device=device)
            for offset in range(0, len(x_flat), minibatch_size):
                ids = permutation[offset : offset + minibatch_size]
                _, new_logprob = agent.policy(x_flat[ids], actions_flat[ids])
                ratio = (new_logprob - old_flat[ids]).exp()
                adv = advantages[ids]
                policy_loss = -torch.minimum(
                    ratio * adv, ratio.clamp(0.8, 1.2) * adv
                ).mean()
                value_loss = (
                    0.5 * (agent.value(x_flat[ids]) - returns[ids]).square().mean()
                )
                optimizer.zero_grad(set_to_none=True)
                (policy_loss + 0.5 * value_loss).backward()  # pyright: ignore[reportUnknownMemberType]
                nn.utils.clip_grad_norm_(
                    agent.parameters(), 0.5, error_if_nonfinite=True
                )
                optimizer.step()  # pyright: ignore[reportUnknownMemberType]
                losses += torch.stack((policy_loss.detach(), value_loss.detach()))
                optimizer_steps += 1

        mean_losses = losses / (args.update_epochs * args.num_minibatches)
        steps = update * n * args.rollout_steps
        params = torch.nn.utils.parameters_to_vector(
            agent.actor_mean.parameters()
        ).detach()
        record = {
            "update": update,
            "environment_steps": steps,
            "optimizer_steps": optimizer_steps,
            "completed_episodes": len(episode_returns),
            "terminated": int(terminated.sum().item()),
            "truncated": int(truncated.sum().item()),
            "time_limit_bootstraps": int((truncated & ~terminated).sum().item()),
            "reset_calls": reset_calls,
            "partial_reset_calls": partial_reset_calls,
            "success_rate": successes / len(episode_returns)
            if episode_returns
            else None,
            "episode_return_mean": float(np.mean(episode_returns))
            if episode_returns
            else None,
            "episode_length_mean": float(np.mean(episode_lengths))
            if episode_lengths
            else None,
            "reward_mean": rewards.mean().item(),
            "policy_loss": mean_losses[0].item(),
            "value_loss": mean_losses[1].item(),
            "actor_parameter_delta_l2": (params - first_params)
            .square()
            .sum()
            .sqrt()
            .item(),
            "elapsed_seconds": time.perf_counter() - start,
        }
        line = json.dumps(record, allow_nan=False)
        print(line, flush=True)
        metrics.write(line + "\n")
        metrics.flush()

    torch.save(
        {
            "model_state_dict": agent.state_dict(),
            "observation_size": obs_size,
            "action_size": action_size,
            "action_low": low.cpu(),
            "action_high": high.cpu(),
            "environment_steps": args.updates * n * args.rollout_steps,
            "optimizer_steps": optimizer_steps,
        },
        args.output_dir / "policy.pt",
    )


if __name__ == "__main__":
    import tyro

    train(tyro.cli(Args))
