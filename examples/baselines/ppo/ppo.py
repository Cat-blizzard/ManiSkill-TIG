"""Train state PPO through the public PickCube-v1 interface.

Requires PyTorch on the selected device and ManiSkill with the Newton backend.
The actor-critic and clipped objective follow the ManiSkill 3 state PPO example.
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from collections.abc import Callable, Generator, Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal, Protocol, TextIO, cast

import numpy as np
import torch
import torch.nn as nn
from numpy.typing import NDArray
from torch import Tensor

FloatArray = NDArray[np.float32]
BootstrapMode = Literal["timeout_only", "ms3_final_value", "absorbing_success"]


class ObservationSpace(Protocol):
    @property
    def shape(self) -> tuple[int, ...]: ...


class ActionSpace(ObservationSpace, Protocol):
    @property
    def low(self) -> FloatArray: ...

    @property
    def high(self) -> FloatArray: ...


class TrainingEnv(Protocol):
    @property
    def single_observation_space(self) -> ObservationSpace: ...

    @property
    def single_action_space(self) -> ActionSpace: ...

    @property
    def max_episode_steps(self) -> int | None: ...

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, list[int]] | None = None,
    ) -> tuple[object, object]: ...

    def step(
        self, action: FloatArray
    ) -> tuple[object, object, object, object, Mapping[str, object]]: ...

    def close(self) -> None: ...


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
    target_kl: float | None = None
    """If set, skip the rest of an update when the estimated minibatch KL exceeds this value."""
    update_epochs: int = 4
    num_minibatches: int = 4
    gamma: float = 0.8
    gae_lambda: float = 0.9
    bootstrap_mode: BootstrapMode = "timeout_only"
    """Experimental alternatives continue with a learned final value or an absorbing
    success worth one normalized reward per tick. Both change the training objective."""
    control_mode: Literal["pd_joint_pos", "pd_joint_delta_pos"] = "pd_joint_pos"
    sim_freq: int = 240
    control_freq: int = 60
    eval_num_envs: int = 0
    """Number of held-out worlds. Zero disables evaluation."""
    eval_every: int = 1
    """Updates between evaluations, with additional initial and final evaluations."""
    eval_seed: int = 10000
    success_threshold: float = 0.8
    checkpoint_every: int = 0
    """Updates between additional policy snapshots. Zero writes only policy.pt."""
    max_episode_steps: int | None = None
    """Override the task time limit in control steps for this run."""
    solver: Literal["mj_warp", "steel"] | None = None
    """Newton solver. Omit to keep MuJoCo Warp or use a separate PhysX adapter."""
    steel_rows: int | None = None
    """Override Steel's articulated constraint row capacity per world."""
    steel_deterministic_solve: bool = False
    """Request sorted contacts and run-to-run row ordering for Steel."""
    integrator: str | None = None
    """Newton integrator. None uses the standard task configuration."""
    collide_every_substep: bool = False
    """Refresh contacts at the physics frequency in Newton (experimental)."""
    iteration_warnings: Literal["backend", "summary"] | None = None
    """MJWarp only. Summary collects device counters with capacity checking on."""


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

    def mean_action(self, obs: Tensor) -> Tensor:
        return cast(Tensor, self.actor_mean(obs))

    def policy(
        self, obs: Tensor, latent: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        mean = self.mean_action(obs)
        distribution = torch.distributions.Normal(mean, self.actor_logstd.exp())
        if latent is None:
            latent = distribution.sample()
        return latent, cast(Tensor, distribution.log_prob(latent)).sum(-1)


def _observation(value: object, shape: tuple[int, ...]) -> FloatArray:
    array = np.asarray(value, dtype=np.float32)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"expected a finite state observation with shape {shape}")
    return array


def _squash_action(latent: Tensor, low: Tensor, high: Tensor) -> Tensor:
    return torch.lerp(low, high, 0.5 * (latent.tanh() + 1))


def _advantages(
    rewards: Tensor,
    values: Tensor,
    final_values: Tensor,
    terminated: Tensor,
    truncated: Tensor,
    gamma: float,
    gae_lambda: float,
    bootstrap_mode: BootstrapMode = "timeout_only",
    success: Tensor | None = None,
) -> Tensor:
    """Bootstrap from the observation before reset, and stop traces at every reset."""
    # Timeouts use the actual pre-reset state. The MS3 branch also
    # bootstraps on true terminal states, including a timeout overlap.
    if bootstrap_mode == "timeout_only":
        bootstrap = final_values * ~terminated
    elif bootstrap_mode == "ms3_final_value":
        bootstrap = final_values
    elif bootstrap_mode == "absorbing_success":
        if not 0 <= gamma < 1:
            raise ValueError("absorbing_success requires 0 <= gamma < 1")
        if (
            success is None
            or success.shape != terminated.shape
            or success.dtype != torch.bool
        ):
            raise ValueError(
                "absorbing_success requires a boolean success mask matching terminated"
            )
        # PickCube-v1 gives 1 for success. Continue it analytically, without
        # consuming a reset transition or reading the critic at a terminal.
        bootstrap = torch.where(
            terminated, success.to(rewards.dtype) / (1 - gamma), final_values
        )
    else:
        raise ValueError("unknown bootstrap mode")
    deltas = rewards + gamma * bootstrap - values
    continues = ~(terminated | truncated)
    advantages = torch.empty_like(rewards)
    next_advantage = torch.zeros_like(rewards[0])
    for step in reversed(range(len(rewards))):
        next_advantage = (
            deltas[step] + gamma * gae_lambda * continues[step] * next_advantage
        )
        advantages[step] = next_advantage
    return advantages


def train(
    args: Args,
    *,
    env_factory: Callable[[Args, int], TrainingEnv] | None = None,
    eval_env_factory: Callable[[Args, int], TrainingEnv] | None = None,
    metadata: Mapping[str, object] | None = None,
) -> None:
    if eval_env_factory is not None and env_factory is None:
        raise ValueError("a custom evaluation factory requires a training factory")
    if args.solver not in (None, "mj_warp", "steel"):
        raise ValueError("unsupported Newton solver")
    if args.solver == "steel" and args.integrator is not None:
        raise ValueError("Steel uses a fixed integration scheme. Omit --integrator.")
    if args.iteration_warnings is not None and (
        args.solver == "steel" or env_factory is not None
    ):
        raise ValueError("--iteration-warnings is specific to MuJoCo Warp")
    if args.solver != "steel" and (
        args.steel_rows is not None or args.steel_deterministic_solve
    ):
        raise ValueError("Steel options require --solver steel")
    if args.steel_rows is not None and (
        type(args.steel_rows) is not int or args.steel_rows < 1
    ):
        raise ValueError("steel_rows must be a positive integer")
    if args.target_kl is not None and not 0 < args.target_kl < math.inf:
        raise ValueError("target_kl must be positive and finite")
    if min(args.num_envs, args.rollout_steps, args.updates, args.update_epochs) < 1:
        raise ValueError(
            "environment, rollout, update, and epoch counts must be positive"
        )
    batch_size = args.num_envs * args.rollout_steps
    if args.num_minibatches < 1 or batch_size % args.num_minibatches:
        raise ValueError("num_minibatches must divide num_envs * rollout_steps")
    if not (0 < args.learning_rate < math.inf) or not (
        0 <= args.gamma <= 1 and 0 <= args.gae_lambda <= 1
    ):
        raise ValueError("use a positive learning rate and gamma/GAE lambda in [0, 1]")
    if args.bootstrap_mode == "absorbing_success" and args.gamma >= 1:
        raise ValueError("absorbing_success requires 0 <= gamma < 1")
    if min(args.sim_freq, args.control_freq) <= 0 or args.sim_freq % args.control_freq:
        raise ValueError("sim_freq must be a positive multiple of control_freq")
    if args.max_episode_steps is not None and (
        type(args.max_episode_steps) is not int or args.max_episode_steps < 1
    ):
        raise ValueError("max_episode_steps must be a positive integer or None")
    if args.eval_num_envs < 0 or args.eval_every < 1 or args.checkpoint_every < 0:
        raise ValueError(
            "use nonnegative eval_num_envs and checkpoint_every, and positive eval_every"
        )
    if args.eval_num_envs and (
        args.eval_seed == args.seed or not 0 < args.success_threshold <= 1
    ):
        raise ValueError(
            "evaluation requires a disjoint seed and a threshold in (0, 1]"
        )
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("PyTorch cannot see a CUDA device")
    device = torch.device(args.device)

    args.output_dir.mkdir(parents=True)
    config = {
        **asdict(args),
        "env_id": "PickCube-v1",
        "obs_mode": "state",
        "reward_mode": "normalized_dense",
        "absorbing_success_target": 1 / (1 - args.gamma)
        if args.bootstrap_mode == "absorbing_success"
        else None,
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "torch_device": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else "cpu",
    }
    torch.manual_seed(args.seed)  # pyright: ignore[reportUnknownMemberType]
    with ExitStack() as resources:
        factory = _make_newton_env if env_factory is None else env_factory
        # Allow the two backends to initialize their own RNGs without changing the model seed.
        with _preserve_rng(device):
            env = factory(args, args.num_envs)
        resources.callback(env.close)
        eval_env = None
        if args.eval_num_envs:
            make_eval = factory if eval_env_factory is None else eval_env_factory
            with _preserve_rng(device):
                eval_env = make_eval(args, args.eval_num_envs)
            resources.callback(eval_env.close)
        timing = _environment_timing(env, args)
        if eval_env is not None and _environment_timing(eval_env, args) != timing:
            raise ValueError(
                "evaluation and training need matching clocks and episode limits"
            )
        if metadata is not None:
            config.update(metadata)
        if env_factory is None:
            from mani_skill.envs import BaseEnv

            report = cast(BaseEnv, env).get_runtime_config()
            simulation = report["simulation"]
            compiled = simulation["compiled"]
            versions = report["versions"]
            solver = args.solver or "mj_warp"
            implementation = "SolverSteel" if solver == "steel" else "SolverMuJoCo"
            if (
                report["backend"]["physics_backend"] != f"newton.{solver}"
                or compiled["solver_implementation"] != implementation
            ):
                raise ValueError(
                    "compiled solver differs from the requested Newton solver"
                )
            if (
                args.integrator is not None
                and compiled["integrator"] != args.integrator
            ):
                raise ValueError(
                    "compiled Newton integrator differs from the requested integrator"
                )
            if (
                simulation["config"]["collide_every_substep"]
                != args.collide_every_substep
            ):
                raise ValueError(
                    "Newton collision refresh differs from the requested schedule"
                )
            config.update(
                runtime=report,
                eval_runtime=cast(BaseEnv, eval_env).get_runtime_config()
                if eval_env is not None
                else None,
                physics_backend=report["requested"]["physics_backend"],
                render_backend=report["requested"]["render_backend"],
                render_mode=report["render_mode"],
                maniskill=versions["mani_skill"],
                newton=versions["newton"],
                warp=versions["warp-lang"],
                mujoco_warp=versions["mujoco-warp"],
                effective_sim_config=simulation["config"],
                effective_solver=solver,
                effective_integrator=compiled["integrator"],
            )
        config.update(
            observation_shape=(args.num_envs, *env.single_observation_space.shape),
            action_shape=(args.num_envs, *env.single_action_space.shape),
            action_low=env.single_action_space.low.tolist(),
            action_high=env.single_action_space.high.tolist(),
            requested_max_episode_steps=args.max_episode_steps,
            **timing,
        )
        (args.output_dir / "config.json").write_text(
            json.dumps(config, indent=2, default=str) + "\n", encoding="utf-8"
        )
        with (args.output_dir / "metrics.jsonl").open("w", encoding="utf-8") as metrics:
            _train_loop(env, args, device, metrics, eval_env=eval_env)
        if env_factory is None:
            from mani_skill.envs import BaseEnv

            final = {
                "runtime": cast(BaseEnv, env).get_runtime_config(),
                "eval_runtime": cast(BaseEnv, eval_env).get_runtime_config()
                if eval_env is not None
                else None,
            }
            (args.output_dir / "final_runtime.json").write_text(
                json.dumps(final, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
            if args.iteration_warnings == "summary":
                for name, runtime in final.items():
                    if runtime is not None:
                        flags = runtime["simulation"]["iteration_flags_since_compile"]
                        print(name, "MJWarp iteration limits", json.dumps(flags))


def _environment_timing(env: TrainingEnv, args: Args) -> dict[str, int | float | None]:
    """Read the effective clock and episode limit from the backend adapter."""
    clock = getattr(env, "sim_config", env)
    sim_freq: int = getattr(clock, "sim_freq", args.sim_freq)
    control_freq: int = getattr(clock, "control_freq", args.control_freq)
    if (sim_freq, control_freq) != (args.sim_freq, args.control_freq):
        raise ValueError(
            f"environment clock {sim_freq}/{control_freq} Hz differs from "
            f"requested {args.sim_freq}/{args.control_freq} Hz"
        )
    steps = env.max_episode_steps
    if args.max_episode_steps is not None and steps != args.max_episode_steps:
        raise ValueError(
            f"environment episode limit {steps} differs from requested limit"
        )
    return {
        "effective_sim_freq": sim_freq,
        "effective_control_freq": control_freq,
        "physics_steps_per_control": sim_freq // control_freq,
        "max_episode_steps": steps,
        "episode_seconds": None if steps is None else steps / control_freq,
    }


def _make_newton_env(args: Args, num_envs: int) -> TrainingEnv:
    from mani_skill.envs import make
    from mani_skill.sim.newton.sim import MUJOCO_INTEGRATORS, NewtonSimConfig
    from mani_skill.sim.newton.steel import SteelSimConfig

    solver = args.solver or "mj_warp"
    sim_config = None
    if solver == "steel":
        sim_config = SteelSimConfig(
            articulation_constraint_max=SteelSimConfig.articulation_constraint_max
            if args.steel_rows is None
            else args.steel_rows,
            deterministic_solve=args.steel_deterministic_solve,
            collide_every_substep=args.collide_every_substep,
            sim_freq=args.sim_freq,
            control_freq=args.control_freq,
        )
    elif (
        (args.sim_freq, args.control_freq) != (240, 60)
        or args.integrator is not None
        or args.collide_every_substep
        or args.iteration_warnings is not None
    ):
        sim_config = NewtonSimConfig(
            viewer_backend="viser",
            iteration_warnings=args.iteration_warnings or "backend",
            check_capacity=True if args.iteration_warnings == "summary" else None,
            collide_every_substep=args.collide_every_substep,
            sim_freq=args.sim_freq,
            control_freq=args.control_freq,
            integrator=(
                NewtonSimConfig.integrator
                if args.integrator is None
                else cast(MUJOCO_INTEGRATORS, args.integrator)
            ),
        )
    env = make(
        "PickCube-v1",
        obs_mode="state",
        reward_mode="normalized_dense",
        render_mode=None,
        num_envs=num_envs,
        control_mode=args.control_mode,
        physics_backend=f"newton.{solver}:{args.device}",
        render_backend=f"newton.warp:{args.device}",
        sim_config=sim_config,
        max_episode_steps=args.max_episode_steps,
    )
    return env


@contextmanager
def _preserve_rng(device: torch.device) -> Generator[None]:
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    cuda_devices = [torch.cuda.current_device()] if device.type == "cuda" else []
    try:
        with torch.random.fork_rng(devices=cuda_devices):  # pyright: ignore[reportUnknownMemberType]
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def _evaluate_policy(
    env: TrainingEnv, args: Args, agent: ActorCritic, low: Tensor, high: Tensor
) -> tuple[int, float, int | None]:
    """Count each held-out world once over a fixed first episode."""
    horizon = env.max_episode_steps
    if horizon is None or horizon < 1:
        raise ValueError("evaluation requires a positive episode horizon")
    n = args.eval_num_envs
    obs_shape = (n, *env.single_observation_space.shape)
    successful = np.zeros(n, dtype=np.bool_)
    active = np.ones(n, dtype=np.bool_)
    episode_returns = np.zeros(n)
    grasped = None
    with _preserve_rng(low.device), torch.no_grad():
        obs_raw, _ = env.reset(seed=args.eval_seed)
        for _ in range(horizon):
            obs = _observation(obs_raw, obs_shape)
            mean = agent.mean_action(torch.as_tensor(obs, device=low.device))
            action = _squash_action(mean, low, high)
            obs_raw, reward_raw, term_raw, trunc_raw, info = env.step(
                action.cpu().numpy()
            )
            reward = np.asarray(reward_raw, dtype=np.float32)
            term = np.asarray(term_raw, dtype=np.bool_)
            trunc = np.asarray(trunc_raw, dtype=np.bool_)
            success = np.asarray(info["success"], dtype=np.bool_)
            if any(values.shape != (n,) for values in (reward, term, trunc, success)):
                raise ValueError(
                    "evaluation requires batched reward, done and success vectors"
                )
            if not np.isfinite(reward[active]).all():
                raise ValueError("evaluation environment returned non-finite rewards")
            episode_returns[active] += reward[active]
            successful |= success & active
            if "is_grasped" in info:
                is_grasped = np.asarray(info["is_grasped"], dtype=np.bool_)
                if is_grasped.shape != (n,):
                    raise ValueError("evaluation requires a batched grasp vector")
                if grasped is None:
                    grasped = np.zeros(n, dtype=np.bool_)
                grasped |= is_grasped & active
            active &= ~(term | trunc)
            if not active.any():
                break
    return (
        int(successful.sum()),
        float(episode_returns.mean()),
        None if grasped is None else int(grasped.sum()),
    )


def _train_loop(
    env: TrainingEnv,
    args: Args,
    device: torch.device,
    metrics: TextIO,
    eval_env: TrainingEnv | None = None,
) -> None:
    obs_space = env.single_observation_space
    action_space = env.single_action_space
    if len(obs_space.shape) != 1 or len(action_space.shape) != 1:
        raise ValueError("state PPO requires flat observation and action spaces")
    low = torch.as_tensor(action_space.low, device=device, dtype=torch.float32)
    high = torch.as_tensor(action_space.high, device=device, dtype=torch.float32)
    if not bool((torch.isfinite(low) & torch.isfinite(high) & (low < high)).all()):
        raise ValueError("state PPO requires finite, nonempty action intervals")
    if eval_env is not None and (
        eval_env is env
        or args.eval_num_envs < 1
        or eval_env.single_observation_space.shape != obs_space.shape
        or eval_env.single_action_space.shape != action_space.shape
        or not np.array_equal(eval_env.single_action_space.low, action_space.low)
        or not np.array_equal(eval_env.single_action_space.high, action_space.high)
        or eval_env.max_episode_steps != env.max_episode_steps
    ):
        raise ValueError(
            "evaluation requires a separate environment with matching spaces and horizon"
        )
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
    success_mask = (
        torch.empty_like(terminated)
        if args.bootstrap_mode == "absorbing_success"
        else None
    )
    elapsed_rewards = np.zeros(n)
    elapsed_steps = np.zeros(n, dtype=np.int64)
    optimizer_steps = 0
    start = time.perf_counter()
    initial_obs, _ = env.reset(seed=args.seed)
    obs = _observation(initial_obs, obs_shape)
    first_threshold_steps: int | None = None
    sustained_steps: int | None = None
    previous_hit = False
    total_eval_seconds = 0.0

    def evaluate(update: int, steps: int) -> None:
        nonlocal \
            first_threshold_steps, \
            total_eval_seconds, \
            sustained_steps, \
            previous_hit
        assert eval_env is not None
        eval_start = time.perf_counter()
        successes, mean_episode_return, grasped_episodes = _evaluate_policy(
            eval_env, args, agent, low, high
        )
        eval_seconds = time.perf_counter() - eval_start
        total_eval_seconds += eval_seconds
        rate = successes / args.eval_num_envs
        hit = rate >= args.success_threshold
        if first_threshold_steps is None and hit:
            first_threshold_steps = steps
        if sustained_steps is None and hit and previous_hit:
            sustained_steps = steps
        previous_hit = hit
        record = {
            "update": update,
            "environment_steps": steps,
            "successes": successes,
            "episodes": args.eval_num_envs,
            "success_rate": rate,
            "grasped_episodes": grasped_episodes,
            "mean_episode_return": mean_episode_return,
            "success_threshold": args.success_threshold,
            "transitions_to_threshold": first_threshold_steps,
            "transitions_to_sustained_threshold": sustained_steps,
            "evaluation_seconds": eval_seconds,
        }
        line = json.dumps(record, allow_nan=False)
        path = args.output_dir / "eval_metrics.jsonl"
        with path.open("a" if update else "w", encoding="utf-8") as log:
            log.write(line + "\n")

    def save_policy(path: Path, steps: int) -> None:
        torch.save(
            {
                "model_state_dict": agent.state_dict(),
                "observation_size": obs_size,
                "action_size": action_size,
                "action_low": low.cpu(),
                "action_high": high.cpu(),
                "environment_steps": steps,
                "optimizer_steps": optimizer_steps,
            },
            path,
        )

    if eval_env is not None:
        evaluate(update=0, steps=0)

    checkpoint_dir = args.output_dir / "checkpoints"
    if args.checkpoint_every:
        checkpoint_dir.mkdir()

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
                action = _squash_action(latent, low, high)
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
                if success_mask is not None:
                    reached = np.asarray(info["success"], dtype=np.bool_)
                    if (
                        reached.shape != term.shape
                        or not (reward[term & reached] == 1).all()
                    ):
                        raise ValueError(
                            "absorbing_success expects normalized PickCube success reward 1"
                        )
                    success_mask[step] = torch.as_tensor(reached, device=device)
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
                args.bootstrap_mode,
                success_mask,
            )
            terminal_advantages = advantages[terminated]
            terminal_advantage_mean = (
                float(terminal_advantages.mean().item())
                if terminal_advantages.numel()
                else None
            )
            returns = (advantages + values).flatten()
            advantages = advantages.flatten()
            advantages = (advantages - advantages.mean()) / (
                advantages.std(unbiased=False) + 1e-8
            )
        x_flat, actions_flat = states.flatten(0, 1), latents.flatten(0, 1)
        old_flat = old_logprobs.flatten()
        minibatch_size = len(x_flat) // args.num_minibatches
        losses = torch.zeros(3, device=device)
        before_update = optimizer_steps
        estimates: list[Tensor] = []
        stopped = False
        for _ in range(args.update_epochs):
            permutation = torch.randperm(len(x_flat), device=device)
            for offset in range(0, len(x_flat), minibatch_size):
                ids = permutation[offset : offset + minibatch_size]
                _, new_logprob = agent.policy(x_flat[ids], actions_flat[ids])
                log_ratio = new_logprob - old_flat[ids]
                ratio = log_ratio.exp()
                with torch.no_grad():
                    # The sampled, pre-squash action is fixed for the ratio.
                    # Include the triggering estimate, exclude its gradients.
                    estimate = ((ratio - 1) - log_ratio).mean()
                    estimates.append(estimate)
                    if args.target_kl is not None and estimate.item() > args.target_kl:
                        stopped = True
                        break
                    clipped = ((ratio - 1).abs() > 0.2).float().mean()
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
                losses += torch.stack(
                    (policy_loss.detach(), value_loss.detach(), clipped)
                )
                optimizer_steps += 1

            if stopped:
                break
        applied = optimizer_steps - before_update
        mean_losses = losses / max(applied, 1)
        kl = torch.stack(estimates)
        steps = update * n * args.rollout_steps
        params = torch.nn.utils.parameters_to_vector(
            agent.actor_mean.parameters()
        ).detach()
        if eval_env is not None and (
            update % args.eval_every == 0 or update == args.updates
        ):
            evaluate(update, steps)
        elapsed_seconds = time.perf_counter() - start
        record = {
            "update": update,
            "environment_steps": steps,
            "optimizer_steps": optimizer_steps,
            "completed_episodes": len(episode_returns),
            "terminated": int(terminated.sum().item()),
            "truncated": int(truncated.sum().item()),
            "termination_bootstraps": int(terminal_advantages.numel())
            if args.bootstrap_mode == "ms3_final_value"
            else 0,
            "absorbing_successes": int((terminated & success_mask).sum().item())
            if success_mask is not None
            else 0,
            "mean_termination_advantage": terminal_advantage_mean,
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
            "optimizer_steps_this_update": applied,
            "stopped_by_kl": stopped,
            "mean_minibatch_kl": kl.mean().item(),
            "max_minibatch_kl": kl.max().item(),
            "mean_action_std": agent.actor_logstd.detach().exp().mean().item(),
            "clip_fraction": mean_losses[2].item() if applied else None,
            "policy_loss": mean_losses[0].item() if applied else None,
            "value_loss": mean_losses[1].item() if applied else None,
            "actor_parameter_delta_l2": (params - first_params)
            .square()
            .sum()
            .sqrt()
            .item(),
            "elapsed_seconds": elapsed_seconds,
        }
        if eval_env is not None:
            record["training_seconds"] = elapsed_seconds - total_eval_seconds
        line = json.dumps(record, allow_nan=False)
        print(line, flush=True)
        metrics.write(line + "\n")
        metrics.flush()
        if (
            args.checkpoint_every
            and update % args.checkpoint_every == 0
            and update < args.updates
        ):
            save_policy(checkpoint_dir / f"update_{update:06d}.pt", steps)

    save_policy(args.output_dir / "policy.pt", args.updates * n * args.rollout_steps)


if __name__ == "__main__":
    import tyro

    train(tyro.cli(Args))
