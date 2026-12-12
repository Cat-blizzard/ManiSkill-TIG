"""Bounded pixel-only actor-critic for checking PickCube rollout and tensor lifetimes.

Run with a Torch-enabled Newton environment. No PPO entry point or task defaults
are patched. On CUDA use one checked GPU and pass --device cuda:0 --graph.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from mani_skill.vision.env import Observation, VisionEnv, make_vision
from mani_skill.vision.pick_cube import pick_cube_cameras
from mani_skill.vision.torch_bridge import on_camera_stream, tensor_views

Record = dict[str, Any]


@dataclass(frozen=True)
class Settings:
    """Small reproducible workloads with the task's ordinary 50-step timeout."""

    seed: int = 31
    mode: str = "rgbd"
    worlds: int = 8
    horizon: int = 16
    updates: int = 4
    device: str = "cpu"
    graph: bool = False
    evaluation_steps: int = 24
    gamma: float = 0.98
    sigma: float = 0.3
    lr: float = 0.0005

    def __post_init__(self) -> None:
        if self.mode not in ("rgb", "rgbd") or self.device not in ("cpu", "cuda:0"):
            raise ValueError("choose rgb or rgbd on cpu or one visible cuda:0")
        if self.graph and self.device == "cpu":
            raise ValueError("graph replay requires CUDA")
        if not (
            2 <= self.worlds <= 32
            and 1 <= self.horizon <= 32
            and 1 <= self.updates <= 16
            and 1 <= self.evaluation_steps <= 50
        ):
            raise ValueError(
                "choose a bounded run of 2–32 worlds and 1–32 rollout steps"
            )
        if not (0 < self.gamma <= 1 and self.lr > 0 and self.sigma > 0):
            raise ValueError("invalid learning settings")


def network(channels: int, actions: int) -> Any:
    """A shared convolutional encoder with action means and one scalar value."""
    nn = importlib.import_module("torch.nn")
    return nn.Sequential(
        nn.Conv2d(channels, 16, 5, stride=3),
        nn.ReLU(),
        nn.Conv2d(16, 24, 3, stride=2),
        nn.ReLU(),
        nn.Conv2d(24, 32, 3, stride=2),
        nn.ReLU(),
        nn.Flatten(),
        nn.Linear(32 * 4 * 4, 64),
        nn.Tanh(),
        nn.Linear(64, actions + 1),
    )


def pixels(obs: Observation) -> Any:
    """Normalize the currently borrowed NHWC images before another capture.

    Conversion to float creates independent storage. Normalization never writes
    to the camera. The returned NCHW tensor has channels-last strides.
    """
    torch = importlib.import_module("torch")
    data = tensor_views(obs["sensor_data"]["front"])
    image = data["rgb"].float().mul_(1.0 / 255)
    if "depth" in data:
        depth = data["depth"].clamp(0, 3).mul_(1.0 / 3)
        image = torch.cat((image, depth), dim=-1)
    return image.permute(0, 3, 1, 2)


def targets(
    reward: Any,
    terminated: Any,
    truncated: Any,
    timeout_value: Any,
    last: Any,
    gamma: float,
) -> Any:
    """Stop traces on either flag. Bootstrap only timeouts from the final image."""
    torch = importlib.import_module("torch")
    result = torch.empty_like(reward)
    future = last
    for t in reversed(range(reward.shape[0])):
        continuation = torch.where(truncated[t], timeout_value[t], future)
        future = reward[t] + gamma * torch.where(terminated[t], 0.0, continuation)
        result[t] = future
    return result


def _sync(torch: Any, settings: Settings) -> None:
    if settings.device != "cpu":
        torch.cuda.current_stream().synchronize()


def _boundary_probe(env: VisionEnv) -> Record:
    """Seed 1947 naturally starts within goal tolerance. Exclude it from learning."""
    seeds = [1947] + [42] * (env.num_envs - 1)
    env.reset(seed=seeds)
    _, r, term, trunc, info = env.step(np.zeros(env.action_space.shape, np.float32))
    if (
        not term[0]
        or term[1:].any()
        or trunc.any()
        or r[0] != 1
        or not info["success"][0]
    ):
        raise AssertionError("PickCube terminal probe no longer matches this version")
    env.reset(env_idx=[0])
    np.testing.assert_array_equal(env.env.elapsed_steps, [0] + [1] * (env.num_envs - 1))
    return {
        "seeds": seeds,
        "reward": r.tolist(),
        "terminated": term.tolist(),
        "truncated": trunc.tolist(),
        "reset_worlds": [0],
    }


def _start(env: VisionEnv, settings: Settings) -> tuple[Any, Record]:
    """Stagger half the worlds so a rollout crosses true partial time limits."""
    obs, _ = env.reset(seed=settings.seed)
    for _ in range(8):
        obs, _, term, trunc, _ = env.step(None)
        ended = np.flatnonzero(term | trunc)
        if len(ended):
            obs, _ = env.reset(env_idx=ended.tolist())
    subset = list(range(1, settings.worlds, 2))
    obs, _ = env.reset(env_idx=subset, seed=settings.seed + 1)
    return pixels(obs), {
        "initial_reset": settings.seed,
        "warmup": 8,
        "partial": subset,
        "elapsed": env.env.elapsed_steps.tolist(),
    }


def _collect(
    env: VisionEnv, net: Any, current: Any, cfg: Settings, generator: Any
) -> tuple[Any, Any, Any, Any, Record]:
    """Collect detached tensors. Native actions and episode flags have a host API."""
    torch = importlib.import_module("torch")
    shape = (cfg.horizon, cfg.worlds)
    rewards = np.empty(shape, np.float32)
    term = np.empty(shape, np.bool_)
    trunc = np.empty_like(term)
    resets: list[Record] = []
    final_values = torch.zeros(shape, device=cfg.device)
    states: list[Any] = []
    latents: list[Any] = []
    with torch.no_grad():
        for t in range(cfg.horizon):
            states.append(current)
            prediction = net(current)
            means = prediction[:, :-1]
            noise = torch.randn(means.shape, generator=generator, device=cfg.device)
            latent = means + cfg.sigma * noise
            latents.append(latent)
            # Explicit D2H and synchronization at the native action boundary.
            action = latent.tanh().cpu().numpy()
            if action.dtype != np.float32 or not env.action_space.contains(action):
                raise AssertionError("policy produced an invalid native action")
            obs, rewards[t], term[t], trunc[t], _ = env.step(action)
            ended = np.flatnonzero(term[t] | trunc[t])
            if len(ended):
                if np.any(trunc[t] & ~term[t]):
                    # Consume the pre-reset borrowed pixels before their storage is reused.
                    final_values[t] = net(pixels(obs))[:, -1]
                rows = ended.tolist()
                resets.append(
                    {"t": t, "rows": rows, "elapsed": env.env.elapsed_steps.tolist()}
                )
                obs, _ = env.reset(env_idx=rows)
            current = pixels(obs)
        # Transfer the small reward and flag batches once per rollout.
        reward_t, term_t, trunc_t = (
            torch.as_tensor(x, device=cfg.device) for x in (rewards, term, trunc)
        )
        returns = targets(
            reward_t, term_t, trunc_t, final_values, net(current)[:, -1], cfg.gamma
        )
        x = torch.cat(states)
        latent = torch.cat(latents)
    if any(
        t.requires_grad or t.grad_fn is not None for t in (x, latent, returns, current)
    ):
        raise AssertionError("rollout retained a computation graph")
    report = {
        "reward_mean": float(rewards.mean()),
        "terminations": int(term.sum()),
        "timeouts": int(trunc.sum()),
        "resets": resets,
        "rollout_bytes": sum(
            t.numel() * t.element_size() for t in (x, latent, returns)
        ),
        "action_host_bytes": latent.numel() * latent.element_size(),
        "feedback_bytes": rewards.nbytes + term.nbytes + trunc.nbytes,
    }
    return current, x, latent, returns.reshape(-1), report


def _update(
    net: Any, optimizer: Any, x: Any, latent: Any, returns: Any, cfg: Settings
) -> Record:
    """One bounded actor-critic update at fixed sampled pre-tanh actions."""
    torch = importlib.import_module("torch")
    optimizer.zero_grad(set_to_none=True)
    prediction = net(x)
    mu, value = prediction[:, :-1], prediction[:, -1]
    advantage = returns - value.detach()
    normalized = (advantage - advantage.mean()) / (advantage.std(unbiased=False) + 1e-6)
    # The tanh Jacobian is constant in the parameters at fixed sampled latents.
    logp = -0.5 * ((latent - mu) / cfg.sigma).square().sum(-1)
    actor = -(normalized * logp).mean()
    critic = (returns - value).square().mean()
    loss = actor + 0.5 * critic
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    values = torch.stack((actor.detach(), critic.detach(), norm.detach())).cpu().numpy()
    if not np.isfinite(values).all() or values[2] <= 0:
        raise AssertionError("invalid gradient or loss")
    return dict(
        zip(("actor_loss", "value_loss", "grad_norm"), values.tolist(), strict=True)
    )


def _evaluate(
    env: VisionEnv,
    cfg: Settings,
    net: Any,
    video: Path | None,
) -> tuple[NDArray[np.float32], Record]:
    """Use the action mean and fixed evaluation seeds. Record only the first pass."""
    torch = importlib.import_module("torch")
    writer = None
    net.eval()
    actions: list[NDArray[np.float32]] = []
    rewards: list[float] = []
    frame_count = 0
    seed = cfg.seed + 10_000
    try:
        if video is not None:
            ffmpeg = importlib.import_module("imageio_ffmpeg")
            writer = ffmpeg.write_frames(
                str(video),
                (320, 240),
                fps=env.env.sim_config.control_freq,
                codec="libx264",
                output_params=["-threads", "1"],
            )
            writer.send(None)
        with torch.no_grad():
            obs, _ = env.reset(seed=seed)
            for _ in range(cfg.evaluation_steps):
                x = pixels(obs)
                action = net(x)[:, :-1].tanh().cpu().numpy()
                actions.append(action)
                obs, reward, terminated, truncated, _ = env.step(action)
                rewards.append(float(reward.mean()))
                if writer is not None:
                    frames = env.render()
                    if frames is None:
                        raise AssertionError("missing recording")
                    writer.send(np.ascontiguousarray(frames[0]))
                    frame_count += 1
                rows = np.flatnonzero(terminated | truncated)
                if len(rows):
                    obs, _ = env.reset(env_idx=rows.tolist())
    finally:
        if writer is not None:
            writer.close()
    sequence = np.stack(actions)
    return sequence, {
        "seed": seed,
        "reward_mean": float(np.mean(rewards)),
        "video_frames": frame_count,
        "action_sha256": hashlib.sha256(sequence.tobytes()).hexdigest(),
    }


def train(out: Path, cfg: Settings) -> Record:
    """Run the episode probe, online updates and two evaluation passes from disk."""
    torch = importlib.import_module("torch")
    out.mkdir(parents=True, exist_ok=False)
    cuda = cfg.device != "cpu"
    runs: list[Record] = []
    with (
        torch.random.fork_rng(devices=[0] if cuda else []),
        on_camera_stream(cfg.device),
        make_vision(
            num_envs=cfg.worlds,
            physics_backend=f"newton.mj_warp:{cfg.device}",
            cameras=pick_cube_cameras(64, 64)[:1],
            control_mode="pd_joint_delta_pos",
            obs_mode=cfg.mode,
            output="warp",
            borrow_observations=True,
            use_cuda_graph=cfg.graph,
            render_mode="rgb_array",
            record_camera=pick_cube_cameras(320, 240)[0],
        ) as env,
    ):
        # CPU model initialization and one noise generator on the selected device.
        torch.random.default_generator.manual_seed(cfg.seed)
        generator = torch.Generator(device=cfg.device).manual_seed(cfg.seed + 113)
        terminal = _boundary_probe(env)
        current, start = _start(env, cfg)
        if str(current.device) != cfg.device or not current.is_floating_point():
            raise AssertionError("camera and policy must be colocated")
        n_channels, n_actions = current.shape[1], env.single_action_space.shape[-1]
        net = network(n_channels, n_actions).to(cfg.device)
        optimizer = torch.optim.Adam(net.parameters(), lr=cfg.lr)
        held = current
        with torch.no_grad():
            before = net(held)[:, :-1].tanh()
            initial = torch.nn.utils.parameters_to_vector(net.parameters()).detach()
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        for index in range(cfg.updates):
            net.train()
            _sync(torch, cfg)
            t0 = time.perf_counter()
            current, x, latent, returns, info = _collect(
                env, net, current, cfg, generator
            )
            _sync(torch, cfg)
            t1 = time.perf_counter()
            stats = _update(net, optimizer, x, latent, returns, cfg)
            del x, latent, returns
            _sync(torch, cfg)
            t2 = time.perf_counter()
            runs.append(
                {
                    "update": index + 1,
                    **info,
                    **stats,
                    "rollout_seconds": t1 - t0,
                    "update_seconds": t2 - t1,
                    "gpu_allocated_bytes": torch.cuda.memory_allocated()
                    if cuda
                    else None,
                    "gpu_reserved_bytes": torch.cuda.memory_reserved()
                    if cuda
                    else None,
                }
            )
        peak = torch.cuda.max_memory_allocated() if cuda else None
        checkpoint = out / "policy.pt"
        torch.save(
            {k: v.detach().cpu() for k, v in net.state_dict().items()}, checkpoint
        )
        loaded = network(n_channels, n_actions)
        loaded.load_state_dict(
            torch.load(checkpoint, map_location="cpu", weights_only=True)
        )
        loaded.to(cfg.device).eval()
        with torch.no_grad():
            actual = loaded(held)[:, :-1].tanh()
            torch.testing.assert_close(
                actual, net.eval()(held)[:, :-1].tanh(), rtol=0, atol=0
            )
            delta = float((actual - before).abs().amax().item())
            change = float(
                (torch.nn.utils.parameters_to_vector(net.parameters()) - initial)
                .norm()
                .item()
            )
        if not delta > 0 or not change > 0:
            raise AssertionError("no image-conditioned policy update")
        video = out / "evaluation.mp4"
        first, evaluation = _evaluate(env, cfg, loaded, video)
        second, repeat = _evaluate(env, cfg, loaded, None)
        evaluation["max_repeat_action_delta"] = float(np.max(np.abs(first - second)))
        np.testing.assert_allclose(first, second, rtol=0, atol=1e-4, equal_nan=False)
        if not video.is_file() or not video.stat().st_size:
            raise RuntimeError("missing evaluation video")
        evaluation["video_sha256"] = hashlib.sha256(video.read_bytes()).hexdigest()
        np.savez_compressed(
            out / "evaluation.npz", actions=first, repeat_actions=second
        )
        elapsed = sum(x["rollout_seconds"] + x["update_seconds"] for x in runs)
        sample_count = cfg.worlds * cfg.horizon * cfg.updates
        sources = Path(__file__).resolve().parents[2] / "VISION_SOURCES.json"
        report: Record = {
            "settings": asdict(cfg),
            "runtime": env.get_runtime_config(),
            "source_revisions": json.loads(sources.read_bytes())
            if sources.exists()
            else None,
            "torch": str(torch.__version__),
            "device": str(held.device),
            "gpu_name": torch.cuda.get_device_name() if cuda else None,
            "input_shape_nchw": list(held.shape),
            "boundary_probe": terminal,
            "stagger": start,
            "updates": runs,
            "transitions": sample_count,
            "training_transitions_per_s": sample_count / elapsed,
            "rollout_transitions_per_s": sample_count
            / sum(r["rollout_seconds"] for r in runs),
            "held_action_max_change": delta,
            "parameter_change_l2": change,
            "torch_peak_allocated_bytes": peak,
            "evaluation": evaluation,
            "repeat": repeat,
            "policy_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        }
    (out / "training.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", "utf8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("rgb", "rgbd"), default="rgbd")
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    parser.add_argument("--graph", action="store_true")
    for key in ("worlds", "horizon", "updates", "seed", "evaluation_steps"):
        parser.add_argument(
            "--" + key.replace("_", "-"), type=int, default=getattr(Settings(), key)
        )
    args = parser.parse_args()
    report = train(
        args.out, Settings(**{k: v for k, v in vars(args).items() if k != "out"})
    )
    print(
        report["transitions"],
        "training transitions on",
        report["device"],
        "saved to",
        args.out,
    )


if __name__ == "__main__":
    main()
