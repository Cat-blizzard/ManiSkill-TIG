"""Inspect the live configuration and run bounded episodes with random controls."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import tyro

from mani_skill.envs import make


@dataclass
class Args:
    env_id: Annotated[str, tyro.conf.arg(aliases=["-e"])] = "PickCube-v1"
    obs_mode: Annotated[str, tyro.conf.arg(aliases=["-o"])] = "none"
    physics_backend: Annotated[str, tyro.conf.arg(aliases=["-b"])] = (
        "newton.mj_warp:cpu"
    )
    """Use newton.mj_warp:cpu or newton.mj_warp:cuda[:index]."""
    render_backend: Annotated[str | None, tyro.conf.arg(aliases=["-rb"])] = None
    """Defaults to newton.warp on the same device."""
    num_envs: Annotated[int, tyro.conf.arg(aliases=["-n"])] = 1
    render_mode: Literal["human"] | None = None
    pause: Annotated[bool, tyro.conf.arg(aliases=["-p"])] = False
    quiet: bool = False
    config_out: Path | None = None
    """Also write a standalone JSON report, separate from backend logs."""
    steps: int = 100
    """Number of control steps. Set to zero for the configuration only."""
    seed: Annotated[int | list[int] | None, tyro.conf.arg(aliases=["-s"])] = None
    """A scalar for independent world streams, or one seed per world."""


def main(args: Args) -> None:
    if args.steps < 0:
        raise ValueError("steps must be nonnegative")
    rng = np.random.default_rng(args.seed)
    env = make(
        args.env_id,
        obs_mode=args.obs_mode,
        render_mode=args.render_mode,
        num_envs=args.num_envs,
        physics_backend=args.physics_backend,
        render_backend=args.render_backend,
    )
    try:
        env.reset(seed=args.seed)
        if not args.quiet or args.config_out is not None:
            config = json.dumps(env.get_runtime_config(), indent=2, allow_nan=False)
            if args.config_out is not None:
                args.config_out.write_text(config + "\n", encoding="utf-8")
            if not args.quiet:
                print(config)
        if args.pause and args.render_mode == "human":
            env.render()
            input("Press Enter to start stepping")
        space = env.action_space
        for _ in range(args.steps):
            action = rng.uniform(space.low, space.high).astype(np.float32)
            _, reward, terminated, truncated, _ = env.step(action)
            if not args.quiet:
                print(
                    "reward", reward, "terminated", terminated, "truncated", truncated
                )
            if args.render_mode == "human":
                env.render()
            if terminated is not None:
                done = np.flatnonzero(terminated | truncated)
                if done.size:
                    env.reset(env_idx=done.tolist())
    finally:
        env.close()


if __name__ == "__main__":
    main(tyro.cli(Args))
