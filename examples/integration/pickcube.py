"""Record one calibrated, replayable PickCube segment with its asset evidence.

    python -m examples.integration.pickcube --out /tmp/pickcube-run

Run from a source checkout. The script requires Newton but no viewer or Gymnasium.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from mani_skill.asset_manager import AssetRecorder, verify_manifest
from mani_skill.envs import make
from mani_skill.sim.newton.sim import NewtonSimConfig
from mani_skill.vision.env import VisionEnv
from mani_skill.vision.pick_cube import pick_cube_cameras


def record(
    out: Path,
    *,
    physics_backend: str = "newton.mj_warp:cpu",
    discrete: bool = False,
    camera_graph: bool = False,
    worlds: int = 3,
    seed: int = 7,
) -> None:
    """Write one scene only. A scene rebuild needs new asset and camera bindings."""
    if worlds < 1 or seed < 0:
        raise ValueError("expected positive worlds and a nonnegative seed")
    config = (
        NewtonSimConfig(viewer_backend="viser", integrator="discrete")
        if discrete
        else None
    )
    out.mkdir(parents=True, exist_ok=False)
    assets = AssetRecorder()
    task = assets.build_environment(
        lambda: make(
            "PickCube-v1",
            obs_mode="state",
            control_mode="pd_joint_delta_pos",
            num_envs=worlds,
            physics_backend=physics_backend,
            sim_config=config,
        ),
        "panda",
        "table",
    )
    try:
        view = VisionEnv(
            task,
            pick_cube_cameras(96, 72),
            obs_mode="rgb+depth+segmentation+pointcloud",
            use_cuda_graph=camera_graph,
            # The caller owns the task until both camera setup and binding succeed.
            close_on_init_error=False,
        )
    except BaseException:
        task.close()
        raise

    events: list[dict[str, Any]] = []
    with view:
        manifest = out / "assets.json"
        assets.save(manifest)
        verify_manifest(manifest, strict_framework=True).require_match()

        def sample(
            event: str, *, inputs: dict[str, Any] | None = None, **arrays: NDArray[Any]
        ) -> None:
            """Save one committed task state with its images and calibration."""
            clock = view.get_observation_clock()
            state = task.get_obs()
            if not isinstance(state, np.ndarray):
                raise TypeError("expected flat PickCube state")
            # Use one capture for images and extrinsics. Copy all borrowed
            # buffers to the host before another render, reset or physics step.
            for name, frame in view.capture(copy=False).items():
                if frame.time != clock["sim_time_seconds"]:
                    raise RuntimeError(f"{name} sampled at the wrong physics time")
                for key, data in {**frame.numpy(), **frame.parameters()}.items():
                    arrays[f"{name}_{key}"] = data
            path = out / f"{event}.npz"
            np.savez_compressed(path, allow_pickle=False, state=state, **arrays)
            events.append(
                {
                    "event": event,
                    "inputs": inputs,
                    "clock": clock,
                    "file": path.name,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
            )

        # Step the native task and sample the bound cameras on demand. This
        # keeps the low-dimensional state out of the visual policy interface.
        def advance(event: str, action: NDArray[np.float32]) -> None:
            _, reward, terminated, truncated, info = task.step(action)
            sample(
                event,
                action=action,
                reward=reward,
                terminated=terminated,
                truncated=truncated,
                success=info["success"],
            )

        task.reset(seed=seed)
        sample("initial", inputs={"seed": seed})
        rng = np.random.default_rng(seed)
        first, second = rng.uniform(-0.15, 0.15, (2, *task.action_space.shape)).astype(
            np.float32
        )
        advance("checkpoint", first)
        checkpoint = view.capture_episode()
        advance("next", second)
        selected = [worlds - 1, 0] if worlds >= 3 else [worlds - 1]
        task.reset(env_idx=selected, seed=seed + 1)
        sample("reset_selected", inputs={"env_idx": selected, "seed": seed + 1})
        view.restore_episode(checkpoint)
        sample("restored", inputs={"from": "checkpoint"})
        advance("replayed", second)

        report = {
            "runtime": view.get_runtime_config(),
            "asset_manifest_sha256": assets.manifest()["manifest_sha256"],
            "events": events,
        }
    # Publish the index last. A failed run cannot look like a complete one.
    index = out / "run.json"
    temp = out / "run.json.tmp"
    temp.write_text(
        json.dumps(report, allow_nan=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    temp.replace(index)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--physics-backend", default="newton.mj_warp:cpu")
    parser.add_argument("--discrete", action="store_true", help="MuJoCo Warp only")
    parser.add_argument("--camera-graph", action="store_true", help="CUDA only")
    parser.add_argument("--worlds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    record(**vars(args))
    print(f"Recorded {args.out / 'run.json'}")


if __name__ == "__main__":
    main()
