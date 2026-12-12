"""Isolate implicit host synchronizations and copies under Nsight Systems.

Profile the launched process only, with --sample=none --cpuctxsw=none
--trace=cuda,nvtx --capture-range=cudaProfilerApi --capture-range-end=stop.
Export to SQLite, then call this module with --sqlite and --out on CPU.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any

RANGES = {
    "vision." + tag
    for tag in (
        "borrow",
        "input",
        "network",
        "action_to_host",
        "native_step",
        "owned",
        "numpy",
        "reset_rows",
        "explicit_wait",
    )
}


def profile() -> None:
    """Emit non-overlapping producer, transfer, policy and native NVTX ranges."""
    from examples.vision.learn_pixels import network, pixels
    from mani_skill.vision.env import make_vision
    from mani_skill.vision.pick_cube import pick_cube_cameras
    from mani_skill.vision.torch_bridge import on_camera_stream

    torch = importlib.import_module("torch")
    device = "cuda:0"
    with (
        on_camera_stream(device),
        torch.no_grad(),
        make_vision(
            num_envs=16,
            cameras=pick_cube_cameras(64, 64)[:1],
            obs_mode="rgbd",
            output="warp",
            borrow_observations=True,
            physics_backend=f"newton.mj_warp:{device}",
            use_cuda_graph=True,
            control_mode="pd_joint_delta_pos",
        ) as env,
    ):
        torch.random.default_generator.manual_seed(42)
        net = network(4, env.single_action_space.shape[0]).to(device).eval()
        cuda = torch.cuda
        env.reset(seed=42)

        def sample() -> None:
            zone = cuda.nvtx.range
            with zone("vision.borrow"):
                obs = env.get_obs()
            with zone("vision.input"):
                x = pixels(obs)
            with zone("vision.network"):
                action = net(x)[:, :-1].tanh()
            with zone("vision.action_to_host"):
                commands = action.cpu().numpy()
            with zone("vision.native_step"):
                env.env.step(commands)
            with zone("vision.owned"):
                env.capture()
            with zone("vision.numpy"):
                env.capture(copy=False)["front"].numpy()
            with zone("vision.reset_rows"):
                env.reset(env_idx=[3, 8])
            with zone("vision.explicit_wait"):
                cuda.current_stream().synchronize()

        for _ in range(3):
            sample()
        api = cuda.cudart()
        api.cudaProfilerStart()
        try:
            for _ in range(5):
                sample()
        finally:
            api.cudaProfilerStop()


def summarize(path: Path) -> dict[str, Any]:
    """Attribute host API calls to NVTX ranges by thread and entry time."""
    conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        queries = conn.execute
        tables = {
            r[0] for r in queries("select name from sqlite_master where type='table'")
        }
        labels = dict(queries("select id,value from StringIds"))
        ranges = queries(
            "select text, textId, start, end, globalTid from NVTX_EVENTS where end is not null"
        ).fetchall()
        output: dict[str, Any] = {}
        kinds = dict(queries("select id, label from ENUM_CUDA_MEMCPY_OPER"))
        for name, label, start, stop, tid in ranges:
            zone = name or labels.get(label, "")
            if zone not in RANGES:
                continue
            row = output.setdefault(
                zone,
                {
                    "calls": 0,
                    "api": Counter(),
                    "host_api_ns": Counter(),
                    "sync_api": Counter(),
                    "memcpy_bytes": Counter(),
                    "memcpy_calls": Counter(),
                },
            )
            row["calls"] += 1
            launches: set[int] = set()
            for table in ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER"):
                if table not in tables:
                    continue
                for key, correlation, duration in queries(
                    f"select nameId, correlationId, end-start from {table} "
                    "where globalTid=? and start>=? and start<?",
                    (tid, start, stop),
                ):
                    api = labels[key]
                    row["api"][api] += 1
                    row["host_api_ns"][api] += duration
                    if "Synchronize" in api:
                        row["sync_api"][api] += 1
                    if "Memcpy" in api:
                        launches.add(correlation)
            for correlation in launches:
                for kind, size in queries(
                    "select copyKind, bytes from CUPTI_ACTIVITY_KIND_MEMCPY where correlationId=?",
                    (correlation,),
                ):
                    direction = kinds[kind]
                    row["memcpy_calls"][direction] += 1
                    row["memcpy_bytes"][direction] += size
        if set(output) != RANGES or any(row["calls"] != 5 for row in output.values()):
            raise ValueError("expected five complete repeats of nine tagged intervals")
        # Positive controls for launch-to-transfer correlation and sync visibility.
        actions = output["vision.action_to_host"]["memcpy_bytes"]["Device-to-Host"]
        images = output["vision.numpy"]["memcpy_bytes"]["Device-to-Host"]
        if actions != 5 * 16 * 8 * 4 or images != 5 * 16 * 64 * 64 * 7:
            raise ValueError("missing or unexpected action or RGB-D transfer volume")
        if not output["vision.explicit_wait"]["sync_api"]:
            raise ValueError("explicit synchronization missing from the capture")
        return output
    finally:
        conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sqlite", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.sqlite is None:
        if args.out:
            parser.error("--out requires --sqlite")
        profile()
    else:
        if args.out is None:
            parser.error("provide --out for the trace summary")
        result = summarize(args.sqlite)
        with args.out.open("x", encoding="utf8") as stream:
            json.dump(result, stream, indent=2, sort_keys=True)
            stream.write("\n")


if __name__ == "__main__":
    main()
