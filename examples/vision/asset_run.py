"""Record two separately verified scene bindings and the frames sampled from each.

Requires a joint checkout with mani_skill.asset_manager. All assets are built in.
Run with python -m examples.vision.asset_run --out NEW_DIRECTORY.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from mani_skill.envs import make
from mani_skill.vision import Appearance, ColorOverride
from mani_skill.vision.env import Observation, VisionEnv
from mani_skill.vision.pick_cube import pick_cube_cameras
from mani_skill.vision.provenance import replay_appearance, visual_manifest
from mani_skill.vision.rendering import Backend

Record = dict[str, Any]
_ASSETS = ("panda", "table")
_EVENTS = (
    "constructed",
    "reset",
    "control",
    "manual_tick",
    "restore",
    "partial",
    "rebuilt",
)


def _assets() -> Any:
    try:
        return importlib.import_module("mani_skill.asset_manager")
    except ModuleNotFoundError as exc:
        if exc.name != "mani_skill.asset_manager":
            raise
        raise ImportError("use the joint core + assets + vision archive") from exc


def _hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _save(path: Path, record: Record) -> None:
    path.write_text(
        json.dumps(record, allow_nan=False, sort_keys=True, indent=2) + "\n", "utf8"
    )


def _read(path: Path) -> Record:
    return json.loads(path.read_text("utf8"))


def _appearance(seed: int) -> Appearance:
    rng = np.random.default_rng([seed, 17])
    return Appearance(
        light_color=(0.96, 0.95, 0.98),
        colors=tuple(
            ColorOverride(i, "cube", tuple(rng.uniform(0.12, 0.95, 3).tolist()))
            for i in range(3)
        ),
    )


def _binding(
    out: Path, recorder: Any, view: VisionEnv, appearance: Appearance
) -> Record:
    """Tie decoded attributes and authored resources to this particular rebuild."""
    n = view.binding_generation
    path = out / f"assets-{n}.json"
    recorder.save(path)
    _assets().verify_manifest(path, manager=recorder.manager).require_match()
    evidence = _read(path)
    with recorder.manager.acquire(*_ASSETS) as resources:
        roots = {str(r.spec.ref): r.root for r in resources}
        classes = {
            "cube": "manipulated_object",
            "plane": "floor",
            "table-workspace": "table",
            **{
                v.name: "robot_link"
                for v in view.visual_scene.visuals
                if v.origin and v.origin.link is not None
            },
        }
        parts = visual_manifest(
            view.visual_scene, appearance, assets=evidence, roots=roots, classes=classes
        )
    binding = out / f"binding-{n}.json"
    _save(binding, {"runtime": view.get_runtime_config(), "visuals": parts})
    return {
        "generation": n,
        "asset_manifest_sha256": evidence["manifest_sha256"],
        "binding_sha256": _hash(binding),
    }


def _sample(
    out: Path,
    run: Record,
    view: VisionEnv,
    event: str,
    obs: Observation | None = None,
    **details: Any,
) -> None:
    """Pair exact pixels with committed time, world clocks, mounts and binding."""
    raw: Any = view.env
    episode = raw.elapsed_steps.copy()
    time = raw.scene.physics_sim.sim_time
    if callable(getattr(raw, "get_observation_clock", None)):
        details["native_clock"] = view.get_observation_clock()
    frames = view.capture(copy=False)
    ordinal = len(run["samples"])
    stamp = {
        "run": run["run"],
        "event": event,
        "ordinal": ordinal,
        "time_s": float(time),
        "elapsed": episode.tolist(),
        **run["bindings"][-1],
        **details,
    }
    arrays: Record = {
        "stamp": np.array(json.dumps(stamp, sort_keys=True, allow_nan=False)),
        "cube_pose_xyzw": raw.cube.pose.numpy().copy(),
        "hand_pose_xyzw": raw.agent.robot.find_link_by_name("panda_hand")
        .pose.numpy()
        .copy(),
    }
    for name, frame in frames.items():
        if frame.time != time or view.binding_generation != stamp["generation"]:
            raise RuntimeError("stale camera binding or time")
        pixels = frame.numpy()
        if obs is not None:
            for key, data in pixels.items():
                np.testing.assert_array_equal(data, obs["sensor_data"][name][key])
        for key, data in {**pixels, **frame.parameters()}.items():
            arrays[f"{name}_{key}"] = data
    if raw.scene.physics_sim.sim_time != time:
        raise RuntimeError("capture advanced physics")
    np.testing.assert_array_equal(episode, raw.elapsed_steps)
    if (
        "native_clock" in stamp
        and view.get_observation_clock() != stamp["native_clock"]
    ):
        raise RuntimeError("native clock changed during capture")
    path = out / f"frame-{ordinal}.npz"
    np.savez_compressed(path, **arrays)
    run["samples"].append({**stamp, "frame_sha256": _hash(path)})


def _preview(out: Path) -> None:
    """Show world zero at selected times with both optical views."""
    from PIL import Image, ImageDraw

    with np.load(out / "frame-0.npz", allow_pickle=False) as first:
        _, h, w, _ = first["front_rgb"].shape
    grid = Image.new("RGB", (5 * (w + 8) + 8, 2 * h + 54), "#101827")
    pen = ImageDraw.Draw(grid)
    for column, i in enumerate((1, 2, 4, 5, 6)):
        x = 8 + column * (w + 8)
        pen.text((x, 4), _EVENTS[i], fill="#e3edf8")
        with np.load(out / f"frame-{i}.npz", allow_pickle=False) as frame:
            for row, name in enumerate(("front", "wrist")):
                grid.paste(
                    Image.fromarray(frame[name + "_rgb"][0]), (x, 22 + row * (h + 5))
                )
    pen.text((8, 2 * h + 30), "World 0    Front above    Wrist below", fill="#9ddace")
    grid.save(out / "timeline.png")


def record(
    out: Path,
    *,
    solver: str = "mj_warp",
    renderer: Backend = "newton",
    seed: int = 42,
    replay: Path | None = None,
) -> Record:
    """Create the native task inside AssetRecorder, then transfer it to VisionEnv."""
    api = _assets()
    recorder = api.AssetRecorder()
    graphs = recorder.manager.inspect(*_ASSETS)
    preflight = {str(g.asset): g.tree_sha256 for g in graphs}
    appearance = (
        _appearance(seed)
        if replay is None
        else replay_appearance(_read(replay)["runtime"]["vision"]["appearance"])
    )
    sources = Path(__file__).resolve().parents[2] / "VISION_SOURCES.json"
    run: Record = {
        "source_revisions": _read(sources) if sources.exists() else None,
        "schema": "ms4.vision.experiment/v1",
        "run": uuid.uuid4().hex,
        "seed": seed,
        "appearance": "sampled" if replay is None else "replayed",
        "preflight": preflight,
        "samples": [],
        "bindings": [],
    }
    out.mkdir(parents=True, exist_ok=False)
    cameras = pick_cube_cameras(160, 120)
    raw = recorder.build_environment(
        lambda: make(
            "PickCube-v1",
            physics_backend=f"newton.{solver}:cpu",
            control_mode="pd_joint_delta_pos",
            num_envs=3,
            obs_mode="none",
        ),
        *_ASSETS,
    )
    with VisionEnv(
        raw,
        cameras,
        renderer=renderer,
        appearance=appearance,
        obs_mode="rgb+depth+segmentation+pointcloud",
    ) as view:
        run["bindings"].append(_binding(out, recorder, view, appearance))
        _sample(out, run, view, "constructed")
        obs, _ = view.reset(seed=seed)
        _sample(out, run, view, "reset", obs, reset_worlds=[0, 1, 2], seed=seed)
        snapshot = view.capture_episode()
        action = np.full(view.action_space.shape, 0.55, dtype=np.float32)
        obs, reward, terminated, truncated, _ = view.step(action)
        _sample(
            out,
            run,
            view,
            "control",
            obs,
            action=action.tolist(),
            reward=reward.tolist(),
            terminated=terminated.tolist(),
            truncated=truncated.tolist(),
        )
        raw.scene.physics_sim.physics_step()
        _sample(out, run, view, "manual_tick")
        view.restore_episode(snapshot)
        _sample(out, run, view, "restore")
        selected = [2, 0]
        seeds = [seed + 3, seed + 9]
        obs, _ = view.reset(env_idx=selected, seed=seeds)
        _sample(out, run, view, "partial", obs, reset_worlds=selected, seed=seeds)
        obs, _ = view.reset(seed=seed, reconfigure=True)
        recorder.observe_environment(raw, *_ASSETS)
        run["bindings"].append(_binding(out, recorder, view, appearance))
        _sample(out, run, view, "rebuilt", obs, reset_worlds=[0, 1, 2], seed=seed)
    view.close()
    _preview(out)
    _save(out / "run.json", run)
    return verify(out)


def verify(out: Path) -> Record:
    """Recheck asset bytes, timeline, image identity and world isolation offline."""
    run = _read(out / "run.json")
    if (
        run["schema"] != "ms4.vision.experiment/v1"
        or tuple(s["event"] for s in run["samples"]) != _EVENTS
        or [b["generation"] for b in run["bindings"]] != [1, 2]
    ):
        raise ValueError("unexpected visual run layout")
    previous = None
    for entry in run["bindings"]:
        n = entry["generation"]
        manifest = out / f"assets-{n}.json"
        _assets().verify_manifest(manifest).require_match()
        assets = _read(manifest)
        binding = out / f"binding-{n}.json"
        config = _read(binding)
        parts = config["visuals"]
        runtime = config["runtime"]
        digest = assets["manifest_sha256"]
        if (
            entry["binding_sha256"] != _hash(binding)
            or entry["asset_manifest_sha256"] != digest
            or parts["asset_manifest_sha256"] != digest
            or runtime["vision"]["binding_generation"] != n
            or runtime["vision"]["labels"] != parts["labels"]
            or run["preflight"]
            != {f"{a['id']}@{a['version']}": a["tree_sha256"] for a in assets["assets"]}
            or any(
                use["runtime"]["solver"]
                != runtime["simulation"]["compiled"]["solver_implementation"]
                or use["runtime"]["env_id"] != runtime["env_id"]
                or use["runtime"]["backend"] != runtime["backend"]["physics_backend"]
                for use in assets["uses"]
            )
        ):
            raise ValueError("inconsistent runtime or asset lineage")
        identity = (parts["parts"], parts["meshes"], runtime["vision"]["appearance"])
        if previous is not None and identity != previous:
            raise ValueError("visual identity changed during rebuild")
        previous = identity
    timing = _read(out / "binding-1.json")["runtime"]["simulation"]
    dt = timing["physics_dt_seconds"]
    period = timing["physics_steps_per_control"] * dt
    times = (0.0, 0.0, period, period + dt, 0.0, 0.0, 0.0)
    has_clock = "native_clock" in run["samples"][0]
    with np.load(out / "frame-1.npz", allow_pickle=False) as reset:
        for i, sample in enumerate(run["samples"]):
            path = out / f"frame-{i}.npz"
            if sample["frame_sha256"] != _hash(path):
                raise ValueError("frame digest mismatch")
            with np.load(path, allow_pickle=False) as frame:
                stamp = json.loads(str(frame["stamp"].item()))
                binding_info = run["bindings"][int(i == 6)]
                if (
                    {**stamp, "frame_sha256": sample["frame_sha256"]} != sample
                    or stamp["run"] != run["run"]
                    or stamp["ordinal"] != i
                    or abs(stamp["time_s"] - times[i]) > 1e-12
                    or stamp["elapsed"] != [int(i in (2, 3))] * 3
                    or any(stamp[k] != v for k, v in binding_info.items())
                ):
                    raise ValueError("image and experiment metadata do not match")
                if has_clock != ("native_clock" in stamp) or (
                    has_clock
                    and stamp["native_clock"]
                    != {
                        "scene_generation": 2 if i == 6 else 1,
                        "physics_steps": round(times[i] / dt),
                        "sim_time_seconds": stamp["time_s"],
                        "elapsed_steps": stamp["elapsed"],
                    }
                ):
                    raise ValueError("inconsistent native clock")
                if i in (4, 5, 6):
                    for key in reset.files:
                        if key != "stamp":
                            rows = [1] if i == 5 else [0, 1, 2]
                            np.testing.assert_array_equal(
                                frame[key][rows], reset[key][rows]
                            )
                if i == 5:
                    for row in (0, 2):
                        if np.array_equal(
                            frame["front_depth"][row], reset["front_depth"][row]
                        ):
                            raise ValueError("partial reset left stale images")
    return run


def main() -> None:
    """Record a fresh experiment or verify an existing directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument(
        "--replay", type=Path, help="binding JSON with saved appearance"
    )
    parser.add_argument("--solver", choices=("mj_warp", "steel"), default="mj_warp")
    parser.add_argument("--renderer", choices=("newton", "osmesa"), default="newton")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = (
        verify(args.out)
        if args.verify
        else record(
            args.out,
            solver=args.solver,
            renderer=args.renderer,
            seed=args.seed,
            replay=args.replay,
        )
    )
    print(
        f"Verified {len(result['samples'])} samples from {result['run']} in {args.out}"
    )


if __name__ == "__main__":
    main()
