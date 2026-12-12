"""Record the files observed during PickCube construction and a separate runtime report.

Run from the repository root with the Newton dependencies installed.

    python -m examples.assets.record_pickcube --out /tmp/ms4-pickcube
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mani_skill.asset_manager import AssetRecorder, verify_manifest
from mani_skill.envs import make


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--backend",
        choices=("newton.mj_warp", "newton.steel"),
        default="newton.mj_warp",
    )
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()
    recorder = AssetRecorder()
    env = recorder.build_environment(
        lambda: make(
            "PickCube-v1", physics_backend=f"{args.backend}:cpu", obs_mode="none"
        ),
        "panda",
        "table",
    )
    try:
        env.reset(seed=args.seed)
        env.step(None)
        runtime = env.get_runtime_config()
        report = {"seed": args.seed, "control_steps": 1, "runtime": runtime}
        args.out.mkdir(exist_ok=True, parents=True)
        manifest = args.out / "assets.json"
        recorder.save(manifest)
        report["asset_manifest_sha256"] = recorder.manifest()["manifest_sha256"]
        (args.out / "runtime.json").write_text(
            json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        verify_manifest(manifest).require_match()
        print(f"Verified assets for {runtime['env_id']} in {manifest}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
