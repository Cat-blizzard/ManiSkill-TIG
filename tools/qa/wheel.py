"""Build a release wheel and exercise its base and optional APIs outside Git."""

import argparse
import hashlib
import json
import os
import runpy
import shlex
import subprocess
import sys
import sysconfig
from importlib import metadata, util
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]


def verify_contents(wheel: Path, root: Path, tracked: set[str]) -> None:
    """Reject missing, duplicate, altered or untracked package files in a wheel."""
    if not tracked or not any(p.startswith("mani_skill/assets/") for p in tracked):
        raise ValueError("empty Git package or asset inventory")
    with ZipFile(wheel) as archive:
        names = [
            p.filename
            for p in archive.infolist()
            if not p.is_dir() and p.filename.startswith("mani_skill/")
        ]
        if len(names) != len(set(names)):
            raise ValueError("duplicate wheel members")
        if set(names) != tracked:
            raise ValueError(
                f"missing={sorted(tracked.difference(names))} "
                f"unexpected={sorted(set(names) - tracked)}"
            )
        for name in names:
            if archive.read(name) != (root / name).read_bytes():
                raise ValueError(f"wheel content differs from checkout: {name}")


def probe_install(extras: bool) -> None:
    """Run under the temporary interpreter with -I and save its observed versions."""
    import numpy as np

    import mani_skill
    from mani_skill.agents import BoxSpec
    from mani_skill.envs import make

    package = Path(sysconfig.get_path("purelib")).resolve() / "mani_skill"
    assert sys.flags.isolated and sys.prefix != sys.base_prefix
    assert Path(mani_skill.__file__).resolve() == package / "__init__.py"
    assert mani_skill.__version__ == metadata.version("mani-skill")
    # Under -I, load only the standard-library helper by absolute path. Never
    # expose the checkout to the temporary interpreter via sys.path.
    helper = runpy.run_path(str(Path(__file__).with_name("packages.py")))
    evidence: dict[str, Any] = {
        "python": sys.version,
        "import": mani_skill.__file__,
        **helper["package_evidence"](),
    }
    if extras:
        from mani_skill.envs.gymnasium import GymnasiumEnv

        raw = make(
            "PickCube-v1",
            physics_backend="newton.mj_warp:cpu",
            control_mode="pd_joint_delta_pos",
            max_episode_steps=1,
        )
        try:
            env = GymnasiumEnv(raw)
            obs, info = env.reset(seed=55)
            assert env.observation_space.contains(obs) and info["elapsed_steps"] == 0
            action = np.zeros(env.action_space.shape, dtype=np.float32)
            obs, reward, terminated, truncated, info = env.step(action)
            assert env.observation_space.contains(obs) and np.isfinite(obs).all()
            assert 0 <= reward <= 1 and terminated is info["success"]
            assert truncated is True and info["elapsed_steps"] == 1
            evidence["runtime"] = raw.get_runtime_config()
        finally:
            raw.close()
    else:
        assert util.find_spec("newton") is None and util.find_spec("gymnasium") is None
        spec = BoxSpec.create(-1, 1, shape=(2,))
        assert spec.contains([0, 1]) and not spec.contains([0, 2])
        try:
            spec.to_gymnasium()
        except ImportError as error:
            assert "mani-skill[gymnasium]" in str(error)
        else:
            raise AssertionError("converted a BoxSpec without Gymnasium")

    Path("install.json").write_text(json.dumps(evidence, allow_nan=False))


def check_wheel(out: Path, locked_deps: bool = False) -> None:
    """Keep logs and wheel evidence while discarding both temporary environments."""
    out.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"status": "failed", "locked_deps": locked_deps}
    with (out / "wheel.log").open("x") as log, TemporaryDirectory() as temp:
        work = Path(temp).resolve()
        if work.is_relative_to(ROOT):
            raise ValueError("set TMPDIR outside the checkout")
        env = os.environ.copy()
        for name in (
            "PYTHONPATH",
            "PYTHONHOME",
            "VIRTUAL_ENV",
            "UV_TARGET",
            "UV_PREFIX",
        ):
            env.pop(name, None)
        env.update(CUDA_VISIBLE_DEVICES="", MS_ASSET_DIR=str(work / "assets"))

        def run(*args: str | Path) -> None:
            """Run a logged command in the temporary directory or fail the check."""
            print(shlex.join(map(str, args)), file=log, flush=True)
            subprocess.run(
                args,
                cwd=work,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )

        try:
            run("uv", "--version")
            run(
                "uv",
                "build",
                "--wheel",
                "--no-sources",
                "--python",
                sys.executable,
                "--out-dir",
                out,
                ROOT,
            )
            (wheel,) = out.glob("*.whl")
            tracked = set(
                subprocess.check_output(
                    ["git", "ls-files", "-z", "--", "mani_skill"], cwd=ROOT, text=True
                ).split("\0")
            ) - {""}
            with wheel.open("rb") as payload:
                report["sha256"] = hashlib.file_digest(payload, "sha256").hexdigest()
            report.update(
                wheel=wheel.name,
                package_files=len(tracked),
                assets=sum(p.startswith("mani_skill/assets/") for p in tracked),
            )
            verify_contents(wheel, ROOT, tracked)
            for mode, extra in (("base", ""), ("extras", "[newton,gymnasium]")):
                python = work / mode / "bin/python"
                run("uv", "venv", "--python", sys.executable, work / mode)
                if locked_deps:
                    # An offline uv cache can have the locked wheels but lack index metadata.
                    env["UV_PROJECT_ENVIRONMENT"] = str(work / mode)
                    run(
                        "uv",
                        "sync",
                        "--project",
                        ROOT,
                        "--frozen",
                        "--no-dev",
                        "--no-install-project",
                        "--python",
                        sys.executable,
                        *(
                            ["--extra", "newton", "--extra", "gymnasium"]
                            if extra
                            else []
                        ),
                    )
                    del env["UV_PROJECT_ENVIRONMENT"]
                requirement = f"mani-skill{extra} @ {wheel.as_uri()}"
                run("uv", "pip", "install", "--python", python, requirement)
                run("uv", "pip", "check", "--python", python)
                run(python, "-I", Path(__file__).resolve(), "--probe", mode)
                report[mode] = json.loads((work / "install.json").read_text())

            run(
                work / "extras/bin/python",
                "-I",
                "-m",
                "mani_skill.examples.demo_random_action",
                "--steps",
                "1",
                "--seed",
                "41",
                "--quiet",
                "--config-out",
                work / "demo.json",
            )
            demo = json.loads((work / "demo.json").read_text())
            report["demo"] = demo
            if (
                demo["env_id"] != "PickCube-v1"
                or demo["source"]["commit"] is not None
                or demo["simulation"]["compiled"]["model_device"] != "cpu"
            ):
                raise ValueError("unexpected installed example configuration")
            report["status"] = "passed"
        except Exception as exc:
            report["error"] = str(exc)
            print(f"{exc}\nSee {out / 'wheel.log'}", file=sys.stderr)
            raise
        finally:
            (out / "wheel.json").write_text(
                json.dumps(report, allow_nan=False, indent=2) + "\n"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--locked-deps", action="store_true")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--out", type=Path, help="Fresh output directory for wheel, JSON and log"
    )
    mode.add_argument("--probe", choices=("base", "extras"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.probe:
        probe_install(args.probe == "extras")
    else:
        check_wheel(args.out.resolve(), args.locked_deps)
