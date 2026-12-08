"""Run M2 paired benchmarks in their native MS3 and MS4 Python environments."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DRAWER = ROOT / "tools/drawer_limit"
sys.path.insert(0, str(DRAWER))
from drawer_report import collect, write_report  # noqa: E402
from protocol import load_protocol  # noqa: E402
from run_provenance import repo_revision  # noqa: E402


def save_manifest(directory, manifest):
    pending = directory / "manifest.tmp"
    pending.write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    pending.replace(directory / "manifest.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["drawer"])
    parser.add_argument(
        "--output", type=Path, default=ROOT / "benchmark_results/m2/drawer-direct"
    )
    parser.add_argument("--ms3-python", default=os.environ.get("MS3_PYTHON"))
    parser.add_argument(
        "--ms4-python", default=os.environ.get("MS4_PYTHON", sys.executable)
    )
    args = parser.parse_args()
    interpreters = {}
    for key in ("ms3", "ms4"):
        value = getattr(args, key + "_python")
        found = shutil.which(value) if value else None
        if not found:
            parser.error(
                f"Set --{key}-python or {key.upper()}_PYTHON to its Python executable"
            )
        # Resolving symlinks here would bypass virtual environments on Linux.
        interpreters[key] = os.path.abspath(found)

    args.output.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    run = Path(
        tempfile.mkdtemp(
            dir=args.output.resolve(), prefix=now.strftime("run-%Y%m%dT%H%M%SZ-")
        )
    )
    protocol = run / "protocol.json"
    shutil.copyfile(DRAWER / "drawer-direct.json", protocol)
    newton = run / "newton"
    native = run / "physx"
    manifest = {
        "status": "running",
        "started_utc": now.isoformat(),
        "benchmark_source": repo_revision(ROOT),
        "protocol": load_protocol(protocol),
        "protocol_sha256": hashlib.sha256(protocol.read_bytes()).hexdigest(),
        "source_sha256": {
            path.relative_to(ROOT).as_posix(): hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
            for path in (
                Path(__file__).resolve(),
                ROOT / "tools/m2/drawer_report.py",
                DRAWER / "protocol.py",
                DRAWER / "run_provenance.py",
                DRAWER / "compare.py",
                DRAWER / "sweep.py",
                DRAWER / "physx_reference.py",
                ROOT / "tests/sim/newton/test_drawer_cabinet.py",
            )
        },
        "commands": [],
    }
    save_manifest(run, manifest)
    print(f"Run directory: {run}", flush=True)

    def launch(label, env_name, script, arguments):
        cmd = [
            interpreters[env_name],
            str(DRAWER / script),
            *map(str, arguments),
            "--protocol-file",
            str(protocol),
        ]
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        if env_name == "ms4":
            env["PYTHONPATH"] = str(ROOT)
        log = run / f"{label}.log"
        entry = {"label": label, "argv": cmd, "log": log.name}
        manifest["commands"].append(entry)
        save_manifest(run, manifest)
        print(f"Running {label}", flush=True)
        with log.open("wb") as stream:
            result = subprocess.run(
                cmd, cwd=run, env=env, stdout=stream, stderr=subprocess.STDOUT
            )
        entry["exit_code"] = result.returncode
        if result.returncode:
            raise RuntimeError(f"{label} exited {result.returncode}; see {log}")

    try:
        launch(
            "newton-cpu",
            "ms4",
            "sweep.py",
            ["--out", newton, "--device", "cpu", "--configs", "default", "1e6-zeta1"],
        )
        for backend, worlds in (("physx_cpu", 1), ("physx_cuda", 1024)):
            launch(
                backend,
                "ms3",
                "physx_reference.py",
                [
                    newton / "drawer_cabinet.urdf",
                    native,
                    "--backend",
                    backend,
                    "--num-envs",
                    worlds,
                    "--direct-only",
                ],
            )
        manifest["results"] = collect(run, manifest["protocol"])
        write_report(run, manifest)
    except Exception as error:
        manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
        save_manifest(run, manifest)
        raise
    manifest.update(
        status="complete", finished_utc=datetime.now(timezone.utc).isoformat()
    )
    save_manifest(run, manifest)
    print(run / "report.md")


if __name__ == "__main__":
    main()
