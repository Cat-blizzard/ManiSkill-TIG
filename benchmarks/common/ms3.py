"""Run ManiSkill 3 tasks in their own interpreter and keep their results as reference data.

``--ms3-python`` names the interpreter of a ManiSkill 3.0.1 environment (see
``benchmarks/ms3-env``). Without it, results come from ``benchmarks/reference``. With
``--record-ms3`` the fresh results are copied there and ``MANIFEST.json`` is updated.
Motion plans run in ``benchmarks/ms3-plan-env`` (``--ms3-plan-python``): ManiSkill 3's
mplib 0.1.1 crashes with the numpy 2 of the reference environment.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from benchmarks.common.run_info import REPO, git_info, gpu_info

if TYPE_CHECKING:
    from benchmarks.report import Context

RUNNER = REPO / "benchmarks" / "ms3" / "run.py"
LOCK = REPO / "benchmarks" / "ms3-env" / "uv.lock"
PLAN_LOCK = REPO / "benchmarks" / "ms3-plan-env" / "uv.lock"
MANIFEST = "MANIFEST.json"
SIDE_FILES = (".json",)
"""Results whose task also writes ``<name>.json`` next to them keep it with them."""


def sha256(path: Path) -> str:
    """Hex sha256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_task(
    context: Context,
    task: str,
    spec: dict[str, Any],
    name: str,
    timeout: int = 3600,
    env_overrides: dict[str, str] | None = None,
    python: str | None = None,
) -> Path:
    """Run ``benchmarks/ms3/run.py TASK`` on ``spec`` and return its output path.

    Args:
        context: Report options; ``ms3_python`` must be set.
        task: Task name in ``benchmarks/ms3/run.py``.
        spec: Exported scene plus ``run`` and ``task`` parameters.
        name: Output file name inside the work folder.
        timeout: Seconds before the run is stopped.
        env_overrides: Environment variables to set for the run, such as
            ``CUDA_VISIBLE_DEVICES`` for another GPU.
        python: Interpreter to run instead of ``context.ms3_python``.

    Raises:
        RuntimeError: If the run fails; the message holds the end of its output.
    """
    python = python or context.ms3_python
    assert python is not None
    spec_path = context.work_dir / f"{name}.spec.json"
    spec_path.write_text(json.dumps(spec, allow_nan=False))
    out = context.work_dir / name
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env.update(env_overrides or {})
    # The work folder holds no mani_skill, so ManiSkill 4 cannot shadow ManiSkill 3.
    result = subprocess.run(
        [python, str(RUNNER), task, str(spec_path), str(out)],
        cwd=context.work_dir,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if result.returncode != 0:
        tail = (result.stdout + result.stderr)[-3000:]
        raise RuntimeError(f"ManiSkill 3 task {task} ({name}) failed:\n{tail}")
    return out


def ms3_versions(context: Context) -> dict[str, str]:
    """Versions of the ManiSkill 3 environment, asked once per report."""
    cached = context.notes.get("ms3_versions")
    if isinstance(cached, dict):
        return cached  # pyright: ignore[reportUnknownVariableType]
    assert context.ms3_python is not None
    code = (
        "import importlib.metadata as m, json, platform;"
        "print(json.dumps({'python': platform.python_version(), **{p: m.version(p) "
        "for p in ('mani-skill', 'sapien', 'torch', 'numpy')}}))"
    )
    result = subprocess.run(
        [context.ms3_python, "-c", code],
        cwd=context.work_dir,
        capture_output=True,
        text=True,
        check=True,
    )
    versions: dict[str, str] = json.loads(result.stdout.strip().splitlines()[-1])
    context.notes["ms3_versions"] = versions
    return versions


def load_manifest(reference_dir: Path) -> dict[str, Any]:
    """Read the stored reference catalog, or start an empty catalog."""
    path = reference_dir / MANIFEST
    if path.exists():
        return json.loads(path.read_text())
    return {"schema": 1, "files": {}}


def recording_command(argv: list[str]) -> str:
    """The report command line, with machine-specific paths left out."""
    out: list[str] = []
    hide = {
        "--ms3-python": "<ms3-python>",
        "--ms3-plan-python": "<ms3-plan-python>",
        "--out": "<out>",
    }
    skip = ""
    for arg in argv:
        if skip:
            out.append(skip)
            skip = ""
            continue
        name = arg.split("=", 1)[0]
        if name in hide and "=" in arg:
            out.append(f"{name}={hide[name]}")
        elif name in hide:
            out.append(arg)
            skip = hide[name]
        else:
            out.append(arg)
    return " ".join(["python -m benchmarks.report", *out])


def _normalize_reference_json(path: Path) -> None:
    """Use the same LF bytes on every platform before hashing a generated JSON file."""
    if path.suffix == ".json":
        data = path.read_bytes().replace(b"\r\n", b"\n")
        if data and not data.endswith(b"\n"):
            data += b"\n"
        path.write_bytes(data)


def store_reference(
    context: Context, rel: str, produced: Path, what: str, plan: bool = False
) -> None:
    """Copy a fresh result (and its side files) into the reference data and record it
    in ``MANIFEST.json``: its sha256, size, and how and where it was recorded. A plan
    (``plan``) also records the planning environment's lock."""
    manifest = load_manifest(context.reference_dir)
    files: dict[str, Any] = manifest.setdefault("files", {})
    rel = Path(rel).as_posix()
    pairs = [(rel, produced)]
    for suffix in SIDE_FILES:
        side = produced.with_suffix(suffix)
        if side.exists() and side != produced:
            pairs.append((Path(rel).with_suffix(suffix).as_posix(), side))
    git = git_info()
    gpu = {k: v for k, v in gpu_info(context.gpu).items() if k not in ("uuid", "index")}
    for name, source in pairs:
        target = context.reference_dir / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        _normalize_reference_json(target)
        files[name] = {
            "sha256": sha256(target),
            "bytes": target.stat().st_size,
            "what": what,
            "recorded_at": datetime.date.today().isoformat(),
            "ms4_commit": git["commit"]
            + (" with uncommitted changes" if git["dirty"] else ""),
            "gpu": gpu,
            "command": recording_command(sys.argv[1:]),
        }
        if plan:
            files[name]["environment"] = "ms3-plan-env"
    manifest["schema"] = 1
    manifest["ms3"] = ms3_versions(context)
    manifest["ms3_env_lock_sha256"] = sha256(LOCK)
    if plan:
        manifest["ms3_plan_env_lock_sha256"] = sha256(PLAN_LOCK)
    manifest["files"] = dict(sorted(files.items()))
    (context.reference_dir / MANIFEST).write_text(
        json.dumps(manifest, indent=1) + "\n", encoding="utf-8", newline="\n"
    )


def store_input(
    reference_dir: Path, rel: str, source: Path, what: str, origin: str
) -> None:
    """Store a file the benchmark reads as input (such as M1's joint target sequences,
    which are kept rather than regenerated) and record it in ``MANIFEST.json``."""
    manifest = load_manifest(reference_dir)
    files: dict[str, Any] = manifest.setdefault("files", {})
    rel = Path(rel).as_posix()
    target = reference_dir / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    _normalize_reference_json(target)
    files[rel] = {
        "sha256": sha256(target),
        "bytes": target.stat().st_size,
        "what": what,
        "recorded_at": datetime.date.today().isoformat(),
        "origin": origin,
    }
    manifest["files"] = dict(sorted(files.items()))
    (reference_dir / MANIFEST).write_text(
        json.dumps(manifest, indent=1) + "\n", encoding="utf-8", newline="\n"
    )


def ms3_result(
    context: Context,
    task: str,
    spec: dict[str, Any],
    rel: str,
    what: str,
    timeout: int = 3600,
    plan: bool = False,
) -> Path:
    """The ManiSkill 3 result of a task: run live (and stored with ``--record-ms3``),
    or read from the reference data.

    Args:
        context: Report options.
        task: Task name in ``benchmarks/ms3/run.py``.
        spec: Exported scene plus ``run`` and ``task`` parameters.
        rel: Path of the result inside the reference folder.
        what: One-line description for the manifest.
        timeout: Seconds before a live run is stopped.
        plan: A motion plan: it runs live only with ``--ms3-plan-python``, in that
            interpreter, and is read from the reference data otherwise.

    Raises:
        FileNotFoundError: Without ``--ms3-python`` and without stored data.
    """
    live = context.ms3_plan_python is not None if plan else context.live_ms3
    if live:
        python = context.ms3_plan_python if plan else None
        out = run_task(
            context, task, spec, rel.replace("/", "__"), timeout, None, python
        )
        if context.record_ms3:
            store_reference(context, rel, out, what, plan)
        return out
    path = context.reference_dir / rel
    if not path.exists():
        raise FileNotFoundError(
            f"no stored ManiSkill 3 result {rel}; run with --ms3-python to produce it"
        )
    return path
