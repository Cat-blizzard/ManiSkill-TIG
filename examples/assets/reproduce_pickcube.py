"""Reproduce PickCube with two independent CPU processes and a private negative control.

    python -m examples.assets.reproduce_pickcube --out /tmp/new-pickcube-run
    python -m examples.assets.reproduce_pickcube --out /tmp/new-pickcube-run --verify

Add --vision for the joint checkout. Choose --trace-reads for Linux strace
or --trace-mesh-reads for a digest of actual Trimesh binary stream reads.
The output directory must be new. Verification is offline and read-only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from examples.assets._pickcube_checks import compare, require
from examples.assets.linux_reads import trace_python
from mani_skill import PACKAGE_DIR
from mani_skill.asset_manager import (
    AssetCache,
    AssetManager,
    AssetRegistry,
    sha256_file,
    verify_run,
)
from mani_skill.asset_manager._io import canonical, digest, read_json
from mani_skill.asset_manager._snapshot import write_atomic

Record = dict[str, Any]


def _launch(
    folder: Path,
    package: Path,
    scratch: Path,
    args: argparse.Namespace,
    reference: Path | None = None,
) -> None:
    folder.mkdir()
    params = [
        "-m",
        "examples.assets._capture_pickcube",
        "--package",
        str(package),
        "--backend",
        args.backend,
        "--seed",
        str(args.seed),
    ]
    if args.vision:
        params.append("--vision")
    if reference is not None:
        params.extend(["--reference", str(reference)])
    examples = Path(__file__).resolve().parents[2]
    search = [str(package.parent), str(examples)]
    # Preserve optional third-party paths, excluding other ManiSkill checkouts.
    for value in os.environ.get("PYTHONPATH", "").split(os.pathsep):
        if value and not (Path(value) / "mani_skill").exists():
            search.append(str(Path(value).resolve()))
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(search),
        "PYTHONDONTWRITEBYTECODE": "1",
        "MS_ASSET_OFFLINE": "1",
        "MS_ASSET_DIR": str(scratch / "local"),
        "MS_ASSET_CACHE": str(scratch / "cache"),
        "CUDA_VISIBLE_DEVICES": "",
    }
    if args.trace_mesh_reads:
        params.append("--trace-mesh-reads")
    if args.trace_reads:
        params.append("--traced")
        status = trace_python(params, cwd=folder, env=env)
        if status != 0:
            raise RuntimeError(f"traced {folder.name} process exited with {status}")
    else:
        subprocess.run([sys.executable, *params], cwd=folder, env=env, check=True)


def _negative(private: Path, reference: Path) -> Record:
    """Corrupt only an independently copied, non-linked table in a fresh scratch tree."""
    registry = AssetRegistry(
        AssetRegistry.builtin().list(), package_root=private / "mani_skill/assets"
    )
    manager = AssetManager(
        registry, cache=AssetCache(private / "negative-cache", offline=True)
    )
    target = manager.resolve("table")
    source = AssetManager().resolve("table")
    require(
        target.resolve().is_relative_to(private.resolve())
        and not target.is_symlink()
        and target.stat().st_nlink == 1
        and not target.samefile(source),
        "negative control requires a private, independent table copy",
    )
    verify_run(reference, manager).require_match()
    before = sha256_file(target)
    # copytree preserves read-only modes. Only the independent scratch copy may change.
    target.chmod(0o600, follow_symlinks=False)
    with target.open("r+b") as stream:
        stream.seek(-1, os.SEEK_END)
        last = stream.read(1)
        stream.seek(-1, os.SEEK_END)
        stream.write(bytes([last[0] ^ 1]))
    after = sha256_file(target)
    result = verify_run(reference, manager)
    diagnostics = " ".join(result.errors)
    require(
        not result.ok
        and before in diagnostics
        and after in diagnostics
        and "table.glb" in diagnostics,
        "changed table was not correctly diagnosed",
    )
    verify_run(reference).require_match()
    return {
        "path": "table.glb",
        "expected_sha256": before,
        "changed_sha256": after,
        "errors": list(result.errors),
    }


def reproduce(args: argparse.Namespace) -> Record:
    out = args.out.resolve()
    require(args.seed >= 0, "expected nonnegative seed")
    require(not out.is_relative_to(PACKAGE_DIR), "write results outside the package")
    out.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(prefix="ms4-copy-") as temp:
        private = Path(temp).resolve()
        require(
            not private.is_relative_to(PACKAGE_DIR),
            "choose a TMPDIR outside the package",
        )
        source = out / "original"
        _launch(source, PACKAGE_DIR, private / "first", args)
        package = private / "mani_skill"
        shutil.copytree(
            PACKAGE_DIR,
            package,
            symlinks=True,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        require(
            not (package / "assets").samefile(PACKAGE_DIR / "assets"),
            "relocated package shares the original asset directory",
        )
        ref = source / "run.json"
        _launch(out / "relocated", package, private / "second", args, ref)
        result = compare(out)
        result["negative_control"] = _negative(private, ref)
    result["comparison_sha256"] = digest(result)
    write_atomic(out / "comparison.json", result)
    return result


def verify(folder: Path) -> Record:
    """Verify both records and samples without constructing a task or editing a file."""
    record = read_json(folder / "comparison.json")
    saved = record.pop("comparison_sha256")
    require(digest(record) == saved, "comparison checksum mismatch")
    control = record.pop("negative_control")
    require(canonical(record) == canonical(compare(folder)), "replay summary mismatch")
    # Reconstruct the test mutation entirely in memory. A distinct arbitrary
    # checksum is not sufficient evidence of this specific negative control.
    content = bytearray(AssetManager().resolve("table").read_bytes())
    expected = hashlib.sha256(content).hexdigest()
    content[-1] ^= 1
    changed = hashlib.sha256(content).hexdigest()
    diagnostics = " ".join(control["errors"])
    require(
        control["expected_sha256"] == expected
        and control["changed_sha256"] == changed
        and control["path"] == "table.glb"
        and "table.glb" in diagnostics
        and expected in diagnostics
        and changed in diagnostics,
        "invalid negative control",
    )
    return {**record, "negative_control": control, "comparison_sha256": saved}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--backend",
        choices=("newton.mj_warp", "newton.steel"),
        default="newton.mj_warp",
    )
    parser.add_argument("--seed", type=int, default=137)
    parser.add_argument("--vision", action="store_true")
    trace = parser.add_mutually_exclusive_group()
    trace.add_argument("--trace-reads", action="store_true")
    trace.add_argument(
        "--trace-mesh-reads",
        action="store_true",
        help="observe complete Trimesh read() streams in each private child",
    )
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = verify(args.out) if args.verify else reproduce(args)
    print(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "backend",
                    "vision",
                    "resources",
                    "all_arrays_exact",
                    "max_abs_state_error",
                    "comparison_sha256",
                )
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
