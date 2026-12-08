"""Identify the benchmark checkout and the code imported by each physics worker."""

import hashlib
import json
import os
import platform
import subprocess
import sys
from importlib import metadata, util
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit


def _git(directory, *args):
    try:
        proc = subprocess.run(
            ["git", "-C", str(directory), *args], capture_output=True, check=False
        )
    except FileNotFoundError:
        return None
    return (
        proc.stdout.decode("utf-8", errors="replace").rstrip("\r\n")
        if proc.returncode == 0
        else None
    )


def repo_revision(path):
    """Read local revision and dirty flags, with nulls for a non-checkout."""
    path = Path(path).resolve()
    directory = path if path.is_dir() else path.parent
    info = dict(root=None, commit=None, dirty=None, tracked_dirty=None, untracked=None)
    root = _git(directory, "rev-parse", "--show-toplevel")
    if root is None:
        return info
    # A wheel in a checkout-local .venv does not belong to that checkout.
    if (
        path.is_file()
        and _git(directory, "ls-files", "--error-unmatch", "--", path.name) is None
    ):
        return info
    info.update(root=root, commit=_git(root, "rev-parse", "--verify", "HEAD"))
    status = _git(
        root,
        "status",
        "--porcelain=v1",
        "-z",
        "--untracked-files=normal",
        "--no-renames",
    )
    if status is not None:
        entries = [entry for entry in status.split("\0") if entry]
        info.update(
            dirty=bool(entries),
            tracked_dirty=any(not entry.startswith("?? ") for entry in entries),
            untracked=any(entry.startswith("?? ") for entry in entries),
        )
    return info


def _distribution_source(module_path, distribution):
    source = repo_revision(module_path)
    source.update(
        path=str(module_path),
        init_sha256=hashlib.sha256(module_path.read_bytes()).hexdigest(),
    )
    owns_file = distribution is not None and (
        Path(distribution.locate_file("mani_skill/__init__.py")).resolve()
        == module_path
    )
    if source["root"] is not None:
        source["kind"] = "git_checkout"
    elif owns_file:
        source["kind"] = "installed_distribution"
    else:
        source["kind"] = "source_tree"

    if distribution is not None:
        install = {"version": distribution.version, "owns_imported_init": owns_file}
        record = distribution.read_text("RECORD")
        if record is not None:
            install["record_sha256"] = hashlib.sha256(record.encode()).hexdigest()
        direct = distribution.read_text("direct_url.json")
        if direct:
            details = json.loads(direct)
            url = urlsplit(details["url"])
            details["url"] = urlunsplit(
                (url.scheme, url.netloc.rsplit("@", 1)[-1], url.path, "", "")
            )
            install["direct_url"] = details
        source["installed_distribution"] = install
    return source


def runtime_provenance(backend):
    """Describe the native runtime from inside the interpreter running the backend."""
    dependencies = {
        "newton": ("newton", "mujoco", "mujoco-warp", "warp-lang"),
        "physx": ("sapien", "torch", "gymnasium"),
    }
    packages = {}
    distribution = None
    for name in ("mani-skill", "numpy", *dependencies[backend]):
        try:
            dist = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            if name == "mani-skill":
                continue  # MS4 can run straight from source.
            raise
        packages[name] = dist.version
        if name == "mani-skill":
            distribution = dist
    spec = util.find_spec("mani_skill")
    if spec is None or spec.origin is None:
        raise RuntimeError("Cannot identify the imported mani_skill module")
    return {
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "packages": packages,
        "mani_skill_source": _distribution_source(
            Path(spec.origin).resolve(), distribution
        ),
        "host": {
            "name": platform.node(),
            "platform": platform.platform(),
            "machine": platform.machine(),
        },
        "device_environment": {
            key: os.environ[key]
            for key in (
                "CUDA_VISIBLE_DEVICES",
                "CUDA_DEVICE_ORDER",
                "NVIDIA_VISIBLE_DEVICES",
            )
            if key in os.environ
        },
    }
