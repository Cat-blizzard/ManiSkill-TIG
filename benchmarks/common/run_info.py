"""Describe the code, packages and GPU a benchmark ran with, for the report header."""

from __future__ import annotations

import importlib.metadata
import os
import platform
import subprocess
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
PACKAGES = ("newton", "warp-lang", "mujoco", "mujoco-warp", "numpy", "mani_skill")


def _git(*args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(REPO), *args], capture_output=True, text=True, check=False
    )
    return result.stdout.strip()


def git_info() -> dict[str, Any]:
    """Return the commit, branch and whether tracked files have uncommitted changes."""
    return {
        "commit": _git("rev-parse", "--short=12", "HEAD"),
        "branch": _git("branch", "--show-current"),
        "dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
    }


def package_versions() -> dict[str, str]:
    """Return the installed versions of the packages the results depend on."""
    versions = {"python": platform.python_version()}
    for name in PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "missing"
    return versions


def nvidia_smi(query: str, *, target: str = "--query-gpu") -> list[list[str]]:
    """Run ``nvidia-smi`` with a CSV query and return its rows, or [] without a GPU."""
    try:
        result = subprocess.run(
            ["nvidia-smi", f"{target}={query}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        return []
    return [
        [cell.strip() for cell in line.split(",")]
        for line in result.stdout.splitlines()
        if line.strip()
    ]


def visible_gpu_index() -> int | None:
    """Return the physical index of the first GPU this process can see."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None or visible == "":
        return 0 if nvidia_smi("index") else None
    first = visible.split(",")[0].strip()
    return int(first) if first.isdigit() else None


def gpu_info(index: int | None = None) -> dict[str, Any]:
    """Return the model, driver and memory of a GPU (by default the visible one)."""
    index = visible_gpu_index() if index is None else index
    if index is None:
        return {}
    rows = nvidia_smi("index,name,driver_version,memory.total,uuid")
    for row in rows:
        if row[0] == str(index):
            return {
                "index": index,
                "name": row[1],
                "driver": row[2],
                "memory_mib": int(row[3]),
                "uuid": row[4],
            }
    return {}


def gpu_load(index: int) -> dict[str, Any]:
    """Return the utilization of a GPU and the other processes on it."""
    info = gpu_info(index)
    if not info:
        return {}
    util = 0
    for row in nvidia_smi("index,utilization.gpu"):
        if row[0] == str(index):
            util = int(row[1])
    processes = [
        {"pid": int(row[1]), "memory_mib": int(row[2])}
        for row in nvidia_smi("gpu_uuid,pid,used_memory", target="--query-compute-apps")
        if row[0] == info["uuid"] and int(row[1]) != os.getpid()
    ]
    return {"utilization": util, "processes": processes}
