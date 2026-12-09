"""Models of MuJoCo Menagerie at a pinned commit, downloaded into a local cache.

Only the directories asked for are downloaded: the file list comes from GitHub's tree
API (two requests: the top level, then the directory), the files from
raw.githubusercontent.com, several at once, and every file is checked against the git
blob hash in the tree. A download that breaks off resumes where it stopped (an HTTP
range request). Nothing is stored in this repository.

The cache is ``~/.maniskill/cache/menagerie/<commit>/<directory>``; ``MS_MENAGERIE_DIR``
replaces ``~/.maniskill/cache/menagerie``.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import shutil
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

REPOSITORY = "google-deepmind/mujoco_menagerie"
COMMIT = "526cc497b73413ecd990200b926be9357c6e6b26"
"""Menagerie's main branch on 2026-12-03."""
TIMEOUT = 60.0
"""Seconds before one request is given up."""
ATTEMPTS = 8
"""Failed requests in a row, without new data, before a download is given up.
Connections to GitHub can break off mid-response."""
WORKERS = 8
"""Files downloaded at once."""
COMPLETE = ".complete"
"""Written last into a directory whose download finished."""


def cache_root() -> Path:
    """Where downloaded commits are kept."""
    configured = os.environ.get("MS_MENAGERIE_DIR")
    if configured:
        return Path(configured)
    return Path.home() / ".maniskill" / "cache" / "menagerie"


def _get(url: str) -> bytes:
    """The body of a GET request, resumed with range requests when it breaks off."""
    data = bytearray()
    failures = 0
    while True:
        headers = {"User-Agent": "maniskill-benchmarks"}
        if data:
            headers["Range"] = f"bytes={len(data)}-"
        received = len(data)
        try:
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
                if data and response.status != 206:
                    data.clear()  # The server sent the whole body again.
                while chunk := response.read(1 << 16):
                    data.extend(chunk)
            return bytes(data)
        except (OSError, http.client.HTTPException):
            failures = 0 if len(data) > received else failures + 1
            if failures >= ATTEMPTS:
                raise
            time.sleep(min(2.0**failures, 30.0))


def _tree(sha: str, recursive: bool) -> list[dict[str, Any]]:
    """The entries of a git tree of the repository."""
    url = f"https://api.github.com/repos/{REPOSITORY}/git/trees/{sha}"
    tree: dict[str, Any] = json.loads(_get(url + ("?recursive=1" if recursive else "")))
    if tree.get("truncated"):
        raise RuntimeError(f"GitHub truncated the git tree {sha} of {REPOSITORY}")
    return tree["tree"]


def _blob_sha(data: bytes) -> str:
    """The git object id of a file's contents."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def menagerie_dir(directory: str, commit: str = COMMIT) -> Path:
    """Return a Menagerie directory at ``commit``, downloading it if it is not cached.

    Raises:
        RuntimeError: If a downloaded file does not match the tree's hash, or the
            directory is not in the tree.
    """
    target = cache_root() / commit / directory
    if (target / COMPLETE).exists():
        return target
    subtree = [
        entry["sha"]
        for entry in _tree(commit, recursive=False)
        if entry["type"] == "tree" and entry["path"] == directory
    ]
    if not subtree:
        raise RuntimeError(f"{directory} is not in {REPOSITORY}@{commit}")
    prefix = f"{directory}/"
    blobs = [
        {**entry, "path": prefix + entry["path"]}
        for entry in _tree(subtree[0], recursive=True)
        if entry["type"] == "blob"
    ]
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{directory}-", dir=target.parent))

    def download(entry: dict[str, Any]) -> None:
        data = _get(
            f"https://raw.githubusercontent.com/{REPOSITORY}/{commit}/{entry['path']}"
        )
        if _blob_sha(data) != entry["sha"]:
            raise RuntimeError(f"{entry['path']} does not match its git hash")
        path = staging / entry["path"][len(prefix) :]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    try:
        with ThreadPoolExecutor(WORKERS) as pool:
            list(pool.map(download, blobs))
        (staging / COMPLETE).write_text(f"{REPOSITORY}@{commit}\n")
        if target.exists():
            shutil.rmtree(target)
        staging.rename(target)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return target
