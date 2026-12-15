"""Canonical JSON for an asset experiment. The document carries no local bindings."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import tempfile
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

from mani_skill import PACKAGE_DIR, __version__

from ._io import digest
from .errors import ManifestError
from .manager import ResolvedAsset
from .model import public_url
from .resources import ResourceGraph

MANIFEST_SCHEMA = "maniskill.asset-experiment/v1"
Record = dict[str, Any]


def framework() -> Record:
    """Do not attribute a wheel install to the caller's Git checkout."""
    root = PACKAGE_DIR.parent
    result: Record = {"version": __version__, "commit": None, "package_dirty": None}
    if (root / ".git").exists():

        def git(*args: str) -> str:
            return subprocess.check_output(
                ["git", "--no-optional-locks", *args],
                cwd=root,
                timeout=5,
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()

        try:
            result["commit"] = git("rev-parse", "--verify", "HEAD")
            result["package_dirty"] = bool(
                git("status", "--porcelain", "--", "mani_skill")
            )
        except (subprocess.SubprocessError, OSError):
            pass
    return result


def record(asset: ResolvedAsset, graph: ResourceGraph) -> Record:
    spec = asset.spec
    source = spec.source
    urls = {
        file.path: [public_url(u) for u in file.urls]
        for file in spec.files
        if file.urls
    }
    archive = spec.archive
    return {
        "id": spec.id,
        "version": spec.version,
        "origin": spec.origin,
        "kind": spec.kind,
        "name": spec.name,
        "entrypoint": graph.entrypoint,
        "package_dir": spec.package_dir,
        "srdf": spec.srdf,
        "source": public_url(source) if source else None,
        "revision": spec.revision,
        "license": spec.license,
        "redistribution": spec.redistribution,
        "backends": list(spec.backends),
        "file_urls": urls,
        "archive": {
            "sha256": archive.sha256,
            "prefix": archive.prefix,
            "urls": [public_url(u) for u in archive.urls],
        }
        if archive
        else None,
        "dependencies": [str(dep) for dep in spec.dependencies],
        "files": [
            {"path": f.path, "sha256": f.sha256, "size": f.size, "roles": list(f.roles)}
            for f in graph.files
        ],
        "references": [asdict(r) for r in graph.references],
        "tree_sha256": graph.tree_sha256,
    }


def document(context: Record, records: list[Record], uses: list[Record]) -> Record:
    data: Record = {
        "schema": MANIFEST_SCHEMA,
        "framework": context,
        "assets": records,
        "uses": uses,
    }
    data["manifest_sha256"] = digest(data)
    return data


def _output_mode(target: Path, fd: int) -> int:
    """Keep existing read/write bits. Newly shared reports follow the caller's umask."""
    shared = os.getenv("MS_ASSET_SHARED_OUTPUTS", "0").lower()
    if shared not in {"0", "1", "true", "false", "yes", "no"}:
        raise ManifestError("set MS_ASSET_SHARED_OUTPUTS to 1 or 0")
    try:
        original = target.lstat()
    except FileNotFoundError:
        if shared in {"1", "true", "yes"}:
            # Reading Linux's thread status avoids changing the process-wide
            # mask while other threads create files. Fail closed without procfs.
            try:
                for line in Path("/proc/thread-self/status").read_bytes().splitlines():
                    if line.startswith(b"Umask:"):
                        return 0o666 & ~int(line.partition(b":")[2], 8)
            except (OSError, ValueError):
                pass
        return 0o600
    if not stat.S_ISREG(original.st_mode):
        raise ManifestError(f"expected a regular output file: {target}")
    temp = os.fstat(fd)
    if original.st_uid != temp.st_uid:
        raise ManifestError(f"refusing to change output owner: {target}")
    if original.st_gid != temp.st_gid:
        os.fchown(fd, -1, original.st_gid)
    return original.st_mode & 0o666


@contextmanager
def atomic_output(target: Path) -> Generator[int, None, None]:
    """Yield a borrowed descriptor. Close the writing stream before leaving."""
    pending: Path | None = None
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=target.parent,
            prefix=".assets-",
            delete=False,
        ) as stream:
            pending = Path(stream.name)
            fd = stream.fileno()
            yield fd
            os.fchmod(fd, _output_mode(target, fd))
            os.fsync(fd)
        os.replace(pending, target)
        pending = None
        fd = os.open(target.parent, os.O_DIRECTORY | os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except (OSError, ValueError) as exc:
        raise ManifestError(f"cannot write {target}: {exc}") from exc
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)


def write_atomic(target: Path, data: Record) -> None:
    """Keep the previous experiment intact if a write fails before replacement."""
    with (
        atomic_output(target) as fd,
        open(fd, "w", encoding="utf-8", closefd=False) as stream,
    ):
        json.dump(
            data,
            stream,
            indent=2,
            sort_keys=True,
            allow_nan=False,
            ensure_ascii=False,
        )
        stream.write("\n")
