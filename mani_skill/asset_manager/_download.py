"""Pinned HTTP transfers and selective ZIP reads for the Linux asset cache."""

from __future__ import annotations

import math
import os
import re
import stat
import time
import zipfile
import zlib
from dataclasses import dataclass
from datetime import timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import IO
from urllib.parse import urlsplit

from ._http import HTTPClient, HTTPStatus, SafeRedirect, remaining
from ._io import private_opener, safe_path, sha256_file
from .errors import CatalogError, DownloadError, IntegrityError
from .model import AssetSpec, ZipSource

_Redirect = SafeRedirect  # Keep the original import path for redirect policy checks.
_CHUNK = 1024 * 1024


@dataclass(frozen=True)
class DownloadPolicy:
    """Limits for one asset. All timeouts are in seconds.

    timeout limits idle socket operations. total_timeout covers lock waits,
    all files, origins, attempts and backoff. lock_timeout additionally caps
    cumulative contention. max_retry_after caps a single server-directed delay.
    """

    attempts: int = 3
    timeout: float = 30.0
    max_file_bytes: int = 4 * 1024**3
    max_asset_bytes: int = 16 * 1024**3
    max_zip_members: int = 50_000
    lock_timeout: float = 60.0
    total_timeout: float = 1800.0
    max_retry_after: float = 60.0

    def __post_init__(self) -> None:
        for n in (
            self.attempts,
            self.max_file_bytes,
            self.max_asset_bytes,
            self.max_zip_members,
        ):
            if type(n) is not int or n <= 0:
                raise ValueError(
                    "attempts, byte and member limits must be positive integers"
                )
        for name, value in (
            ("timeout", self.timeout),
            ("lock_timeout", self.lock_timeout),
            ("total_timeout", self.total_timeout),
            ("max_retry_after", self.max_retry_after),
        ):
            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"{name} must be positive and finite")


def copy_stream(stream: IO[bytes], path: Path, *, limit: int, deadline: float) -> int:
    written = 0
    remaining(deadline)
    with open(path, "xb", opener=private_opener) as target:
        while chunk := stream.read(_CHUNK):
            remaining(deadline)
            written += len(chunk)
            if written > limit:
                raise DownloadError(f"transfer exceeds remaining {limit} byte limit")
            target.write(chunk)
        target.flush()
        os.fsync(target.fileno())
    return written


def _retry_after(value: str | None, cap: float) -> float | None:
    if not value:
        return None
    value = value.strip()
    if re.fullmatch(r"[0-9]+", value):
        return min(float(value), cap)
    try:
        date = parsedate_to_datetime(value)
        if date.tzinfo is None:
            date = date.replace(tzinfo=timezone.utc)
        return min(max(0.0, date.timestamp() - time.time()), cap)
    except (TypeError, ValueError, OverflowError, OSError):
        return None


def _fetch(
    urls: tuple[str, ...],
    sha256: str,
    partials: Path,
    policy: DownloadPolicy,
    limit: int,
    client: HTTPClient,
) -> Path:
    """Only a verified digest is reusable. A failed full reply retires its mirror."""
    path = partials / (sha256 + ".part")
    if path.is_symlink() or (
        path.exists() and (not path.is_file() or path.stat().st_nlink != 1)
    ):
        raise IntegrityError(f"unsafe partial file {path}")
    remaining(client.deadline)
    if path.is_file():
        if path.stat().st_size > limit:
            path.unlink()
        elif sha256_file(path) == sha256:
            return path
    last = "no successful transfer"
    for url in dict.fromkeys(urls):
        host = urlsplit(url).hostname
        restarted = False
        for attempt in range(policy.attempts):
            remaining(client.deadline)
            offset = path.stat().st_size if path.is_file() else 0
            delay = min(0.1 * 2 ** min(attempt, 4), 1.0)
            try:
                resumed = client.receive(url, path, offset, policy.timeout, limit)
                actual = sha256_file(path)
                if actual == sha256:
                    return path
                path.unlink(missing_ok=True)
                last = f"{host}: expected SHA-256 {sha256}, got {actual}"
                if resumed:
                    last += " after resume"
                if not resumed or restarted:
                    break
                # A stale prefix might explain the mismatch. Allow one clean
                # restart within this mirror's original attempt budget.
                restarted = True
                delay = 0
            except HTTPStatus as exc:
                last = f"{host}: {exc}"
                if exc.code == 416 and offset:
                    path.unlink(missing_ok=True)
                elif exc.code in (429, 503):
                    retry = _retry_after(exc.retry_after, policy.max_retry_after)
                    if retry is not None:
                        delay = retry
                elif exc.code not in (408, 425) and exc.code < 500:
                    break
            except IntegrityError as exc:
                path.unlink(missing_ok=True)
                last = f"{host}: {exc}"
                if not offset:
                    break
            except (OSError, DownloadError, ValueError) as exc:
                last = f"{host}: {exc}"
            if attempt + 1 < policy.attempts:
                if delay >= remaining(client.deadline):
                    # Do not violate this origin's wait or waste the remaining
                    # time if another mirror can serve the same pinned bytes.
                    last += ": retry would exceed total timeout"
                    break
                if delay:
                    time.sleep(delay)
    remaining(client.deadline)
    raise DownloadError(f"failed to fetch SHA-256 {sha256}: {last}")


def _members(
    archive: zipfile.ZipFile, policy: DownloadPolicy
) -> dict[str, zipfile.ZipInfo]:
    if len(archive.infolist()) > policy.max_zip_members:
        raise DownloadError("ZIP member count exceeds limit")
    result: dict[str, zipfile.ZipInfo] = {}
    for info in archive.infolist():
        name = info.filename.removesuffix("/")
        try:
            safe_path(name)
        except CatalogError as exc:
            raise DownloadError(f"unsafe ZIP member {info.filename!r}") from exc
        mode = stat.S_IFMT(info.external_attr >> 16)
        if (
            name in result
            or info.orig_filename != info.filename
            or mode not in (0, stat.S_IFREG, stat.S_IFDIR)
            or info.flag_bits & 1
        ):
            raise DownloadError(f"duplicate, special or encrypted ZIP member {name!r}")
        result[name] = info
    return result


def _destination(stage: Path, name: str) -> Path:
    # Paths have been checked by the catalog. mkdir(parents=True) would
    # otherwise give intermediate directories the directory's default ACL.
    target = stage / name
    parent = stage
    for part in Path(name).parts[:-1]:
        parent /= part
        parent.mkdir(mode=0o700, exist_ok=True)
    return target


def _extract(
    spec: AssetSpec,
    source: ZipSource,
    archive: Path,
    stage: Path,
    policy: DownloadPolicy,
    deadline: float,
) -> None:
    prefix = source.prefix + "/" if source.prefix else ""
    available = policy.max_asset_bytes
    with zipfile.ZipFile(archive) as bundle:
        index = _members(bundle, policy)
        for file in spec.files:
            member = index.get(prefix + file.path)
            if member is None or member.is_dir():
                raise DownloadError(f"missing ZIP member {prefix}{file.path}")
            limit = min(available, policy.max_file_bytes)
            if member.file_size > limit:
                raise DownloadError(f"{file.path} exceeds extracted byte limit")
            # Only catalog paths are used as destinations. Never extractall().
            target = _destination(stage, file.path)
            with bundle.open(member) as stream:
                available -= copy_stream(stream, target, limit=limit, deadline=deadline)


def materialize(
    spec: AssetSpec,
    partials: Path,
    stage: Path,
    policy: DownloadPolicy,
    *,
    deadline: float,
    seed: Path | None = None,
) -> None:
    """Write an unpublished file tree. The cache verifies it before publication."""
    with HTTPClient(deadline) as client:
        if spec.archive is not None:
            archive = (
                seed
                if seed is not None
                else _fetch(
                    spec.archive.urls,
                    spec.archive.sha256,
                    partials,
                    policy,
                    policy.max_asset_bytes,
                    client,
                )
            )
            try:
                _extract(spec, spec.archive, archive, stage, policy, deadline)
            except (
                zipfile.BadZipFile,
                NotImplementedError,
                EOFError,
                zlib.error,
            ) as exc:
                raise DownloadError(f"cannot read ZIP: {exc}") from exc
            return
        available = policy.max_asset_bytes
        for file in spec.files:
            limit = min(available, policy.max_file_bytes)
            source = _fetch(file.urls, file.sha256, partials, policy, limit, client)
            target = _destination(stage, file.path)
            with source.open("rb") as stream:
                available -= copy_stream(stream, target, limit=limit, deadline=deadline)
