"""Pinned HTTP transfers and selective ZIP reads for the Linux asset cache."""

from __future__ import annotations

import http.client
import math
import os
import re
import stat
import time
import urllib.error
import urllib.request
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any
from urllib.parse import urlsplit

from ._io import safe_path, sha256_file
from .errors import CatalogError, DownloadError, IntegrityError
from .model import AssetSpec, ZipSource

_CHUNK = 1024 * 1024
_RANGE = re.compile(r"bytes ([0-9]{1,20})-([0-9]{1,20})/([0-9]{1,20})")


@dataclass(frozen=True)
class DownloadPolicy:
    """Bounded attempts per mirror and byte limits, including extracted files."""

    attempts: int = 3
    timeout: float = 30.0
    max_file_bytes: int = 4 * 1024**3
    max_asset_bytes: int = 16 * 1024**3
    max_zip_members: int = 50_000
    lock_timeout: float = 60.0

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
        ):
            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"{name} must be positive and finite")


class _Redirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        target = urlsplit(newurl)
        if (
            target.scheme not in ("http", "https")
            or target.username is not None
            or (req.type == "https" and target.scheme != "https")
        ):
            raise DownloadError("disallowed download redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def copy_stream(
    stream: IO[bytes], path: Path, *, limit: int, append: bool = False
) -> int:
    written = 0
    with path.open("ab" if append else "wb") as target:
        while chunk := stream.read(_CHUNK):
            written += len(chunk)
            if written > limit:
                raise DownloadError(f"transfer exceeds remaining {limit} byte limit")
            target.write(chunk)
        target.flush()
        os.fsync(target.fileno())
    return written


def _receive(url: str, path: Path, offset: int, timeout: float, limit: int) -> None:
    headers = {"Accept-Encoding": "identity", "User-Agent": "ManiSkill-AssetManager/1"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    request = urllib.request.Request(url, headers=headers)
    opener = urllib.request.build_opener(_Redirect)
    with opener.open(request, timeout=timeout) as response:
        size = response.headers.get("Content-Length")
        if size is not None and not re.fullmatch(r"[0-9]{1,20}", size):
            raise DownloadError("invalid Content-Length")
        expected = int(size) if size is not None else None
        if response.headers.get("Content-Encoding", "identity").lower() != "identity":
            raise DownloadError("unexpected encoded response")
        if response.status == 206:
            match = _RANGE.fullmatch(response.headers.get("Content-Range", ""))
            if not match or not offset:
                raise IntegrityError("unexpected or invalid Content-Range")
            start, end, total = map(int, match.groups())
            if (
                start != offset
                or end < start
                or end + 1 != total
                or (expected is not None and expected != total - offset)
            ):
                raise IntegrityError(f"inconsistent Content-Range for offset {offset}")
            expected = total - offset
        elif response.status == 200:
            # An origin may ignore Range. Restart from byte zero in that case.
            offset = 0
        else:
            raise DownloadError(f"unexpected HTTP status {response.status}")
        if expected is not None and offset + expected > limit:
            raise DownloadError(f"download exceeds {limit} byte limit")
        n = copy_stream(response, path, limit=limit - offset, append=bool(offset))
        if expected is not None and n != expected:
            raise DownloadError(
                f"interrupted transfer: expected {expected} bytes, received {n}"
            )


def _fetch(
    urls: tuple[str, ...],
    sha256: str,
    partials: Path,
    policy: DownloadPolicy,
    limit: int,
) -> Path:
    """Retain interrupted transfers across calls. Only a verified digest is reusable."""
    path = partials / (sha256 + ".part")
    if path.is_symlink() or (
        path.exists() and (not path.is_file() or path.stat().st_nlink != 1)
    ):
        raise IntegrityError(f"unsafe partial file {path}")
    if path.is_file():
        if path.stat().st_size > limit:
            path.unlink()
        elif sha256_file(path) == sha256:
            return path
    last = "no successful transfer"
    for url in urls:
        host = urlsplit(url).hostname
        for attempt in range(policy.attempts):
            offset = path.stat().st_size if path.is_file() else 0
            try:
                _receive(url, path, offset, policy.timeout, limit)
                actual = sha256_file(path)
                if actual != sha256:
                    raise IntegrityError(f"expected SHA-256 {sha256}, got {actual}")
                return path
            except urllib.error.HTTPError as exc:
                exc.close()
                last = f"{host}: HTTP {exc.code}"
                if exc.code == 416 and offset:
                    path.unlink(missing_ok=True)
                elif exc.code not in (408, 425, 429) and exc.code < 500:
                    break
            except IntegrityError as exc:
                path.unlink(missing_ok=True)
                last = f"{host}: {exc}"
            except (
                OSError,
                http.client.HTTPException,
                DownloadError,
                ValueError,
            ) as exc:
                last = f"{host}: {exc}"
            if attempt + 1 < policy.attempts:
                time.sleep(min(0.1 * 2 ** min(attempt, 4), 1.0))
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


def _extract(
    spec: AssetSpec,
    source: ZipSource,
    archive: Path,
    stage: Path,
    policy: DownloadPolicy,
) -> None:
    prefix = source.prefix + "/" if source.prefix else ""
    remaining = policy.max_asset_bytes
    with zipfile.ZipFile(archive) as bundle:
        index = _members(bundle, policy)
        for file in spec.files:
            member = index.get(prefix + file.path)
            if member is None or member.is_dir():
                raise DownloadError(f"missing ZIP member {prefix}{file.path}")
            limit = min(remaining, policy.max_file_bytes)
            if member.file_size > limit:
                raise DownloadError(f"{file.path} exceeds extracted byte limit")
            # Only catalog paths are used as destinations. Never extractall().
            target = stage / file.path
            target.parent.mkdir(parents=True, exist_ok=True)
            with bundle.open(member) as stream:
                remaining -= copy_stream(stream, target, limit=limit)


def materialize(
    spec: AssetSpec,
    partials: Path,
    stage: Path,
    policy: DownloadPolicy,
    *,
    seed: Path | None = None,
) -> None:
    """Write an unpublished file tree. The cache verifies it before publication."""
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
            )
        )
        try:
            _extract(spec, spec.archive, archive, stage, policy)
        except (zipfile.BadZipFile, NotImplementedError, EOFError, zlib.error) as exc:
            raise DownloadError(f"cannot read ZIP: {exc}") from exc
        return
    remaining = policy.max_asset_bytes
    for file in spec.files:
        limit = min(remaining, policy.max_file_bytes)
        source = _fetch(file.urls, file.sha256, partials, policy, limit)
        target = stage / file.path
        target.parent.mkdir(parents=True, exist_ok=True)
        with source.open("rb") as stream:
            remaining -= copy_stream(stream, target, limit=limit)
