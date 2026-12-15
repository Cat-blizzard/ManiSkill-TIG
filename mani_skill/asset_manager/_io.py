"""Shared, side-effect-free validation and content digests."""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .errors import CatalogError, MissingResourceError, ResourceError


def private_opener(path: str, flags: int) -> int:
    """Create cache files with private permissions even under inherited ACLs."""
    return os.open(path, flags | os.O_NOFOLLOW, 0o600)


def canonical(value: object) -> str:
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":"))


def digest(value: object) -> str:
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise CatalogError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _invalid(value: str) -> None:
    raise CatalogError(f"invalid JSON constant {value}")


def _number(token: str) -> float:
    result = float(token)
    if not math.isfinite(result):
        raise CatalogError(f"nonfinite number {token}")
    return result


def parse_json(text: str) -> dict[str, Any]:
    try:
        data: dict[str, Any] = json.loads(
            text,
            object_pairs_hook=_unique,
            parse_constant=_invalid,
            parse_float=_number,
        )
    except (ValueError, RecursionError) as exc:
        raise CatalogError(f"invalid JSON: {exc}") from exc
    if type(data) is not dict:
        raise CatalogError("expected a JSON object")
    return data


def read_json(path: Path) -> dict[str, Any]:
    try:
        return parse_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CatalogError(f"{path}: {exc}") from exc


def safe_path(value: str) -> str:
    """A portable, nonempty, normalized relative path in a catalog or archive."""
    if (
        type(value) is not str
        or not value.isprintable()
        or "\\" in value
        or ":" in value
        or any(piece in ("", ".", "..") for piece in value.split("/"))
    ):
        raise CatalogError(f"expected a safe relative path, got {value!r}")
    return value


def real_path(path: Path) -> Path:
    try:
        return path.resolve()
    except (OSError, RuntimeError) as exc:
        raise ResourceError(f"cannot resolve {path}: {exc}") from exc


def within_resolved(base: Path, path: Path) -> Path:
    """Check each real target against a root resolved once per scan."""
    absolute = real_path(path)
    if not absolute.is_relative_to(base):
        raise ResourceError(f"{path} escapes asset root {base}")
    return absolute


def within(root: Path, path: Path) -> Path:
    return within_resolved(real_path(root), path)


def require_file(root: Path, path: Path, *, resolved_root: bool = False) -> Path:
    target = within_resolved(root, path) if resolved_root else within(root, path)
    if not target.is_file():
        raise MissingResourceError(f"required file is missing or not regular: {path}")
    return target


def sha256_file(path: Path) -> str:
    """Hash a regular file without reading an entire model into memory."""
    return hash_and_size(path)[0]


def hash_and_size(path: Path, *, resolved_root: Path | None = None) -> tuple[str, int]:
    """Bind size and hash to the same verified regular file."""
    try:
        target = path if resolved_root is None else within_resolved(resolved_root, path)
        if not target.is_file():
            raise MissingResourceError(f"not a regular file: {path}")
        # Open the checked target, then recheck the original logical binding.
        with target.open("rb") as stream:
            before = os.fstat(stream.fileno())
            result = hashlib.file_digest(stream, "sha256").hexdigest()
            after = path.stat()
            if (
                not os.path.samestat(before, after)
                or (path != target and real_path(path) != target)
                or before.st_size != after.st_size
                or before.st_mtime_ns != after.st_mtime_ns
                or before.st_ctime_ns != after.st_ctime_ns
            ):
                raise ResourceError(f"file changed while hashing: {path}")
            return result, before.st_size
    except MissingResourceError:
        raise
    except OSError as exc:
        raise ResourceError(f"cannot read {path}: {exc}") from exc


def tree_digest(files: Iterable[tuple[str, str]]) -> str:
    """Hash sorted [relative path, SHA-256] pairs. No host paths or timestamps."""
    return digest(sorted(files))
