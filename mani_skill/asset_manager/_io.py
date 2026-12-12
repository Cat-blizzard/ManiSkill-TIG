"""Shared, side-effect-free validation and content digests."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .errors import CatalogError, MissingResourceError, ResourceError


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


def parse_json(text: str) -> dict[str, Any]:
    try:
        data: dict[str, Any] = json.loads(
            text, object_pairs_hook=_unique, parse_constant=_invalid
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


def within(root: Path, path: Path) -> Path:
    """Check the real location as well as lexical containment."""
    try:
        absolute = path.resolve()
        if not absolute.is_relative_to(root.resolve()):
            raise ResourceError(f"{path} escapes asset root {root}")
    except (OSError, RuntimeError) as exc:
        raise ResourceError(f"cannot resolve {path}: {exc}") from exc
    return absolute


def require_file(root: Path, path: Path) -> Path:
    target = within(root, path)
    if not target.is_file():
        raise MissingResourceError(f"required file is missing or not regular: {path}")
    return target


def sha256_file(path: Path) -> str:
    """Hash a regular file without reading an entire model into memory."""
    try:
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    except OSError as exc:
        raise ResourceError(f"cannot read {path}: {exc}") from exc


def tree_digest(files: Iterable[tuple[str, str]]) -> str:
    """Hash sorted [relative path, SHA-256] pairs. No host paths or timestamps."""
    return digest(sorted(files))
