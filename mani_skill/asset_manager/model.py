"""Exact identities and immutable, portable catalog records."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Self
from urllib.parse import urlsplit

from ._io import safe_path, sha256_file, tree_digest
from .errors import CatalogError

Origin = Literal["builtin", "local", "remote"]
_PART = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]*")
_SHA256 = re.compile("[0-9a-f]{64}")


def _name(value: str, label: str) -> None:
    if type(value) is not str or not _PART.fullmatch(value):
        raise CatalogError(f"invalid {label} {value!r}")


def _identifier(value: str) -> None:
    if type(value) is not str:
        raise CatalogError(f"invalid asset ID {value!r}")
    for part in value.split("/"):
        _name(part, "asset ID component")


def _text(value: str, label: str) -> None:
    if type(value) is not str or not value.strip() or not value.isprintable():
        raise CatalogError(f"invalid {label} {value!r}")


def _checksum(value: str) -> None:
    if type(value) is not str or not _SHA256.fullmatch(value):
        raise CatalogError(f"expected a lowercase SHA-256 digest, got {value!r}")


def _locations(urls: tuple[str, ...]) -> None:
    if type(urls) is not tuple:
        raise CatalogError("urls must be a tuple")
    for url in urls:
        _text(url, "URL")
        try:
            parts = urlsplit(url)
            _ = parts.port
        except ValueError as exc:
            raise CatalogError("invalid download URL") from exc
        if (
            parts.scheme not in ("https", "http")
            or not parts.hostname
            or parts.username is not None
            or parts.fragment
            or any(c.isspace() for c in url)
            or "\\" in url
        ):
            raise CatalogError(
                "expected an HTTP(S) URL without credentials or fragment"
            )


@dataclass(frozen=True, order=True)
class AssetRef:
    """One immutable selection. Versions are opaque strings, never ranges."""

    id: str
    version: str

    def __post_init__(self) -> None:
        _identifier(self.id)
        _name(self.version, "asset version")

    def __str__(self) -> str:
        return f"{self.id}@{self.version}"

    @classmethod
    def parse(cls, value: str) -> Self:
        if type(value) is not str:
            raise CatalogError("expected id@version")
        key, _, version = value.partition("@")
        return cls(key, version)


@dataclass(frozen=True)
class AssetFile:
    """An expected file. Mirrors are ordered and must yield the same bytes."""

    path: str
    sha256: str
    urls: tuple[str, ...] = ()
    role: str = "resource"

    def __post_init__(self) -> None:
        safe_path(self.path)
        _checksum(self.sha256)
        _locations(self.urls)
        _name(self.role, "file role")

    @classmethod
    def from_path(cls, root: Path, path: str, *, role: str = "resource") -> Self:
        """Pin a local file when preparing a catalog."""
        from ._io import require_file

        return cls(
            path, sha256_file(require_file(root, root / safe_path(path))), role=role
        )


@dataclass(frozen=True)
class ZipSource:
    """Pinned ZIP with an optional directory prefix, selected files only."""

    sha256: str
    urls: tuple[str, ...]
    prefix: str | None = None

    def __post_init__(self) -> None:
        _checksum(self.sha256)
        _locations(self.urls)
        if not self.urls:
            raise CatalogError("ZIP source needs at least one URL")
        if self.prefix is not None:
            safe_path(self.prefix)


@dataclass(frozen=True)
class AssetSpec:
    """One portable model, scene or data bundle.

    Supply absolute machine-specific local roots to the registry, never to
    this record. A local declaration can start with only an entry point.
    Shipped and remote records must pin every resource.
    """

    id: str
    version: str
    name: str
    kind: str
    entrypoint: str
    origin: Origin = "local"
    directory: str | None = None
    files: tuple[AssetFile, ...] = ()
    dependencies: tuple[AssetRef, ...] = ()
    archive: ZipSource | None = None
    source: str | None = None
    revision: str | None = None
    license: str | None = None
    redistribution: str | None = None
    package_dir: str | None = None
    srdf: str | None = None
    backends: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        AssetRef(self.id, self.version)
        _text(self.name, "asset name")
        _name(self.kind, "asset kind")
        safe_path(self.entrypoint)
        if self.origin not in ("local", "builtin", "remote"):
            raise CatalogError(f"unsupported origin {self.origin!r}")
        for key in ("source", "revision", "license", "redistribution"):
            value = getattr(self, key)
            if value is not None:
                _text(value, key)
        if self.package_dir is not None and self.package_dir != ".":
            safe_path(self.package_dir)
        for path in (self.directory, self.srdf):
            if path is not None:
                safe_path(path)
        if (self.package_dir or self.srdf) and not self.entrypoint.lower().endswith(
            ".urdf"
        ):
            raise CatalogError("package_dir and srdf apply only to URDF")
        if type(self.backends) is not tuple:
            raise CatalogError("backends must be a tuple")
        for backend in self.backends:
            _name(backend, "backend")
        if len(set(self.backends)) != len(self.backends):
            raise CatalogError("duplicate backend")
        if type(self.dependencies) is not tuple or any(
            type(dep) is not AssetRef for dep in self.dependencies
        ):
            raise CatalogError("dependencies must be a tuple of AssetRef")
        if len({dep.id for dep in self.dependencies}) != len(self.dependencies):
            raise CatalogError(f"duplicate dependency of {self.ref}")
        if type(self.files) is not tuple or any(
            type(f) is not AssetFile for f in self.files
        ):
            raise CatalogError("files must be a tuple of AssetFile")
        paths = {file.path for file in self.files}
        if len(paths) != len(self.files):
            raise CatalogError(f"duplicate file in {self.ref}")
        for path in paths:
            if any(parent.as_posix() in paths for parent in Path(path).parents):
                raise CatalogError(f"file and directory conflict at {path}")
        if self.files or self.origin != "local":
            for path in (self.entrypoint, self.srdf):
                if path is not None and path not in paths:
                    raise CatalogError(f"missing file pin for {self.ref}: {path}")
        if self.version.startswith("sha256-") and (
            not self.files or self.version != f"sha256-{self.tree_sha256}"
        ):
            raise CatalogError(
                f"content version does not match file pins for {self.ref}"
            )
        if self.origin == "remote":
            if self.directory is not None:
                raise CatalogError("remote assets have a managed directory")
            if self.archive is not None and type(self.archive) is not ZipSource:
                raise CatalogError("expected a ZipSource")
            if any(bool(file.urls) == bool(self.archive) for file in self.files):
                raise CatalogError(
                    "provide either URLs for every file or one ZIP source"
                )
        elif self.archive is not None or any(f.urls for f in self.files):
            raise CatalogError("only remote assets accept download URLs or archives")
        object.__setattr__(
            self, "files", tuple(sorted(self.files, key=lambda f: f.path))
        )
        object.__setattr__(self, "dependencies", tuple(sorted(self.dependencies)))
        object.__setattr__(self, "backends", tuple(sorted(self.backends)))

    @property
    def ref(self) -> AssetRef:
        return AssetRef(self.id, self.version)

    @property
    def tree_sha256(self) -> str | None:
        if not self.files:
            return None
        return tree_digest((f.path, f.sha256) for f in self.files)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Self:
        """Decode the v1 catalog representation, rejecting unknown fields."""
        if type(data) is not dict:
            raise CatalogError("each asset must be a JSON object")
        values = data.copy()
        try:
            files: list[AssetFile] = []
            for item in _array(values, "files"):
                files.append(AssetFile(**_with_urls(item)))
            deps = tuple(AssetRef(**item) for item in _array(values, "dependencies"))
            backends = tuple(_array(values, "backends"))
            if values.get("archive") is not None:
                values["archive"] = ZipSource(**_with_urls(values["archive"]))
            return cls(
                **values, files=tuple(files), dependencies=deps, backends=backends
            )
        except TypeError as exc:
            raise CatalogError(f"invalid asset fields: {exc}") from exc


def _array(values: dict[str, Any], key: str) -> list[Any]:
    raw = values.pop(key, [])
    if type(raw) not in (list, tuple):
        raise CatalogError(f"{key} must be an array")
    return list(raw)


def _with_urls(item: dict[str, Any]) -> dict[str, Any]:
    if type(item) is not dict:
        raise CatalogError("file or archive must be a JSON object")
    values = item.copy()
    values["urls"] = tuple(_array(values, "urls"))
    return values


def public_url(value: str) -> str:
    """Omit authentication and query strings from persisted HTTP(S) provenance."""
    if not value.lower().startswith(("https://", "http://")):
        return value
    try:
        parts = urlsplit(value)
    except ValueError as exc:
        raise CatalogError("invalid source URL") from exc
    return parts._replace(
        netloc=parts.netloc.rsplit("@", 1)[-1], query="", fragment=""
    ).geturl()
