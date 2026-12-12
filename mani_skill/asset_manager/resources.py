"""Portable resource graphs for reproducibility, independent of any solver."""

from __future__ import annotations

import os
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from ._descriptions import local_name, mjcf, urdf
from ._formats import (
    USD_LAYERS,
    ResourceLink,
    collada,
    gltf,
    mtl,
    obj,
    ply,
    usd,
    xml_root,
)
from ._io import hash_and_size, real_path, require_file, tree_digest
from ._usdz import validate_usdz
from .errors import IntegrityError, MissingResourceError, ResourceError
from .model import AssetRef

if TYPE_CHECKING:
    from .manager import ResolvedAsset


@dataclass(frozen=True)
class Resource:
    """One unique local resource. The same bytes may serve several roles."""

    path: str
    sha256: str
    size: int
    roles: tuple[str, ...]


@dataclass(frozen=True, order=True)
class Reference:
    """A directed file dependency, using asset-relative POSIX paths."""

    parent: str
    child: str
    role: str


@dataclass(frozen=True)
class ResourceGraph:
    asset: AssetRef
    entrypoint: str
    files: tuple[Resource, ...]
    references: tuple[Reference, ...]

    @property
    def tree_sha256(self) -> str:
        return tree_digest((item.path, item.sha256) for item in self.files)

    @property
    def referenced_files(self) -> tuple[Resource, ...]:
        """Files reached from the entry, excluding declaration-only pins."""
        reached = {ref.child for ref in self.references}
        return tuple(
            f for f in self.files if f.path == self.entrypoint or f.path in reached
        )


Resolver = Callable[[Path], Iterable[ResourceLink]]
_READERS: dict[str, Resolver] = {
    ".gltf": gltf,
    ".glb": gltf,
    ".mtl": mtl,
    ".obj": obj,
    ".ply": ply,
    ".dae": collada,
    **{suffix: usd for suffix in USD_LAYERS},
}


class ResourceScanner:
    """Inspect the reachable model and every catalog pin under one trusted root.

    Unrecognized suffixes are leaf files. Extensions may add per-instance
    readers for formats such as cloth pattern or volume mesh descriptions.
    """

    def __init__(self, extensions: Mapping[str, Resolver] | None = None) -> None:
        self._readers = _READERS.copy()
        for suffix, reader in (extensions or {}).items():
            if (
                not suffix.startswith(".")
                or suffix != suffix.lower()
                or len(suffix) < 2
                or suffix in self._readers
                or suffix in {".xml", ".mjcf", ".urdf", ".srdf", ".usdz"}
                or not callable(reader)
            ):
                raise ValueError(f"invalid or reserved resource suffix {suffix!r}")
            self._readers[suffix] = reader

    def scan(self, asset: ResolvedAsset) -> ResourceGraph:
        return _Scan(asset, self._readers).run()


class _Scan:
    def __init__(self, asset: ResolvedAsset, readers: Mapping[str, Resolver]) -> None:
        self.root = real_path(asset.root)
        self.spec = asset.spec
        self.readers = readers
        self.pins = {self.root / f.path: f for f in self.spec.files}
        self.roles: dict[Path, set[str]] = defaultdict(set)
        self.references: set[Reference] = set()
        self.pending: list[Path] = []
        self.visited: set[Path] = set()

    def _name(self, path: Path) -> str:
        return path.relative_to(self.root).as_posix()

    def _require(self, path: Path) -> Path:
        normalized = (
            Path(os.path.abspath(path))
            if ".." in path.parts or not path.is_absolute()
            else path
        )
        if not normalized.is_relative_to(self.root):
            raise ResourceError(f"{path} escapes asset root {self.root}")
        target = require_file(self.root, path, resolved_root=True)
        if path != normalized and target != real_path(normalized):
            raise ResourceError(f"ambiguous symlink and parent traversal: {path}")
        if self.pins and normalized not in self.pins:
            raise IntegrityError(
                f"{self.spec.ref}: unpinned resource {self._name(normalized)}"
            )
        return normalized

    def add(self, owner: Path, target: Path, role: str, follow: bool) -> Path:
        try:
            path = self._require(target)
        except MissingResourceError as exc:
            raise MissingResourceError(
                f"{self.spec.ref} {self._name(owner)} requires {role} {target}"
            ) from exc
        self.references.add(Reference(self._name(owner), self._name(path), role))
        self.roles[path].add(role)
        if follow and path not in self.visited:
            self.pending.append(path)
        return path

    def _read(self, path: Path) -> None:
        suffix = path.suffix.lower()
        if suffix == ".urdf":
            urdf(path, self.root, self.spec, self.add)
        elif suffix == ".srdf":
            if xml_root(path).tag != "robot":
                raise ResourceError("expected an SRDF robot")
        elif suffix in {".xml", ".mjcf"}:
            mjcf(path, self.add)
        elif suffix == ".usdz":
            validate_usdz(path)
        elif suffix in self.readers:
            for link in self.readers[suffix](path):
                name = local_name(link.path)
                if not link.role or not link.role.isprintable():
                    raise ResourceError(f"invalid reference role {link.role!r}")
                self.add(path, path.parent / name, link.role, True)

    def run(self) -> ResourceGraph:
        entry = self._require(self.root / self.spec.entrypoint)
        self.roles[entry].add("entrypoint")
        self.pending.append(entry)
        while self.pending:
            path = self.pending.pop()
            if path in self.visited:
                continue
            self.visited.add(path)
            try:
                self._read(path)
            except (MissingResourceError, IntegrityError):
                raise
            except (
                OSError,
                ResourceError,
                ValueError,
                TypeError,
                AttributeError,
                OverflowError,
            ) as exc:
                raise ResourceError(
                    f"{self.spec.ref} {self._name(path)}: {exc}"
                ) from exc

        for path, pin in self.pins.items():
            # Catalog file names are normalized. Recheck every target below,
            # including declaration-only pins and paths reached through aliases.
            self.roles[path].add(pin.role)
        resources: list[Resource] = []
        for path, roles in sorted(
            self.roles.items(), key=lambda item: self._name(item[0])
        ):
            actual, size = hash_and_size(path, resolved_root=self.root)
            pin = self.pins.get(path)
            if pin and pin.sha256 != actual:
                raise IntegrityError(
                    f"{self.spec.ref} {pin.path}: expected SHA-256 {pin.sha256}, got {actual}"
                )
            resources.append(
                Resource(self._name(path), actual, size, tuple(sorted(roles)))
            )
        return ResourceGraph(
            self.spec.ref,
            self.spec.entrypoint,
            tuple(resources),
            tuple(sorted(self.references)),
        )
