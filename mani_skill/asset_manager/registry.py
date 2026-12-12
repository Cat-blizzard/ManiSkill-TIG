"""Scoped catalogs. Importing and querying this module never fetches assets."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Literal, Self

from mani_skill import ASSET_DIR, PACKAGE_ASSET_DIR

from ._io import (
    hash_and_size,
    parse_json,
    read_json,
    real_path,
    require_file,
    within,
)
from .errors import (
    CatalogError,
    IntegrityError,
    ResourceError,
    UnknownAssetError,
    VersionError,
)
from .model import AssetRef, AssetSpec

CATALOG_SCHEMA = "maniskill.asset-catalog/v1"
Selection = str | AssetRef


def verify_files(spec: AssetSpec, root: Path) -> Path:
    """Verify every declared pin and return the absolute entry point."""
    entry = root / spec.entrypoint
    try:
        if not spec.files:
            require_file(root, entry)
            if spec.srdf:
                require_file(root, root / spec.srdf)
            return entry.absolute()
        # A pinned spec always includes the entry point and explicit SRDF.
        base = real_path(root)
        for file in spec.files:
            actual, _ = hash_and_size(root / file.path, resolved_root=base)
            if actual != file.sha256:
                raise IntegrityError(
                    f"{spec.ref} {file.path}: expected SHA-256 {file.sha256}, got {actual}"
                )
    except ResourceError as exc:
        raise type(exc)(f"{spec.ref}: {exc}") from exc
    return entry.absolute()


class AssetRegistry:
    """An independent collection of exact asset versions and local bindings."""

    def __init__(
        self,
        assets: Iterable[AssetSpec] = (),
        *,
        local_root: Path = ASSET_DIR,
        package_root: Path = PACKAGE_ASSET_DIR,
    ) -> None:
        self.local_root = Path(local_root).expanduser().resolve()
        self.package_root = Path(package_root).expanduser().resolve()
        self._specs: dict[AssetRef, AssetSpec] = {}
        self._versions: dict[str, list[AssetRef]] = {}
        self._roots: dict[AssetRef, Path] = {}
        for spec in assets:
            self.register(spec)

    @classmethod
    def builtin(cls, *, local_root: Path = ASSET_DIR) -> Self:
        """Read the shipped catalog without resolving or hashing model files."""
        return cls.from_file(
            Path(__file__).with_name("builtin.json"), local_root=local_root
        )

    def register(self, spec: AssetSpec, *, root: Path | None = None) -> None:
        """Add a version once. Optional local roots are bound at registration time."""
        if spec.ref in self._specs:
            raise CatalogError(f"duplicate asset {spec.ref}")
        if root is not None:
            if spec.origin != "local":
                raise CatalogError("only local assets accept a root override")
            self._roots[spec.ref] = Path(root).expanduser().resolve()
        self._specs[spec.ref] = spec
        self._versions.setdefault(spec.id, []).append(spec.ref)

    def list(
        self,
        *,
        kind: str | None = None,
        origin: Literal["builtin", "local", "remote"] | None = None,
    ) -> tuple[AssetSpec, ...]:
        return tuple(
            asset
            for _, asset in sorted(self._specs.items())
            if (kind is None or asset.kind == kind)
            and (origin is None or asset.origin == origin)
        )

    def get(self, selection: Selection) -> AssetSpec:
        """Select by id@version or by ID when the choice is unambiguous."""
        if isinstance(selection, str) and "@" in selection:
            selection = AssetRef.parse(selection)
        if isinstance(selection, AssetRef) and selection in self._specs:
            return self._specs[selection]
        key = selection.id if isinstance(selection, AssetRef) else selection
        matches = self._versions.get(key)
        if not matches:
            raise UnknownAssetError(f"unknown asset {key!r}")
        if isinstance(selection, str) and len(matches) == 1:
            return self._specs[matches[0]]
        reason = "ambiguous ID" if isinstance(selection, str) else "unavailable version"
        choices = ", ".join(map(str, sorted(matches)))
        raise VersionError(f"{selection}: {reason}, select one of {choices}")

    def plan(self, *selections: Selection) -> tuple[AssetSpec, ...]:
        """Order a dependency closure before I/O, rejecting cycles and version conflicts."""
        ordered: dict[str, AssetSpec] = {}
        active: dict[str, AssetRef] = {}
        pending = [(self.get(key), False) for key in reversed(selections)]
        while pending:
            spec, complete = pending.pop()
            if complete:
                active.pop(spec.id)
                ordered[spec.id] = spec
                continue
            previous = active.get(spec.id)
            if spec.id in ordered:
                previous = ordered[spec.id].ref
            if previous is not None and previous != spec.ref:
                raise VersionError(f"dependency conflict: {previous} and {spec.ref}")
            if spec.id in active:
                chain = " -> ".join(map(str, (*active.values(), spec.ref)))
                raise CatalogError(f"asset dependency cycle: {chain}")
            if spec.id in ordered:
                continue
            active[spec.id] = spec.ref
            pending.append((spec, True))
            for dep in reversed(spec.dependencies):
                try:
                    pending.append((self.get(dep), False))
                except CatalogError as exc:
                    raise type(exc)(f"{spec.ref} requires {dep}: {exc}") from exc
        return tuple(ordered.values())

    def validate(self) -> None:
        """Validate disconnected graphs without re-walking every dependency prefix."""
        if len(self._versions) == len(self._specs):
            self.plan(*self._specs)
            return
        # Distinct roots may legitimately require different versions. Plan them
        # separately, then cover any rootless components (including hidden cycles).
        children = {ref for s in self._specs.values() for ref in s.dependencies}
        roots = [ref for ref in self._specs if ref not in children]
        checked: set[AssetRef] = set()
        for ref in (*roots, *self._specs):
            if ref not in checked:
                checked.update(asset.ref for asset in self.plan(ref))

    def root(self, selection: Selection) -> Path:
        """Return a bound local or package directory. Remote paths belong to the cache."""
        spec = self.get(selection)
        if spec.origin == "remote":
            raise CatalogError(f"{spec.ref} requires a managed cache")
        base = (
            self.package_root
            if spec.origin == "builtin"
            else self._roots.get(spec.ref, self.local_root)
        )
        return within(base, base / spec.directory) if spec.directory else base

    def resolve(self, selection: Selection) -> Path:
        """Verify an entire non-network dependency plan, returning the requested path."""
        plan = self.plan(selection)
        paths = [verify_files(spec, self.root(spec.ref)) for spec in plan]
        return paths[-1]

    def dumps(self) -> str:
        """Export definitions only. Host-local root overrides stay private."""
        self.validate()
        data = {"schema": CATALOG_SCHEMA, "assets": [s.to_dict() for s in self.list()]}
        return json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n"

    def _include(self, data: dict[str, Any], root: Path | None) -> None:
        if set(data) != {"schema", "assets"} or data["schema"] != CATALOG_SCHEMA:
            raise CatalogError(f"expected {CATALOG_SCHEMA} with schema and assets")
        items: list[Any] = data["assets"]
        if type(items) is not list:
            raise CatalogError("assets must be an array")
        # Validate an extension transactionally so a bad catalog changes nothing.
        staged = AssetRegistry(self._specs.values())
        for item in items:
            spec = AssetSpec.from_dict(item)
            staged.register(spec, root=root if spec.origin == "local" else None)
        staged.validate()
        self._specs = staged._specs
        self._versions = staged._versions
        self._roots.update(staged._roots)

    def include(self, path: Path, *, local_root: Path | None = None) -> None:
        """Extend a catalog, allowing exact dependencies on already registered assets."""
        self._include(read_json(Path(path)), local_root)

    @classmethod
    def from_file(cls, path: Path, *, local_root: Path = ASSET_DIR) -> Self:
        registry = cls(local_root=local_root)
        registry.include(path)
        return registry

    @classmethod
    def loads(cls, text: str, *, local_root: Path = ASSET_DIR) -> Self:
        registry = cls(local_root=local_root)
        registry._include(parse_json(text), None)
        return registry
