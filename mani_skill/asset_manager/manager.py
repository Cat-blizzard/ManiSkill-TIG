"""Common entry to local assets and the managed remote cache."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from pathlib import Path

from .cache import AssetCache
from .errors import CatalogError
from .model import AssetFile, AssetRef, AssetSpec
from .registry import AssetRegistry, Selection, verify_files
from .resources import ResourceGraph, ResourceScanner


@dataclass(frozen=True)
class ResolvedAsset:
    """A verified asset bound to an absolute directory on this host."""

    spec: AssetSpec
    root: Path

    @property
    def path(self) -> Path:
        return self.root / self.spec.entrypoint


class AssetManager:
    """Resolve exact dependencies with an explicit registry and cache policy."""

    def __init__(
        self,
        registry: AssetRegistry | None = None,
        *,
        cache: AssetCache | None = None,
        scanner: ResourceScanner | None = None,
    ) -> None:
        self.registry = registry if registry is not None else AssetRegistry.builtin()
        self.cache = cache if cache is not None else AssetCache()
        self.scanner = scanner if scanner is not None else ResourceScanner()

    def pin_local(self, selection: Selection) -> AssetSpec:
        """Freeze the current local resource graph without changing the registry.

        Each dependent asset keeps its own version and must be pinned separately.
        """
        spec = self.registry.get(selection)
        if spec.origin != "local":
            raise CatalogError(f"{spec.ref} is not a local asset")
        graph = self.inspect(selection)[-1]
        if spec.files:
            return spec
        files = tuple(
            AssetFile(item.path, item.sha256, role=item.roles[0])
            for item in graph.files
        )
        return replace(spec, files=files)

    def inspect(self, *selections: Selection) -> tuple[ResourceGraph, ...]:
        """Check catalog pins and file dependencies for every asset in the plan."""
        with self.acquire(*selections) as assets:
            return tuple(self.scanner.scan(asset) for asset in assets)

    @contextmanager
    def acquire(
        self, *selections: Selection
    ) -> Generator[tuple[ResolvedAsset, ...], None, None]:
        """Keep all remote files leased for the duration of an import or build."""
        plan = self.registry.plan(*selections)
        with ExitStack() as leases:
            roots: dict[AssetRef, Path] = {}
            # Check local inputs before initiating any network traffic.
            for spec in plan:
                if spec.origin != "remote":
                    root = self.registry.root(spec.ref)
                    verify_files(spec, root)
                    roots[spec.ref] = root
            # Acquire locks in a single order even when dependency plans differ.
            for spec in sorted(plan, key=lambda s: s.ref):
                if spec.origin == "remote":
                    roots[spec.ref] = leases.enter_context(self.cache.lease(spec))
            yield tuple(ResolvedAsset(spec, roots[spec.ref]) for spec in plan)

    def resolve(self, selection: Selection) -> Path:
        """Materialize all declared assets and return the selected entry point."""
        with self.acquire(selection) as assets:
            return assets[-1].path
