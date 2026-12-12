"""Transactional recording of successful model and environment loads."""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from threading import RLock
from typing import TYPE_CHECKING, Any, TypeVar

from ._evidence import Evidence, from_environment, from_loader
from ._io import canonical
from ._snapshot import Record, document, framework, record, write_atomic
from .errors import IntegrityError, ManifestError, VersionError
from .integration import ParsedModel, parse_model
from .manager import AssetManager, ResolvedAsset
from .registry import Selection
from .resources import ResourceGraph

if TYPE_CHECKING:
    from mani_skill.envs.scene import ManiSkillScene

_T = TypeVar("_T")


class AssetRecorder:
    """One experiment with one consistent version and file tree per asset ID.

    Merely looking up, downloading or inspecting an asset never records a use.
    A loader callback is responsible for completing its own reads before returning.
    Use build_environment for evidence covering deferred mesh reads in Newton.
    """

    def __init__(self, manager: AssetManager | None = None) -> None:
        self.manager = manager if manager is not None else AssetManager()
        self._entries: dict[str, Record] = {}
        self._uses: dict[str, Record] = {}
        self._inputs: set[Path] = set()
        self._context = framework()
        self._lock = RLock()

    def _scan(self, assets: tuple[ResolvedAsset, ...]) -> tuple[ResourceGraph, ...]:
        return tuple(self.manager.scanner.scan(a) for a in assets)

    def _commit(
        self,
        assets: tuple[ResolvedAsset, ...],
        before: tuple[ResourceGraph, ...],
        uses: tuple[Evidence, ...],
    ) -> None:
        after = self._scan(assets)
        entries: dict[str, Record] = {}
        inputs: set[Path] = set()
        for asset, first, last in zip(assets, before, after, strict=True):
            if first != last:
                raise IntegrityError(f"{first.asset}: resources changed during load")
            entries[asset.spec.id] = record(asset, first)
            inputs.update((asset.root / f.path).resolve() for f in first.files)
        evidence = [u.to_dict() for u in uses]
        with self._lock:
            for key, item in entries.items():
                old = self._entries.get(key)
                if old and old["version"] != item["version"]:
                    raise VersionError(
                        f"{key}: experiment already uses {old['version']}, got {item['version']}"
                    )
                if old and old != item:
                    raise IntegrityError(
                        f"{key}: different contents within one experiment"
                    )
            self._inputs.update(inputs)
            self._entries.update(entries)
            self._uses.update({canonical(e): e for e in evidence})

    def load(self, selection: Selection, loader: Callable[[ResolvedAsset], _T]) -> _T:
        """Execute a caller-supplied reader and record its successful selection."""
        with self.manager.acquire(selection) as assets:
            before = self._scan(assets)
            result = loader(assets[-1])
            evidence = from_loader(assets[-1], before[-1], result)
            self._commit(assets, before, (evidence,))
            return result

    def parse(
        self, selection: Selection, *, scene: ManiSkillScene | None = None
    ) -> ParsedModel:
        """Call the existing MS4 parser and compare observed XML and builder paths."""
        return self.load(selection, lambda asset: parse_model(asset, scene=scene))

    def build_environment(
        self, factory: Callable[[], _T], *selections: Selection
    ) -> _T:
        """Wrap environment construction. Return the live environment to the caller.

        The requested robot and scene entry points must agree with runtime evidence.
        On a post-construction validation error the new environment is closed.
        """
        selected = {self.manager.registry.get(s).ref for s in selections}
        if not selected:
            raise ManifestError("select the robot and any file-backed scene assets")
        with self.manager.acquire(*selections) as assets:
            before = self._scan(assets)
            env = factory()
            try:
                evidence = from_environment(
                    env, assets, before, selected, existing=False
                )
                self._commit(assets, before, evidence)
            except BaseException:
                close = getattr(env, "close", None)
                if callable(close):
                    close()
                raise
            return env

    def observe_environment(self, env: Any, *selections: Selection) -> None:
        """Record a live environment. Mesh bytes are verified at observation time only."""
        selected = {self.manager.registry.get(s).ref for s in selections}
        if not selected:
            raise ManifestError("select the robot and any file-backed scene assets")
        with self.manager.acquire(*selections) as assets:
            before = self._scan(assets)
            uses = from_environment(env, assets, before, selected, existing=True)
            self._commit(assets, before, uses)

    def manifest(self) -> Record:
        """Return a detached, deterministic JSON-compatible snapshot."""
        with self._lock:
            if not self._uses:
                raise ManifestError("no successful loads have been recorded")
            return deepcopy(
                document(
                    self._context,
                    [self._entries[k] for k in sorted(self._entries)],
                    [self._uses[k] for k in sorted(self._uses)],
                )
            )

    def save(self, path: Path) -> None:
        """Atomically write the experiment manifest beside the user's results."""
        target = Path(path)
        with self._lock:
            if target.resolve() in self._inputs:
                raise ManifestError(
                    "the manifest output would overwrite a recorded asset"
                )
            write_atomic(target, self.manifest())
