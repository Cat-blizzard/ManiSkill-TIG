"""Transactional recording of successful model and environment loads."""

from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from threading import RLock
from typing import TYPE_CHECKING, Any, TypeVar

from ._evidence import Evidence, from_environment, from_loader
from ._history import Capture, History, ReadObserver, snapshot
from ._io import canonical
from ._snapshot import Record, document, framework, record, write_atomic
from ._topology import builder_topology, match_parts, validate_topology
from .errors import AssetError, IntegrityError, ManifestError, VersionError
from .integration import ParsedModel, parse_model
from .manager import AssetManager, ResolvedAsset
from .reader import AssetReader
from .registry import Selection
from .resources import ResourceGraph
from .session import EnvironmentSession
from .verification import as_record, compare_records
from .visual import VisualExporter, binding_manifest, validate_visual

if TYPE_CHECKING:
    from mani_skill.envs.scene import ManiSkillScene

_T = TypeVar("_T")


class AssetRecorder:
    """One experiment with one consistent version and file tree per asset ID.

    Merely looking up, downloading or inspecting an asset never records a use.
    Enable history for chronological events, file guards and runtime linkage.
    No observer is installed implicitly. Callbacks must finish before returning.
    """

    def __init__(
        self,
        manager: AssetManager | None = None,
        *,
        history: bool = False,
        read_observer: ReadObserver | None = None,
    ) -> None:
        if read_observer is not None and not history:
            raise ValueError("a read observer requires history=True")
        self.manager = manager if manager is not None else AssetManager()
        self._history = History() if history else None
        self._observer = read_observer
        self._entries: dict[str, Record] = {}
        self._uses: dict[str, Record] = {}
        self._inputs: set[Path] = set()
        self._context = framework()
        self._lock = RLock()

    def _scan(self, assets: tuple[ResolvedAsset, ...]) -> tuple[ResourceGraph, ...]:
        return tuple(self.manager.scanner.scan(a) for a in assets)

    def _capture(
        self, assets: tuple[ResolvedAsset, ...], selections: tuple[Selection, ...]
    ) -> Capture:
        transaction = Capture(
            assets,
            self._scan(assets),
            selections,
            history=self._history is not None,
            observer=self._observer,
        )
        with self._lock:
            self._consistent(transaction)
        return transaction

    def _consistent(self, capture: Capture) -> None:
        # Check before handing out local files and again at commit. A concurrent
        # transaction may have completed during the consumer call.
        for asset in capture.assets:
            key = asset.spec.id
            old = self._entries.get(key)
            item = capture.entries[key]
            if old and old["version"] != item["version"]:
                raise VersionError(
                    f"{key}: experiment already uses {old['version']}, got {item['version']}"
                )
            if old and old != item:
                reason = ", ".join(compare_records(asset.spec.ref, old, item))
                raise IntegrityError(
                    f"{key}: different contents within one experiment: {reason}"
                )

    def _commit(
        self,
        capture: Capture,
        uses: tuple[Evidence, ...],
        operation: str,
        runtime: Record | None = None,
        details: Record | None = None,
    ) -> int | None:
        try:
            after = self._scan(capture.assets)
        except AssetError as exc:
            raise type(exc)(f"resource verification failed during load: {exc}") from exc
        inputs: set[Path] = set()
        for asset, first, last in zip(
            capture.assets, capture.graphs, after, strict=True
        ):
            item = capture.entries[asset.spec.id]
            if first != last:
                reason = ", ".join(
                    compare_records(first.asset, item, record(asset, last))
                )
                raise IntegrityError(f"resources changed during load: {reason}")
            inputs.update((asset.root / f.path).resolve() for f in first.files)
        capture.check()
        evidence = [u.to_dict() for u in uses]
        keyed = {canonical(e): e for e in evidence}
        with self._lock:
            self._consistent(capture)
            index = None
            if self._history is not None:
                index = self._history.append(capture, operation, uses, runtime, details)
            self._inputs.update(inputs)
            self._entries.update(capture.entries)
            self._uses.update(keyed)
            return index

    def load(self, selection: Selection, loader: Callable[[ResolvedAsset], _T]) -> _T:
        """Execute a loader. A successful callback alone does not prove any reads."""
        with self.manager.acquire(selection) as assets:
            capture = self._capture(assets, (selection,))
            with capture.window():
                result = loader(assets[-1])
            evidence = from_loader(assets[-1], capture.graphs[-1], result)
            self._commit(capture, (evidence,), evidence.operation)
            return result

    def read(self, selection: Selection, consumer: Callable[[AssetReader], _T]) -> _T:
        """Deliver verified bytes and retain successful per-file receipts in history."""
        with self.manager.acquire(selection) as assets:
            capture = self._capture(assets, (selection,))
            reader = AssetReader(assets[-1], capture.graphs[-1])
            try:
                with capture.window():
                    result = consumer(reader)
            finally:
                capture.reader = reader.finish()
            self._commit(
                capture, (Evidence(assets[-1].spec.ref, "callback", {}, ()),), "read"
            )
            return result

    def parse(
        self, selection: Selection, *, scene: ManiSkillScene | None = None
    ) -> ParsedModel:
        """Call the existing MS4 parser and compare observed XML and builder paths."""
        return self.load(selection, lambda asset: parse_model(asset, scene=scene))

    def _environment_evidence(
        self,
        env: Any,
        capture: Capture,
        operation: str,
        *,
        existing: bool,
        owner: Any = None,
        visual: VisualExporter | None = None,
        details: Record | None = None,
    ) -> int | None:
        selected = {self.manager.registry.get(s).ref for s in capture.selections}
        read_clock = getattr(env, "get_observation_clock", None)
        # A failed solver may still report its configuration. The public clock
        # also guards the observation boundary, including for v1-only callers.
        if callable(read_clock):
            capture.clock = snapshot(as_record(read_clock(), "observation clock"))
        runtime = (owner if owner is not None else env).get_runtime_config()
        uses = from_environment(
            env,
            capture.assets,
            capture.graphs,
            selected,
            existing=existing,
            info=runtime,
        )
        if self._history is not None:
            capture.topology = builder_topology(
                env.scene.physics_sim,
                runtime["num_envs"],
                capture.assets,
                uses,
            )
            validate_topology(
                capture.topology, runtime["num_envs"], [u.to_dict() for u in uses]
            )
        if visual is not None:
            if (
                self._history is None
                or details is None
                or owner is None
                or owner is env
            ):
                raise ManifestError(
                    "a visual checkpoint requires a bound session with history"
                )
            roots = {str(a.spec.ref): a.root for a in capture.assets}
            with self._lock:
                start: int = details["session"]
                events = self._history.events
                build = next(
                    (
                        event
                        for event in reversed(events)
                        if event["details"].get("session") == start
                        and event["details"].get("scene_changed")
                    ),
                    events[start],
                )
                scoped = binding_manifest(
                    self.manifest(),
                    set(roots),
                    build,
                    [u.to_dict() for u in uses],
                )
            runtime = snapshot(runtime)
            scene = env.scene
            parts = snapshot(visual(deepcopy(scoped), roots))
            if env.scene is not scene or canonical(runtime) != canonical(
                owner.get_runtime_config()
            ):
                raise IntegrityError(
                    "configuration or scene changed during visual export"
                )
            validate_visual(parts, scoped, runtime)
            assert capture.topology is not None
            match_parts(capture.topology, parts)
            details["visual"] = parts
        if (
            callable(read_clock)
            and capture.clock is not None
            and canonical(capture.clock) != canonical(read_clock())
        ):
            raise IntegrityError("observation clock changed during asset readback")
        return self._commit(capture, uses, operation, runtime, details)

    def build_environment(
        self, factory: Callable[[], _T], *selections: Selection
    ) -> _T:
        """Return a caller-owned environment. Leases cover construction only.

        The requested entries must agree with runtime evidence. On a
        post-construction error the new environment is closed.
        """
        if not selections:
            raise ManifestError("select the robot and any file-backed scene assets")
        with self.manager.acquire(*selections) as assets:
            return self._construct(factory, self._capture(assets, selections))[0]

    def _construct(
        self, factory: Callable[[], _T], capture: Capture
    ) -> tuple[_T, int | None]:
        env = None
        try:
            with capture.window():
                env = factory()
            index = self._environment_evidence(env, capture, "build", existing=False)
            return env, index
        except BaseException:
            close = getattr(env, "close", None)
            if callable(close):
                close()
            raise

    @contextmanager
    def environment(
        self, factory: Callable[[], _T], *selections: Selection
    ) -> Generator[EnvironmentSession[_T], None, None]:
        """Build, observe and close one environment inside the full dependency lease."""
        if not selections:
            raise ManifestError("select the robot and any file-backed scene assets")
        with self.manager.acquire(*selections) as assets:

            def capture() -> Capture:
                return self._capture(assets, selections)

            env, start = self._construct(factory, capture())

            def publish(
                transaction: Capture,
                op: str,
                owner: Any,
                details: Record,
                visual: VisualExporter | None,
            ) -> None:
                self._environment_evidence(
                    env,
                    transaction,
                    op,
                    existing=not details["scene_changed"],
                    owner=owner,
                    details=details,
                    visual=visual,
                )

            session = EnvironmentSession(env, start, capture, publish)
            try:
                yield session
            finally:
                session.close()

    def observe_environment(self, env: Any, *selections: Selection) -> None:
        """Observe a live environment. No claim about when its files were read."""
        if not selections:
            raise ManifestError("select the robot and any file-backed scene assets")
        with self.manager.acquire(*selections) as assets:
            capture = self._capture(assets, selections)
            capture.observer = None
            self._environment_evidence(env, capture, "observe", existing=True)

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

    def run_record(self, *, metadata: Record | None = None) -> Record:
        """Return a detached ordered record with an embedded v1 asset manifest."""
        with self._lock:
            if self._history is None:
                raise ManifestError("ordered run recording requires history=True")
            return self._history.document(self.manifest(), metadata)

    def _write(self, path: Path, data: Record) -> None:
        target = Path(path)
        if target.resolve() in self._inputs:
            raise ManifestError("the manifest output would overwrite a recorded asset")
        write_atomic(target, data)

    def save(self, path: Path) -> None:
        """Atomically write the v1 experiment manifest beside the user's results."""
        with self._lock:
            self._write(path, self.manifest())

    def save_run(self, path: Path, *, metadata: Record | None = None) -> None:
        """Atomically publish configuration, ordered evidence and manifest together."""
        with self._lock:
            self._write(path, self.run_record(metadata=metadata))
