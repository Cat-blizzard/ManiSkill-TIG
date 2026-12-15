"""Transient file guards and ordered, detached evidence for opt-in recordings."""

from __future__ import annotations

from collections.abc import Callable, Generator, Mapping
from contextlib import AbstractContextManager, contextmanager
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ._evidence import Evidence
from ._io import canonical, digest, parse_json
from ._snapshot import Record, record
from .errors import IntegrityError, ManifestError, ResourceError
from .manager import ResolvedAsset
from .registry import Selection
from .resources import ResourceGraph

RUN_SCHEMA = "maniskill.asset-run/v1"
STREAM_RUN_SCHEMA = "maniskill.asset-run/v2"


@dataclass(frozen=True)
class StreamReceipt:
    """A trusted observer saw at least one complete, ordered stream on one handle.

    bytes_read counts all positive returns, including partial and repeated reads.
    sha256 covers one whole stream. Every complete read must agree.
    """

    bytes_read: int
    sha256: str
    complete_reads: int = 1

    def check(self, name: str, expected: str, size: int) -> None:
        if (
            type(self.complete_reads) is not int
            or self.complete_reads <= 0
            or type(self.bytes_read) is not int
            or size <= 0
            or self.bytes_read < size * self.complete_reads
        ):
            raise ManifestError(f"invalid stream byte or completion count for {name}")
        if self.sha256 != expected:
            raise IntegrityError(
                f"{name}: expected stream SHA-256 {expected}, got {self.sha256}"
            )


# A caller-installed, scoped collector. Positive counts only. Never opened for
# preflight scans, graph checks, builder readback or manifest serialization.
ReadObserver = Callable[
    [tuple[Path, ...]], AbstractContextManager[Mapping[Path, int | StreamReceipt]]
]


def snapshot(value: Record) -> Record:
    """Freeze JSON at observation time, including nested mutable values."""
    try:
        return parse_json(canonical(value))
    except (ValueError, TypeError, RecursionError) as exc:
        raise ManifestError(f"expected finite JSON data: {exc}") from exc


def _stamp(path: Path) -> tuple[int, ...]:
    try:
        st = path.stat()
        return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    except OSError as exc:
        raise ResourceError(f"cannot check resource metadata {path}: {exc}") from exc


class Capture:
    """Private transaction. File-system identities never enter portable output."""

    def __init__(
        self,
        assets: tuple[ResolvedAsset, ...],
        graphs: tuple[ResourceGraph, ...],
        selections: tuple[Selection, ...],
        *,
        history: bool,
        observer: ReadObserver | None,
    ) -> None:
        self.assets = assets
        self.graphs = graphs
        self.entries = {
            a.spec.id: record(a, g) for a, g in zip(assets, graphs, strict=True)
        }
        self.selections = selections
        self.observer = observer
        self.topology: Record | None = None
        self.clock: Record | None = None
        self.reader: dict[str, str] = {}
        self.io: list[Record] = []
        self.paths: dict[tuple[str, str], Path] = {}
        if history:
            for asset, graph in zip(assets, graphs, strict=True):
                for item in graph.files:
                    self.paths[str(graph.asset), item.path] = asset.root / item.path
        self.stamps = {p: _stamp(p) for p in self.paths.values()}

    def check(self) -> None:
        for (ref, name), path in self.paths.items():
            if self.stamps[path] != _stamp(path):
                raise IntegrityError(
                    f"{ref} {name}: file identity or metadata changed during load "
                    "even though the final content matched"
                )

    @contextmanager
    def window(self) -> Generator[None, None, None]:
        if self.observer is None:
            yield
            return
        # An OS-level path may name multiple logical resources. One read
        # cannot demonstrate consumption of each alias or each asset ID.
        candidates: dict[Path, list[tuple[str, str]]] = {}
        for key, path in self.paths.items():
            candidates.setdefault(path.resolve(), []).append(key)
        with self.observer(tuple(candidates)) as counts:
            yield
        files = {(str(g.asset), f.path): f for g in self.graphs for f in g.files}
        for path, observed in counts.items():
            count = (
                observed.bytes_read if isinstance(observed, StreamReceipt) else observed
            )
            if type(count) is not int or count <= 0:
                raise ManifestError("read observer must report positive byte counts")
            keys = candidates.get(path, [])
            if len(keys) == 1:
                asset, name = keys[0]
                row: Record = {"asset": asset, "path": name, "bytes": count}
                if isinstance(observed, StreamReceipt):
                    file = files[asset, name]
                    observed.check(f"{asset} {name}", file.sha256, file.size)
                    row.update(
                        stream_sha256=observed.sha256,
                        complete_reads=observed.complete_reads,
                    )
                self.io.append(row)
        self.io.sort(key=lambda row: (row["asset"], row["path"]))

    def event(
        self,
        operation: str,
        uses: tuple[Evidence, ...],
        runtime: Record | None,
        details: Record | None,
    ) -> Record:
        resolved = {asset.spec.id: str(asset.spec.ref) for asset in self.assets}
        return {
            "operation": operation,
            "observation_clock": self.clock,
            "requests": [
                {"requested": str(s), "resolved": resolved[str(s).partition("@")[0]]}
                for s in self.selections
            ],
            "uses": [digest(u.to_dict()) for u in uses],
            "runtime_sha256": digest(runtime) if runtime is not None else None,
            "topology_sha256": digest(self.topology)
            if self.topology is not None
            else None,
            "reader_sha256": self.reader,
            "observed_reads": self.io if self.observer is not None else None,
            "integrity": "matched_endpoints",
            "details": snapshot(details or {}),
        }


def resource_index(manifest: Record, events: list[Record]) -> list[Record]:
    """Project independent discovery, reference and read evidence per logical file."""
    rows: dict[tuple[str, str], Record] = {}
    descriptions: dict[str, dict[str, str]] = {}
    for item in manifest["assets"]:
        ref = f"{item['id']}@{item['version']}"
        entry = item["entrypoint"]
        descriptions[ref] = {"urdf": entry}
        children: set[str] = set()
        for edge in item["references"]:
            children.add(edge["child"])
            if edge["parent"] == entry and edge["role"] == "srdf":
                descriptions[ref]["srdf"] = edge["child"]
        for file in item["files"]:
            path = file["path"]
            discovery = (
                "entrypoint"
                if path == entry
                else ("dependency" if path in children else "declared")
            )
            rows[ref, path] = {
                "asset": ref,
                "path": path,
                "sha256": file["sha256"],
                "discovery": discovery,
                "read": "unknown",
                "builder_at": [],
                "parser_report_at": [],
                "reader_at": [],
                "io_at": [],
            }
    evidence = {digest(item): item for item in manifest["uses"]}
    for i, event in enumerate(events):
        for key in event["uses"]:
            use = evidence[key]
            ref = use["asset"]
            for path in sorted({f["path"] for f in use["builder_files"]}):
                rows[ref, path]["builder_at"].append(i)
            for kind in use["source_sha256"]:
                rows[ref, descriptions[ref][kind]]["parser_report_at"].append(i)
        for path in event["reader_sha256"]:
            rows[event["requests"][0]["resolved"], path]["reader_at"].append(i)
        for read in event["observed_reads"] or ():
            row = rows[read["asset"], read["path"]]
            row["io_at"].append(i)
            if "stream_sha256" in read:
                row.setdefault("stream_at", []).append(i)
    for row in rows.values():
        if row["reader_at"] or row["parser_report_at"] or row.get("stream_at"):
            row["read"] = "verified_bytes"
        elif row["io_at"]:
            row["read"] = "positive_io"
    return list(rows.values())


class History:
    def __init__(self) -> None:
        self.events: list[Record] = []
        self.runtimes: dict[str, Record] = {}
        self.topologies: dict[str, Record] = {}

    def append(
        self,
        capture: Capture,
        operation: str,
        evidence: tuple[Evidence, ...],
        runtime: Record | None,
        details: Record | None,
    ) -> int:
        config = snapshot(runtime) if runtime is not None else None
        event = capture.event(operation, evidence, config, details)
        if config is not None:
            self.runtimes[event["runtime_sha256"]] = config
        if capture.topology is not None:
            self.topologies[event["topology_sha256"]] = capture.topology
        self.events.append(event)
        return len(self.events) - 1

    def document(self, manifest: Record, metadata: dict[str, Any] | None) -> Record:
        resources = resource_index(manifest, self.events)
        streams = any("stream_at" in row for row in resources)
        result: Record = {
            "schema": STREAM_RUN_SCHEMA if streams else RUN_SCHEMA,
            "manifest": manifest,
            "manifest_sha256": manifest["manifest_sha256"],
            "runtime_configs": deepcopy(self.runtimes),
            "topologies": deepcopy(self.topologies),
            "events": deepcopy(self.events),
            "resources": resources,
            "metadata": snapshot(metadata or {}),
        }
        result["run_sha256"] = digest(result)
        return result
