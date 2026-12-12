"""Recheck an experiment against a trusted registry. Network access is never required."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from ._io import canonical, digest, read_json
from ._snapshot import MANIFEST_SCHEMA, Record, framework, record
from .cache import AssetCache
from .errors import AssetError, ManifestError
from .integration import check_description
from .manager import AssetManager
from .model import AssetRef
from .resources import ResourceGraph


@dataclass(frozen=True)
class VerificationReport:
    """Asset errors block replay. Framework differences can be made strict."""

    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.errors

    def require_match(self) -> None:
        if self.errors:
            raise ManifestError("\n".join(self.errors))


def as_record(value: Any, label: str) -> Record:
    if type(value) is not dict:
        raise ManifestError(f"expected an object for {label}")
    return cast(Record, value)


def records(data: Record, key: str) -> list[Record]:
    if key not in data:
        raise ManifestError(f"missing {key}")
    items: list[Any] = data[key]
    if type(items) is not list:
        raise ManifestError(f"expected an array for {key}")
    return [as_record(item, key) for item in items]


def _by_path(data: Record) -> dict[str, Record]:
    result: dict[str, Record] = {}
    for item in records(data, "files"):
        path = item.get("path")
        if type(path) is not str or path in result:
            raise ManifestError(f"invalid or duplicate resource path {path!r}")
        result[path] = item
    return result


def compare_records(ref: AssetRef, expected: Record, actual: Record) -> list[str]:
    if canonical(expected) == canonical(actual):
        return []
    saved = _by_path(expected)
    files = _by_path(actual)
    issues: list[str] = []
    for name in sorted(saved.keys() | files.keys()):
        if name not in saved:
            issues.append(f"{ref} added resource {name}")
        elif name not in files:
            issues.append(f"{ref} missing resource {name}")
        elif saved[name].get("sha256") != files[name]["sha256"]:
            issues.append(
                f"{ref} {name}: expected SHA-256 {saved[name].get('sha256')}, "
                f"got {files[name]['sha256']}"
            )
        elif canonical(saved[name]) != canonical(files[name]):
            issues.append(f"{ref} {name}: size, role or file metadata changed")
    for key in sorted((expected.keys() | actual.keys()) - {"files"}):
        if (
            key not in expected
            or key not in actual
            or canonical(expected[key]) != canonical(actual[key])
        ):
            issues.append(f"{ref}: {key} changed")
    return issues or [f"{ref}: resource order changed"]


def _check_use(use: Record, graph: ResourceGraph) -> None:
    if set(use) != {"asset", "operation", "source_sha256", "builder_files", "runtime"}:
        raise ManifestError("unexpected load evidence fields")
    kind = use["operation"]
    if kind not in ("callback", "parse", "environment", "observed"):
        raise ManifestError(f"{graph.asset}: unknown load operation")
    source = as_record(use["source_sha256"], "source_sha256")
    urdf = graph.entrypoint.lower().endswith(".urdf")
    if kind != "callback" and urdf:
        check_description(graph, source)
    elif source:
        raise ManifestError(f"{graph.asset}: unexpected XML hashes")
    seen: set[tuple[str, str]] = set()
    allowed = {item.path for item in graph.referenced_files}
    for item in records(use, "builder_files"):
        path, role = item.get("path"), item.get("role")
        if (
            set(item) != {"path", "role"}
            or type(path) is not str
            or path not in allowed
            or role not in ("visual_mesh", "collision_mesh")
            or (path, role) in seen
        ):
            raise ManifestError(f"{graph.asset}: invalid builder file {item}")
        seen.add((path, role))
    if kind == "callback" and seen:
        raise ManifestError("unexpected file evidence for callback")
    if kind != "callback" and urdf:
        required = {
            (r.child, r.role)
            for r in graph.references
            if r.parent == graph.entrypoint
            and r.role in ("visual_mesh", "collision_mesh")
        }
        if required != seen:
            raise ManifestError(f"{graph.asset}: URDF builder file evidence differs")
    if kind in ("environment", "observed"):
        runtime = as_record(use["runtime"], "runtime")
        if (
            set(runtime) != {"env_id", "backend", "solver"}
            or type(runtime["backend"]) is not str
            or type(runtime["solver"]) is not str
            or (runtime["env_id"] is not None and type(runtime["env_id"]) is not str)
        ):
            raise ManifestError(f"{graph.asset}: invalid runtime evidence")
    elif use["runtime"] is not None:
        raise ManifestError(f"{graph.asset}: unexpected environment evidence")


def _context_warnings(value: Any) -> list[str]:
    context = as_record(value, "framework")
    current = framework()
    if (
        context.keys() != current.keys()
        or type(context["version"]) is not str
        or (context["commit"] is not None and type(context["commit"]) is not str)
        or (
            context["package_dirty"] is not None
            and type(context["package_dirty"]) is not bool
        )
    ):
        raise ManifestError("invalid framework record")
    issues = [
        f"framework {key}: recorded {context[key]!r}, current {value!r}"
        for key, value in current.items()
        if context[key] != value
    ]
    if context["package_dirty"] or current["package_dirty"]:
        issues.append(
            "framework has uncommitted package changes at capture or verification"
        )
    return issues


def verify_document(
    data: Record, manager: AssetManager, strict: bool
) -> VerificationReport:
    if set(data) != {"schema", "framework", "assets", "uses", "manifest_sha256"} or (
        data["schema"] != MANIFEST_SCHEMA
    ):
        raise ManifestError(f"expected an experiment with schema {MANIFEST_SCHEMA}")
    checksum = data["manifest_sha256"]
    if digest({k: v for k, v in data.items() if k != "manifest_sha256"}) != checksum:
        raise ManifestError(
            "manifest SHA-256 mismatch, file may be incomplete or edited"
        )
    warnings = _context_warnings(data["framework"])
    expected: dict[AssetRef, Record] = {}
    for item in records(data, "assets"):
        if "id" not in item or "version" not in item:
            raise ManifestError("missing asset identity")
        ref = AssetRef(item["id"], item["version"])
        if ref in expected:
            raise ManifestError(f"duplicate asset record {ref}")
        expected[ref] = item
    uses = records(data, "uses")
    if not uses or not expected:
        raise ManifestError("empty experiment")
    if len({canonical(u) for u in uses}) != len(uses):
        raise ManifestError("duplicate load evidence")
    direct: dict[AssetRef, list[Record]] = {}
    for use in uses:
        direct.setdefault(AssetRef.parse(use.get("asset", "")), []).append(use)
    planned = {s.ref for s in manager.registry.plan(*direct)}
    if planned != expected.keys():
        missing = sorted(map(str, planned - expected.keys()))
        extra = sorted(map(str, expected.keys() - planned))
        raise ManifestError(
            f"dependency selection changed: missing records {missing}, extra {extra}"
        )

    errors: list[str] = []
    # Acquire only trusted catalog entries, never URLs or root paths from the experiment.
    with manager.acquire(*direct) as assets:
        for asset in assets:
            ref = asset.spec.ref
            try:
                graph = manager.scanner.scan(asset)
                errors.extend(compare_records(ref, expected[ref], record(asset, graph)))
                for use in direct.get(ref, ()):
                    _check_use(use, graph)
            except AssetError as exc:
                errors.append(str(exc))
    if strict:
        errors.extend(warnings)
        warnings = []
    return VerificationReport(tuple(errors), tuple(warnings))


def offline_manager(manager: AssetManager | None) -> AssetManager:
    source = manager if manager is not None else AssetManager()
    return AssetManager(
        source.registry,
        scanner=source.scanner,
        cache=AssetCache(source.cache.root, offline=True, policy=source.cache.policy),
    )


def verify_manifest(
    path: Path, manager: AssetManager | None = None, *, strict_framework: bool = False
) -> VerificationReport:
    """Check exact IDs, sources, dependencies, files and recorded loader evidence.

    Always offline, even if the caller's manager normally downloads missing files.
    A checksum detects accidental edits. The registry is the source of trust.
    """
    try:
        return verify_document(
            read_json(Path(path)), offline_manager(manager), strict_framework
        )
    except (AssetError, OSError, ValueError, RecursionError) as exc:
        return VerificationReport(errors=(str(exc),))
