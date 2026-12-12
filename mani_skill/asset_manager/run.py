"""Offline verification of portable, ordered asset evidence."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

from ._history import RUN_SCHEMA, resource_index, snapshot
from ._io import canonical, digest, read_json
from ._snapshot import Record
from .errors import AssetError, ManifestError
from .manager import AssetManager
from .model import AssetRef
from .verification import (
    VerificationReport,
    as_record,
    offline_manager,
    records,
    verify_document,
)

_RUN_KEYS = {
    "schema",
    "run_sha256",
    "manifest",
    "manifest_sha256",
    "events",
    "resources",
    "metadata",
    "runtime_configs",
}
_EVENT_KEYS = {
    "operation",
    "requests",
    "uses",
    "runtime_sha256",
    "reader_sha256",
    "observed_reads",
    "integrity",
    "details",
}


def _requests(event: Record, uses: list[Record]) -> set[str]:
    result: set[str] = set()
    for request in records(event, "requests"):
        if set(request) != {"requested", "resolved"}:
            raise ManifestError("invalid request fields")
        ref = AssetRef.parse(request["resolved"])
        # Frozen IDs remain replayable even if the registry now has more versions.
        if request["requested"] not in (ref.id, str(ref)):
            raise ManifestError(f"request does not match resolution {ref}")
        result.add(str(ref))
    if not result or len(uses) != len(result) or result != {u["asset"] for u in uses}:
        raise ManifestError("requested assets differ from recorded uses")
    return result


def _runtime(config: Record, uses: list[Record]) -> None:
    summary = {
        "env_id": config["env_id"],
        "backend": config["backend"]["physics_backend"],
        "solver": config["simulation"]["compiled"]["solver_implementation"],
    }
    descriptions = [u["source_sha256"] for u in uses if u["source_sha256"]]
    if any(u["runtime"] != summary for u in uses):
        raise ManifestError(
            "runtime selection or compiled solver differs from load evidence"
        )
    hashes = config.get("robot_description_sha256")
    if descriptions != ([hashes] if hashes else []):
        raise ManifestError("runtime robot description differs from parser hashes")


def _check_reset(value: Any, count: int) -> None:
    req = as_record(value, "reset")
    if set(req) != {
        "scope",
        "worlds",
        "seed",
        "reconfigure_requested",
        "other_option_names",
    }:
        raise ManifestError("invalid reset request fields")
    worlds: list[int] | None = req["worlds"]
    if worlds is not None and (
        type(worlds) is not list
        or any(type(w) is not int or not 0 <= w < count for w in worlds)
        or len(worlds) != len(set(worlds))
    ):
        raise ManifestError("invalid reset world selection")
    n = count if worlds is None else len(worlds)
    scope = "full" if n == count else "partial" if n else "empty"
    if (
        req["scope"] != scope
        or type(req["reconfigure_requested"]) is not bool
        or (req["reconfigure_requested"] and scope != "full")
    ):
        raise ManifestError("inconsistent reset scope or reconfiguration")
    seeds: list[int] | int | None = req["seed"]
    if (
        seeds is not None
        and type(seeds) is not int
        and (
            type(seeds) is not list
            or len(seeds) != n
            or any(type(s) is not int for s in seeds)
        )
    ):
        raise ManifestError("invalid reset seed")
    names: list[str] = req["other_option_names"]
    if type(names) is not list or not all(type(name) is str for name in names):
        raise ManifestError("invalid reset option names")


class _Sessions:
    def __init__(self) -> None:
        self.builds: dict[int, Record] = {}
        self.generations: dict[int, int] = {}
        self.bound: set[int] = set()

    def validate(self, index: int, event: Record, config: Record) -> bool:
        op, fields = event["operation"], event["details"]
        if op == "build":
            self.builds[index] = event
            self.generations[index] = 0
            return True
        if op == "observe":
            return False
        if set(fields) != {"session", "generation", "reset", "scene_changed"}:
            raise ManifestError("unexpected lifecycle fields")
        start = fields["session"]
        if type(start) is not int or start not in self.builds:
            raise ManifestError("missing previous session build")
        if self.builds[start]["requests"] != event["requests"]:
            raise ManifestError("session requests changed")
        changed: bool = fields["scene_changed"]
        if type(changed) is not bool or (changed and op != "reset"):
            raise ManifestError("unexpected scene change")
        self.generations[start] += int(changed)
        if (
            type(fields["generation"]) is not int
            or fields["generation"] != self.generations[start]
        ):
            raise ManifestError("scene generation mismatch")
        if op == "reset":
            _check_reset(fields["reset"], config["num_envs"])
        elif fields["reset"] is not None:
            raise ManifestError("unexpected reset evidence")
        if op == "bind":
            if start in self.bound:
                raise ManifestError("duplicate wrapper binding")
            self.bound.add(start)
        return changed


def _event(
    sessions: _Sessions,
    index: int,
    event: Record,
    evidence: dict[str, Record],
    configs: Record,
    files: dict[tuple[str, str], str],
    manager: AssetManager,
) -> None:
    if set(event) != _EVENT_KEYS or event["integrity"] != "matched_endpoints":
        raise ManifestError("invalid event fields or integrity status")
    if type(event["uses"]) is not list:
        raise ManifestError("invalid event evidence links")
    links = cast(list[str], event["uses"])
    if any(key not in evidence for key in links):
        raise ManifestError("unknown event evidence link")
    uses = [evidence[key] for key in links]
    requested = _requests(event, uses)
    op = event["operation"]
    runtime = event["runtime_sha256"]
    details = as_record(event["details"], "details")
    lifecycle = op in ("bind", "reset", "checkpoint")
    if not lifecycle and details:
        raise ManifestError("unexpected event details")
    if lifecycle or op in ("build", "observe"):
        if runtime not in configs:
            raise ManifestError("missing runtime configuration")
        _runtime(configs[runtime], uses)
        built = sessions.validate(index, event, configs[runtime])
        kind = "environment" if built else "observed"
    elif op in ("callback", "parse", "read"):
        if runtime is not None or len(event["requests"]) != 1:
            raise ManifestError("unexpected runtime or requests for a single loader")
        kind = "callback" if op == "read" else op
    else:
        raise ManifestError(f"unknown operation {op!r}")
    if any(u["operation"] != kind for u in uses):
        raise ManifestError("operation does not match load evidence")
    receipts = as_record(event["reader_sha256"], "reader_sha256")
    if op != "read" and receipts:
        raise ManifestError("unexpected byte receipts")
    for path, sha in receipts.items():
        key = event["requests"][0]["resolved"], path
        if key not in files or sha != files[key]:
            raise ManifestError(f"receipt for {path} differs from resource")
    if event["observed_reads"] is not None:
        if op in ("observe", "checkpoint"):
            raise ManifestError("retrospective observation cannot establish new reads")
        closure = {str(s.ref) for s in manager.registry.plan(*sorted(requested))}
        seen: set[tuple[str, str]] = set()
        for read in records(event, "observed_reads"):
            key = read.get("asset"), read.get("path")
            if (
                set(read) != {"asset", "path", "bytes"}
                or key not in files
                or read["asset"] not in closure
                or key in seen
                or type(read["bytes"]) is not int
                or read["bytes"] <= 0
            ):
                raise ManifestError("invalid or duplicate positive read")
            seen.add((read["asset"], read["path"]))


def _check_history(data: Record, manager: AssetManager, live: Record | None) -> None:
    manifest = data["manifest"]
    evidence = {digest(u): u for u in manifest["uses"]}
    files = {
        (f"{asset['id']}@{asset['version']}", f["path"]): f["sha256"]
        for asset in manifest["assets"]
        for f in asset["files"]
    }
    configs = as_record(data["runtime_configs"], "runtime_configs")
    for key, config in configs.items():
        if digest(as_record(config, "runtime")) != key:
            raise ManifestError(f"runtime configuration SHA-256 mismatch {key}")
    events = records(data, "events")
    used: set[str] = set()
    runtimes: set[str] = set()
    latest = None
    sessions = _Sessions()
    for index, event in enumerate(events):
        try:
            _event(sessions, index, event, evidence, configs, files, manager)
        except (AssetError, KeyError, IndexError, TypeError, ValueError) as exc:
            raise ManifestError(f"event {index}: {exc}") from exc
        used.update(event["uses"])
        if event["runtime_sha256"] is not None:
            latest = event["runtime_sha256"]
            runtimes.add(latest)
    if not events or used != evidence.keys() or runtimes != configs.keys():
        raise ManifestError("incomplete history or unreferenced evidence")
    if canonical(data["resources"]) != canonical(resource_index(manifest, events)):
        raise ManifestError("resource evidence index differs from recorded events")
    if live is not None:
        if latest is None:
            raise ManifestError("no environment runtime to compare")
        current = snapshot(live)
        recorded: Record = configs[latest]
        fields = sorted(
            k
            for k in recorded.keys() | current.keys()
            if k not in recorded
            or k not in current
            or canonical(recorded[k]) != canonical(current[k])
        )
        if fields:
            raise ManifestError(f"live runtime differs in {', '.join(fields)}")


def verify_run(
    path: Path,
    manager: AssetManager | None = None,
    *,
    strict_framework: bool = False,
    manifest_sha256: str | None = None,
    run_sha256: str | None = None,
    runtime_config: dict[str, Any] | None = None,
) -> VerificationReport:
    """Verify the run and its manifest offline, optionally against external pins.

    runtime_config, when supplied, must exactly match the last environment
    event. The file can establish internal consistency, not authorship.
    """
    try:
        data = read_json(Path(path))
        if set(data) != _RUN_KEYS or data["schema"] != RUN_SCHEMA:
            raise ManifestError(f"expected a run with schema {RUN_SCHEMA}")
        checksum = data.pop("run_sha256")
        if digest(data) != checksum or (
            run_sha256 is not None and run_sha256 != checksum
        ):
            raise ManifestError("run SHA-256 mismatch")
        as_record(data["metadata"], "metadata")
        manifest = as_record(data["manifest"], "manifest")
        if data["manifest_sha256"] != manifest.get("manifest_sha256") or (
            manifest_sha256 is not None and manifest_sha256 != data["manifest_sha256"]
        ):
            raise ManifestError("manifest SHA-256 link mismatch")
        offline = offline_manager(manager)
        report = verify_document(manifest, offline, strict_framework)
        if report.ok:
            _check_history(data, offline, runtime_config)
        return report
    except (
        AssetError,
        OSError,
        ValueError,
        KeyError,
        TypeError,
        IndexError,
        RecursionError,
        OverflowError,
    ) as exc:
        return VerificationReport(errors=(str(exc),))
