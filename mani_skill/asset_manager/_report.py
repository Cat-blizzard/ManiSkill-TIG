"""Read-only projections of verified run data. No scanning or inference of new reads."""

from __future__ import annotations

from ._io import digest
from ._snapshot import Record

_File = tuple[str, str]


def _paths(keys: set[_File]) -> list[Record]:
    return [{"asset": ref, "path": name} for ref, name in sorted(keys)]


def _io(event: Record) -> set[_File]:
    return {(item["asset"], item["path"]) for item in event["observed_reads"]}


def _changes(
    previous: int, before: Record, after: Record, uses: dict[str, Record]
) -> Record:
    def builder(event: Record) -> set[tuple[str, str, str]]:
        return {
            (uses[key]["asset"], f["path"], f["role"])
            for key in event["uses"]
            for f in uses[key]["builder_files"]
        }

    def names(keys: set[tuple[str, str, str]]) -> list[Record]:
        return [
            {"asset": ref, "path": name, "role": role}
            for ref, name, role in sorted(keys)
        ]

    old, new = builder(before), builder(after)
    reads = None
    if before["observed_reads"] is not None and after["observed_reads"] is not None:
        a, b = _io(before), _io(after)
        reads = {
            "both_windows": _paths(a & b),
            "earlier_only": _paths(a - b),
            "later_only": _paths(b - a),
        }
    return {
        "previous_build": previous,
        "topology_changed": before["topology_sha256"] != after["topology_sha256"],
        "builder_added": names(new - old),
        "builder_removed": names(old - new),
        "positive_io": reads,
    }


def explanation(data: Record, warnings: tuple[str, ...]) -> Record:
    """Compare each scene replacement with the prior build of that session."""
    manifest = data["manifest"]
    assets: list[Record] = []
    roles: dict[_File, list[str]] = {}
    for asset in manifest["assets"]:
        ref = f"{asset['id']}@{asset['version']}"
        assets.append(
            {
                "asset": ref,
                **{
                    k: asset[k]
                    for k in (
                        "origin",
                        "entrypoint",
                        "source",
                        "revision",
                        "tree_sha256",
                        "dependencies",
                        "license",
                        "redistribution",
                    )
                },
            }
        )
        for item in asset["files"]:
            roles[ref, item["path"]] = item["roles"]

    events = data["events"]
    uses = {digest(u): u for u in manifest["uses"]}
    previous: dict[int, int] = {}
    timeline: list[Record] = []
    for i, event in enumerate(events):
        op = event["operation"]
        details = event["details"]
        session = i if op == "build" else details.get("session")
        generation = 0 if op == "build" else details.get("generation")
        delta = None
        if op == "build":
            previous[i] = i
        if details.get("scene_changed"):
            last = previous[session]
            delta = _changes(last, events[last], event, uses)
            previous[session] = i
        runtime = None
        if event["runtime_sha256"] is not None:
            cfg = data["runtime_configs"][event["runtime_sha256"]]
            compiled = cfg["simulation"]["compiled"]
            runtime = {
                "sha256": event["runtime_sha256"],
                "env_id": cfg["env_id"],
                "worlds": cfg["num_envs"],
                "backend": cfg["backend"]["physics_backend"],
                "solver": compiled["solver_implementation"],
                "device": compiled.get("model_device"),
            }
        timeline.append(
            {
                "event": i,
                "operation": op,
                "session": session,
                "generation": generation,
                "requests": event["requests"],
                "runtime": runtime,
                "reset": details.get("reset"),
                "observation_clock": event["observation_clock"],
                "topology_sha256": event["topology_sha256"],
                "visual_parts": len(details["visual"]["parts"])
                if "visual" in details
                else None,
                "positive_io_files": None
                if event["observed_reads"] is None
                else len(event["observed_reads"]),
                "rebuild": delta,
            }
        )
    return {
        "run_sha256": data["run_sha256"],
        "manifest_sha256": data["manifest_sha256"],
        "warnings": list(warnings),
        "assets": assets,
        "events": timeline,
        "resources": [
            {**row, "roles": roles[row["asset"], row["path"]]}
            for row in data["resources"]
        ],
    }
