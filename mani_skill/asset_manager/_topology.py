"""Join compiled geometry inputs to portable asset names and world membership."""

from __future__ import annotations

import os
from collections import defaultdict
from pathlib import Path
from typing import Any

from ._evidence import Evidence
from ._snapshot import Record
from .errors import IntegrityError, ManifestError
from .manager import ResolvedAsset
from .verification import records


def builder_topology(
    sim: Any,
    worlds: int,
    assets: tuple[ResolvedAsset, ...],
    uses: tuple[Evidence, ...],
) -> Record:
    """Read the current MS4 builder contract. Never export host paths or packed IDs."""
    roots = {a.spec.ref: a.root for a in assets}
    logical: dict[tuple[Path, str], list[Record]] = defaultdict(list)
    physical: dict[tuple[Path, str], list[Record]] = defaultdict(list)
    for use in uses:
        for name, role in use.builder_files:
            path = roots[use.asset] / name
            source = {"asset": str(use.asset), "path": name}
            logical[path, role].append(source)
            physical[path.resolve(), role].append(source)
    parts: list[Record] = []

    def append(
        instance: str,
        link: str | None,
        scope: str | list[int] | None,
        role: str,
        index: int,
        record_type: str,
        filename: str | None,
    ) -> None:
        """Join a single local declaration to portable resource identities."""
        sources: list[Record] = []
        if filename:
            path = Path(os.path.abspath(filename))
            kind = role + "_mesh"
            sources = logical.get((path, kind)) or physical[path.resolve(), kind]
            if not sources:
                raise IntegrityError(f"unaccounted {role} on {instance}: {path}")
        parts.append(
            {
                "instance": instance,
                "link": link,
                "worlds": scope,
                "role": role,
                "part": index,
                "record_type": record_type,
                "sources": sources,
            }
        )

    geometry = getattr(sim, "get_geometry_sources", None)
    if geometry is not None:
        for source in geometry():
            membership = source.worlds
            append(
                source.instance,
                source.link,
                membership if isinstance(membership, str) else list(membership),
                source.role,
                source.part,
                source.record_type,
                source.filename,
            )
    else:
        # Legacy archives and third-party probes can only expose retained builders.
        def legacy(
            instance: str, link: str | None, builder: Any, scope: str | list[int] | None
        ) -> None:
            """Convert older builder records into the same portable fields."""
            for role, items in (
                ("visual", builder.visual_records),
                ("collision", builder.collision_records),
            ):
                for index, item in enumerate(items):
                    append(
                        instance,
                        link,
                        scope,
                        role,
                        index,
                        type(item).__name__,
                        getattr(item, "filename", None),
                    )

        for name, actor in sorted(sim.actors.items()):
            scope: str | list[int] | None = None
            if getattr(actor, "is_shared", False):
                scope = "shared"
            elif hasattr(actor, "worlds"):
                scope = (
                    "all" if actor.worlds is None else [int(w) for w in actor.worlds]
                )
            legacy(name, None, actor.builder, scope)
        for name, robot in sorted(sim.articulations.items()):
            matrix = getattr(robot, "link_body_indices", None)
            scope = "all" if matrix is not None and matrix.shape[0] == worlds else None
            for link in robot.builder.link_builders:
                legacy(name, link.link_name, link, scope)
    return {"worlds": worlds, "parts": parts}


def validate_topology(data: Record, worlds: int, uses: list[Record]) -> None:
    if (
        set(data) != {"worlds", "parts"}
        or type(data["worlds"]) is not int
        or type(worlds) is not int
        or worlds <= 0
        or data["worlds"] != worlds
    ):
        raise ManifestError("topology world count differs from runtime")
    expected = {
        (u["asset"], f["path"], f["role"]) for u in uses for f in u["builder_files"]
    }
    observed: set[tuple[str, str, str]] = set()
    ordinals: dict[tuple[str, str | None, str], int] = defaultdict(int)
    for part in records(data, "parts"):
        if set(part) != {
            "instance",
            "link",
            "worlds",
            "role",
            "part",
            "record_type",
            "sources",
        }:
            raise ManifestError("unexpected builder fields")
        key = (part["instance"], part["link"], part["role"])
        if (
            type(key[0]) is not str
            or not key[0]
            or (key[1] is not None and type(key[1]) is not str)
            or key[2] not in ("collision", "visual")
            or type(part["record_type"]) is not str
            or not part["record_type"]
            or type(part["part"]) is not int
            or part["part"] != ordinals[key]
        ):
            raise ManifestError("invalid builder identity or part ordinal")
        ordinals[key] += 1
        scope = part["worlds"]
        if scope not in ("all", "shared", None):
            selected: list[int] = scope
            if (
                type(selected) is not list
                or len(set(selected)) != len(selected)
                or any(type(w) is not int or not 0 <= w < worlds for w in selected)
            ):
                raise ManifestError("invalid builder world selection")
        for source in records(part, "sources"):
            if set(source) != {"asset", "path"}:
                raise ManifestError("invalid builder resource identity")
            observed.add((source["asset"], source["path"], key[2] + "_mesh"))
    if observed != expected:
        raise ManifestError("builder file coverage differs from load evidence")


def match_parts(topology: Record, visual: Record) -> None:
    """Cross-check the shared MS4 scene against the rigid v1 visual producer."""
    by_key = {
        (row["instance"], row["link"], row["part"]): row
        for row in topology["parts"]
        if row["role"] == "visual"
    }
    worlds: dict[tuple[str, str | None, int], set[int]] = defaultdict(set)
    for part in visual["parts"]:
        key = (part["instance"], part["link"], part["part"])
        if key not in by_key:
            raise ManifestError(f"visual part lacks native builder {key}")
        # NewtonSource names an actor directly and a link as instance/link.
        # A valid label-ID pair alone could belong to another owner of the same file.
        instance, link, _ = key
        owner = instance if link is None else f"{instance}/{link}"
        if part["label"] != owner:
            raise ManifestError(f"visual label does not match native owner {key}")
        record_type = by_key[key]["record_type"]
        if (
            not record_type.endswith("VisualRecord")
            or record_type.removesuffix("VisualRecord").lower() != part["kind"]
        ):
            raise ManifestError(f"visual kind does not match native builder {key}")
        sources = by_key[key]["sources"]
        resource = part["resource"]
        expected = (
            []
            if resource is None
            else [
                {"asset": resource["asset"], "path": resource["path"]},
            ]
        )
        if sources != expected:
            raise ManifestError(f"ambiguous or inconsistent visual source on {key}")
        worlds[key].add(part["world"])
    for key, row in by_key.items():
        scope = row["worlds"]
        if scope is None:
            continue
        found = worlds[key]
        if scope == "all":
            # The verifier may receive an untrusted, extremely large world count.
            valid = len(found) == topology["worlds"] and -1 not in found
        else:
            valid = found == ({-1} if scope == "shared" else set(scope))
        if not valid:
            raise ManifestError(f"inconsistent visual world coverage for {key}")
