"""Match source declarations and actually observed reads to selected resources."""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .errors import IntegrityError, ResourceError
from .integration import ParsedModel, check_description
from .manager import ResolvedAsset
from .model import AssetRef
from .resources import ResourceGraph

FileUse = tuple[Path, str]


def _filenames(builders: Iterable[Any]) -> set[FileUse]:
    files: set[FileUse] = set()
    for builder in builders:
        for link in getattr(builder, "link_builders", [builder]):
            for role, records in (
                ("collision_mesh", link.collision_records),
                ("visual_mesh", link.visual_records),
            ):
                for record in records:
                    path = getattr(record, "filename", None)
                    if path:
                        files.add((Path(os.path.abspath(path)), role))
    return files


@dataclass(frozen=True)
class Evidence:
    asset: AssetRef
    operation: str
    source_sha256: Mapping[str, str]
    builder_files: tuple[tuple[str, str], ...]
    runtime: Mapping[str, str | None] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "asset": str(self.asset),
            "operation": self.operation,
            "source_sha256": dict(self.source_sha256),
            "builder_files": [
                {"path": p, "role": role} for p, role in self.builder_files
            ],
            "runtime": dict(self.runtime) if self.runtime else None,
        }


def _relative(
    asset: ResolvedAsset,
    graph: ResourceGraph,
    observed: set[FileUse],
    covered: set[FileUse],
) -> tuple[tuple[str, str], ...]:
    names: list[tuple[str, str]] = []
    logical = {asset.root / f.path: f.path for f in graph.referenced_files}
    physical: dict[Path, list[str]] = {}
    for path, name in logical.items():
        physical.setdefault(path.resolve(), []).append(name)
    for path, role in observed:
        if path in logical:
            name = logical[path]
        else:
            matches = physical.get(path.resolve(), [])
            if len(matches) != 1:
                continue
            name = matches[0]
        names.append((name, role))
        covered.add((path, role))
    if asset.path.suffix.lower() == ".urdf":
        required = {
            (edge.child, edge.role)
            for edge in graph.references
            if edge.parent == graph.entrypoint
            and edge.role in {"collision_mesh", "visual_mesh"}
        }
        if missing := required.difference(names):
            raise IntegrityError(
                f"{graph.asset}: builder missing URDF mesh records {sorted(missing)}"
            )
    return tuple(sorted(set(names)))


def _complete(observed: set[FileUse], covered: set[FileUse]) -> None:
    if unknown := observed - covered:
        paths = ", ".join(f"{role} {path}" for path, role in sorted(unknown))
        raise IntegrityError(f"builder used unaccounted files: {paths}")


def from_loader(asset: ResolvedAsset, graph: ResourceGraph, result: object) -> Evidence:
    if not isinstance(result, ParsedModel):
        return Evidence(graph.asset, "callback", {}, ())
    if result.asset != graph.asset:
        raise IntegrityError(f"requested {graph.asset}, parser returned {result.asset}")
    if asset.path.suffix.lower() == ".urdf":
        check_description(graph, result.source_sha256)
    observed = _filenames(
        b
        for key, group in result.data.items()
        if key.endswith("_builders")
        for b in group
    )
    covered: set[FileUse] = set()
    files = _relative(asset, graph, observed, covered)
    _complete(observed, covered)
    return Evidence(graph.asset, "parse", result.source_sha256.copy(), files)


def from_environment(
    env: Any,
    assets: tuple[ResolvedAsset, ...],
    graphs: tuple[ResourceGraph, ...],
    selected: set[AssetRef],
    *,
    existing: bool,
    info: dict[str, Any],
) -> tuple[Evidence, ...]:
    """Match geometry inputs separately from the actual XML hashes reported by BaseAgent."""
    sim = env.scene.physics_sim
    backend = info["backend"]["physics_backend"]
    if not backend.startswith("newton.") or sim is not env.scene.render_sim:
        raise ResourceError("environment readback requires the shared Newton scene")
    geometry = getattr(sim, "get_geometry_sources", None)
    if geometry is None:
        # Older source archives predate the immutable compilation snapshot.
        observed = _filenames(
            entity.builder
            for group in (sim.actors, sim.articulations)
            for entity in group.values()
        )
    else:
        observed = {
            (Path(part.filename), part.role + "_mesh")
            for part in geometry()
            if part.filename
        }
    robot = env.agent
    model: Path | None = None
    if robot is not None:
        description = robot.urdf_path or robot.mjcf_path or robot.usd_path
        if not description:
            raise ResourceError("cannot identify the agent description")
        model = Path(description).resolve()
    runtime = {
        "env_id": info["env_id"],
        "backend": backend,
        "solver": info["simulation"]["compiled"]["solver_implementation"],
    }
    uses: list[Evidence] = []
    covered: set[FileUse] = set()
    seen: set[Path] = set()
    for asset, graph in zip(assets, graphs, strict=True):
        if graph.asset not in selected:
            continue
        entry = asset.path.resolve()
        if entry in seen:
            raise IntegrityError(f"multiple requested identities for {entry}")
        seen.add(entry)
        hashes: dict[str, str] = {}
        if entry == model:
            hashes = dict(info["robot_description_sha256"] or {})
            if entry.suffix.lower() == ".urdf":
                check_description(graph, hashes)
        elif not any(path.resolve() == entry for path, _ in observed):
            raise IntegrityError(
                f"{graph.asset}: no evidence of this entry in the environment"
            )
        files = _relative(asset, graph, observed, covered)
        uses.append(
            Evidence(
                graph.asset,
                "observed" if existing else "environment",
                hashes,
                files,
                runtime,
            )
        )
    if model and model not in seen:
        raise IntegrityError(f"unaccounted robot description: {model}")
    _complete(observed, covered)
    return tuple(uses)
