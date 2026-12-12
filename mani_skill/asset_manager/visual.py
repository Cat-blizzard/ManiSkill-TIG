"""Validate the optional MS4 visual parts exchange without importing a renderer."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from ._io import canonical, digest
from ._snapshot import Record, document
from .errors import ManifestError
from .verification import as_record, records

VisualExporter = Callable[[Record, Mapping[str, Path]], Record]

_PART_KEYS = {
    "world",
    "instance",
    "link",
    "part",
    "part_name",
    "semantic_class",
    "label",
    "segmentation_id",
    "resource",
    "kind",
    "scale",
    "mesh",
    "base_color_srgb",
    "texture_bound",
}


def binding_manifest(
    manifest: Record,
    refs: set[str],
    build: Record,
    observed: list[Record],
) -> Record:
    """Scope a v1 manifest to this generation and the current readback only."""
    entries = [a for a in manifest["assets"] if f"{a['id']}@{a['version']}" in refs]
    keys = set(build["uses"])
    uses = [u for u in manifest["uses"] if digest(u) in keys]
    if len(uses) != len(keys) or len(entries) != len(refs):
        raise ManifestError("incomplete asset coverage for visual export")
    return document(
        manifest["framework"], entries, sorted(uses + observed, key=canonical)
    )


def _decoded(meshes: Record) -> None:
    for key, raw in meshes.items():
        mesh = as_record(raw, "decoded mesh")
        if set(mesh) != {
            "vertices",
            "indices",
            "normals",
            "uv",
            "texture",
            "uv_transform",
        }:
            raise ManifestError("invalid decoded mesh fields")
        # The producer defines this wire hash with standard json.dumps separators.
        payload = json.dumps(mesh, sort_keys=True, allow_nan=False).encode()
        if hashlib.sha256(payload).hexdigest() != key:
            raise ManifestError("decoded mesh fingerprint mismatch")
        for name in ("vertices", "indices", "normals", "uv", "texture"):
            if mesh[name] is None and name not in ("vertices", "indices"):
                continue
            array = as_record(mesh[name], name)
            shape: list[int] = array.get("shape", [])
            if (
                set(array) != {"shape", "dtype", "sha256"}
                or type(shape) is not list
                or not shape
                or not all(type(v) is int and v > 0 for v in shape)
                or type(array["dtype"]) is not str
                or not array["dtype"]
                or type(array["sha256"]) is not str
                or not re.fullmatch("[0-9a-f]{64}", array["sha256"])
            ):
                raise ManifestError(f"invalid decoded {name} description")
        transform: list[Any] | None = mesh["uv_transform"]
        if transform is not None and (
            type(transform) is not list
            or len(transform) != 2
            or not all(_vector(row) for row in transform)
        ):
            raise ManifestError("invalid texture transform")
        indices: list[int] = mesh["indices"]["shape"]
        if len(indices) != 1 or indices[0] % 3:
            raise ManifestError("invalid triangle index layout")
        count = mesh["vertices"]["shape"][0]
        if (
            mesh["vertices"]["shape"] != [count, 3]
            or mesh["uv"] is not None
            and mesh["uv"]["shape"] != [count, 2]
            or mesh["normals"] is not None
            and mesh["normals"]["shape"] != [count, 3]
        ):
            raise ManifestError("incompatible decoded attribute shapes")


def _sources(manifest: Record) -> dict[tuple[str, str], Record]:
    files: dict[tuple[str, str], Record] = {}
    for asset in manifest["assets"]:
        ref = f"{asset['id']}@{asset['version']}"
        for item in asset["files"]:
            path = item["path"]
            files[ref, path] = {
                "asset": ref,
                "path": path,
                "role": "visual_mesh",
                "sha256": item["sha256"],
                "tree_sha256": asset["tree_sha256"],
            }
    # Require a current visual reference, independently of the collision graph.
    return {
        (u["asset"], f["path"]): files[u["asset"], f["path"]]
        for u in manifest["uses"]
        if u["operation"] == "observed"
        for f in u["builder_files"]
        if f["role"] == "visual_mesh"
    }


def _vector(value: Any) -> bool:
    fields: list[Any] = value
    return (
        type(fields) is list
        and len(fields) == 3
        and all(type(v) in (float, int) and math.isfinite(v) for v in fields)
    )


def validate_visual(data: Record, manifest: Record, config: Record) -> None:
    """Check labels, independent part keys, source roles and decoded fingerprints."""
    if (
        set(data) != {"schema", "asset_manifest_sha256", "labels", "meshes", "parts"}
        or data["schema"] != "ms4.vision.parts/v1"
        or data["asset_manifest_sha256"] != manifest["manifest_sha256"]
    ):
        raise ManifestError("invalid visual schema or asset manifest link")
    vision = as_record(config.get("vision"), "vision runtime")
    labels = as_record(data["labels"], "labels")
    if (
        canonical(labels) != canonical(vision.get("labels"))
        or not all(type(n) is int and n > 0 for n in labels.values())
        or len(set(labels.values())) != len(labels)
    ):
        raise ManifestError("visual labels differ or are ambiguous")
    meshes = as_record(data["meshes"], "meshes")
    _decoded(meshes)
    expected = _sources(manifest)
    observed: set[tuple[str, str]] = set()
    used: set[str] = set()
    seen: set[tuple[int, str, str | None, int]] = set()
    for part in records(data, "parts"):
        if set(part) != _PART_KEYS:
            raise ManifestError("invalid visual part fields")
        world, instance, link, index = (
            part[k] for k in ("world", "instance", "link", "part")
        )
        key = (world, instance, link, index)
        if (
            type(world) is not int
            or not -1 <= world < config["num_envs"]
            or type(instance) is not str
            or not instance
            or type(part["kind"]) is not str
            or not part["kind"]
            or type(index) is not int
            or index < 0
            or any(
                v is not None and type(v) is not str
                for v in (link, part["part_name"], part["semantic_class"])
            )
            or key in seen
        ):
            raise ManifestError("invalid or duplicate visual part identity")
        seen.add(key)
        if (
            type(part["segmentation_id"]) is not int
            or labels.get(part["label"]) != part["segmentation_id"]
        ):
            raise ManifestError("visual part segmentation does not match label table")
        if (
            not _vector(part["scale"])
            or not _vector(part["base_color_srgb"])
            or any(not 0 <= v <= 1 for v in part["base_color_srgb"])
        ):
            raise ManifestError("invalid visual dimensions or colour")
        mesh = part["mesh"]
        if mesh is not None:
            if mesh not in meshes or part["kind"] != "mesh":
                raise ManifestError("missing decoded mesh for visual part")
            used.add(mesh)
        elif part["kind"] == "mesh":
            raise ManifestError("visual mesh has no decoded evidence")
        source = part["resource"]
        if source is not None:
            entry = as_record(source, "visual resource")
            if (
                type(entry.get("asset")) is not str
                or type(entry.get("path")) is not str
            ):
                raise ManifestError("missing visual resource identity")
            identity = (entry["asset"], entry["path"])
            if mesh is None or entry != expected.get(identity):
                raise ManifestError(
                    "unverified visual resource, role or content digest"
                )
            observed.add((entry["asset"], entry["path"]))
        textures = as_record(vision.get("appearance"), "appearance").get("textures")
        bound = (
            mesh is not None
            and textures is True
            and meshes[mesh]["uv"] is not None
            and meshes[mesh]["texture"] is not None
        )
        if type(textures) is not bool or part["texture_bound"] is not bound:
            raise ManifestError("inconsistent texture binding evidence")
    if observed != expected.keys() or used != meshes.keys():
        raise ManifestError("incomplete visual source coverage or unused decoded mesh")
