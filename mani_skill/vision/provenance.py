"""Join verified asset evidence to live visual parts without resolving or loading assets."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .scene import Appearance, ColorOverride, Mesh, Scene

Record = dict[str, Any]


def _buffer(values: NDArray[Any] | None) -> Record | None:
    """Fingerprint decoded content independently of the source file's digest."""
    if values is None:
        return None
    return {
        "shape": list(values.shape),
        "dtype": values.dtype.str,
        "sha256": hashlib.sha256(
            memoryview(np.ascontiguousarray(values)).cast("B")
        ).hexdigest(),
    }


def _mesh(mesh: Mesh) -> Record:
    """Describe attributes that survived compilation, including packed textures."""
    if isinstance(mesh.texture, str):
        raise ValueError("a texture URI alone cannot prove the decoded image")
    return {
        "vertices": _buffer(mesh.vertices),
        "indices": _buffer(mesh.indices),
        "normals": _buffer(mesh.normals),
        "uv": _buffer(mesh.uvs),
        "texture": _buffer(mesh.texture),
        "uv_transform": None
        if mesh.texture_transform is None
        else mesh.texture_transform.tolist(),
    }


def _files(
    manifest: Mapping[str, Any], roots: Mapping[str, Path]
) -> dict[Path, Record]:
    """Index only visual reads proven by the recorder for this native environment."""
    if manifest.get("schema") != "maniskill.asset-experiment/v1":
        raise ValueError("expected a verified asset experiment v1")
    assets = {f"{a['id']}@{a['version']}": a for a in manifest["assets"]}
    files: dict[Path, Record] = {}
    for use in manifest["uses"]:
        if use["operation"] not in ("environment", "observed"):
            continue
        ref = use["asset"]
        asset = assets[ref]
        pins = {f["path"]: f["sha256"] for f in asset["files"]}
        root = roots[ref].resolve()
        for read in use["builder_files"]:
            if read["role"] != "visual_mesh":
                continue
            path = (root / read["path"]).resolve()
            if not path.is_relative_to(root):
                raise ValueError("mesh outside its verified asset root")
            entry = {
                "asset": ref,
                "tree_sha256": asset["tree_sha256"],
                "path": read["path"],
                "sha256": pins[read["path"]],
                "role": "visual_mesh",
            }
            if files.setdefault(path, entry) != entry:
                raise ValueError("ambiguous visual resource identity")
    return files


def visual_manifest(
    scene: Scene,
    appearance: Appearance,
    *,
    assets: Mapping[str, Any],
    roots: Mapping[str, Path],
    classes: Mapping[str, str],
) -> Record:
    """Describe one compiled binding against a verified recorder manifest.

    Give one root per exact asset ref, under an appropriate lease. The caller
    uses AssetRecorder for evidence and verify_manifest for offline validation.
    A role on a collision record cannot authorize a visual binding. Local paths
    stay within this join. World plus instance identifies a replicated actor.
    A segmentation label can address a link with multiple visual parts.
    """
    if scene.surfaces:
        raise NotImplementedError("asset tracing currently covers rigid visuals only")
    files = _files(assets, roots)
    labels = scene.labels
    data: dict[Mesh, tuple[str, Record]] = {}
    meshes: dict[str, Record] = {}
    parts: list[Record] = []
    keys: set[tuple[int, str, str | None, int]] = set()
    observed: set[Path] = set()
    for item in appearance.apply(scene).visuals:
        origin = item.origin
        if origin is None:
            raise ValueError(f"missing visual part correspondence for {item.name!r}")
        key = (item.world, origin.instance, origin.link, origin.part)
        if key in keys:
            raise ValueError("duplicate visual part identity")
        keys.add(key)
        resource = None
        if origin.filename:
            path = Path(origin.filename).resolve()
            if path not in files or item.mesh is None:
                raise ValueError(f"no observed visual mesh for {item.name!r}")
            resource = files[path]
            observed.add(path)
        fingerprint = None
        textured = False
        if item.mesh is not None:
            if item.mesh not in data:
                decoded = _mesh(item.mesh)
                payload = json.dumps(decoded, sort_keys=True, allow_nan=False).encode()
                fingerprint = hashlib.sha256(payload).hexdigest()
                meshes[fingerprint] = decoded
                data[item.mesh] = (fingerprint, decoded)
            fingerprint, decoded = data[item.mesh]
            textured = (
                appearance.textures
                and decoded["texture"] is not None
                and decoded["uv"] is not None
            )
        parts.append(
            {
                "world": item.world,
                "instance": origin.instance,
                "link": origin.link,
                "part": origin.part,
                "part_name": origin.name,
                "semantic_class": classes.get(item.name),
                "label": item.name,
                "segmentation_id": labels[item.name],
                "resource": resource,
                "kind": item.kind,
                "scale": list(item.scale),
                "mesh": fingerprint,
                "base_color_srgb": list(item.color),
                "texture_bound": textured,
            }
        )
    if observed != files.keys():
        raise ValueError("unmatched observed visual file in this experiment")
    return {
        "schema": "ms4.vision.parts/v1",
        "asset_manifest_sha256": assets["manifest_sha256"],
        "labels": labels,
        "meshes": meshes,
        "parts": sorted(parts, key=lambda p: (p["world"], p["label"], p["part"])),
    }


def replay_appearance(record: Mapping[str, Any]) -> Appearance:
    """Recover sampled appearance values from JSON without relying on RNG versions."""
    return Appearance(
        textures=record["textures"],
        shadows=record["shadows"],
        light_direction=(
            tuple(record["light_direction"])
            if record["light_direction"] is not None
            else None
        ),
        light_color=tuple(record["light_color"])
        if record["light_color"] is not None
        else None,
        colors=tuple(
            ColorOverride(c["world"], c["name"], tuple(c["color"]))
            for c in record["colors"]
        ),
    )
