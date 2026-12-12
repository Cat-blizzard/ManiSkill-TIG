"""Resolve authored URDF and MJCF paths without compiling physics."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from xml.etree import ElementTree as ET

from ._formats import xml_root
from .errors import ResourceError
from .model import AssetSpec

# The callback checks root containment and pins before reading any child.
Register = Callable[[Path, Path, str, bool], Path]


def local_name(value: str) -> str:
    if not value or not value.isprintable() or ":" in value or "\\" in value:
        raise ResourceError(f"expected a local resource path, got {value!r}")
    return value


def _urdf_name(value: str) -> str:
    for prefix in ("package://", "file://"):
        if value.startswith(prefix):
            value = value[len(prefix) :]
            break
    return local_name(value)


def urdf(path: Path, root: Path, spec: AssetSpec, add: Register) -> None:
    model = xml_root(path)
    if model.tag != "robot":
        raise ResourceError(f"expected a URDF robot, found {model.tag!r}")
    is_entry = path == root / spec.entrypoint
    package = root / spec.package_dir if is_entry and spec.package_dir else path.parent
    srdf = root / spec.srdf if is_entry and spec.srdf else path.with_suffix(".srdf")
    if (is_entry and spec.srdf) or srdf.exists() or srdf.is_symlink():
        add(path, srdf, "srdf", True)
    for part in ("visual", "collision"):
        for mesh in model.findall(f".//{part}/geometry/mesh"):
            name = _urdf_name(mesh.get("filename", ""))
            add(path, package / name, f"{part}_mesh", True)
    for image in model.iter("texture"):
        if "filename" in image.attrib:
            add(path, package / _urdf_name(image.attrib["filename"]), "texture", True)


def _search(main: Path, owner: Path, filename: str, prefix: str = "") -> Path:
    # MuJoCo tries the model directory (plus any compiler directory) first.
    # For elements from included XML it can also open owner-relative paths.
    name = local_name(filename)
    primary = main.parent / prefix / name
    if primary.is_file() or owner == main:
        return primary
    fallback = owner.parent / name
    return fallback if fallback.is_file() else primary


def mjcf(path: Path, add: Register) -> None:
    """Expand include contexts, collect compiler settings, then resolve each asset."""
    sources: list[tuple[Path, ET.Element]] = []
    compiler: dict[str, str] = {}
    seen = {path}
    pending: list[tuple[Path, ET.Element]] = [(path, xml_root(path))]
    if pending[0][1].tag != "mujoco":
        raise ResourceError("expected MJCF with a <mujoco> root")
    while pending:
        owner, element = pending.pop()
        if element.tag == "include":
            target = _search(path, owner, element.get("file", ""))
            resolved = add(owner, target, "include", False)
            if resolved in seen:
                raise ResourceError(f"cyclic or duplicate MJCF include {resolved}")
            seen.add(resolved)
            # MuJoCo discards the root tag of included documents.
            pending.extend((resolved, child) for child in reversed(xml_root(resolved)))
            continue
        if element.tag == "compiler":
            compiler.update(element.attrib)
        elif element.tag in {"mesh", "skin", "hfield", "texture", "model", "flexcomp"}:
            sources.append((owner, element))
        pending.extend((owner, child) for child in reversed(element))

    strip = compiler.get("strippath", "false").lower() == "true"
    for owner, element in sources:
        key = "texturedir" if element.tag == "texture" else "meshdir"
        prefix = compiler.get(key, compiler.get("assetdir", ""))
        if prefix:
            local_name(prefix)
        if element.tag == "model":
            prefix = ""
        attrs = ["file"]
        if element.tag == "texture":
            attrs += [
                "file" + face
                for face in ("left", "right", "front", "back", "up", "down")
            ]
        for attr in attrs:
            name = element.get(attr)
            if not name:
                continue
            if strip:
                name = os.path.basename(name.replace("\\", "/"))
            target = _search(path, owner, name, prefix)
            role = {"hfield": "heightfield", "flexcomp": "flex_mesh"}.get(
                element.tag, element.tag
            )
            add(owner, target, role, True)
