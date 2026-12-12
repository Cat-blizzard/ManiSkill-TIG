"""Read external dependencies only, leaving geometry and physics to existing loaders."""

from __future__ import annotations

import importlib
import shlex
import struct
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, cast
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree as ET

from ._io import parse_json
from .errors import ResourceError


@dataclass(frozen=True)
class ResourceLink:
    """A child path relative to the referring file and its semantic role."""

    path: str
    role: str


def xml_root(path: Path) -> ET.Element:
    """Read XML with entity expansion, DTDs and external references disabled."""
    try:
        parser = importlib.import_module("defusedxml.ElementTree")
    except ImportError as exc:
        raise ResourceError("XML inspection needs defusedxml") from exc
    try:
        root: ET.Element = parser.fromstring(path.read_bytes(), forbid_dtd=True)
    except (ValueError, ET.ParseError, LookupError) as exc:
        raise ResourceError(f"cannot parse XML {path}: {exc}") from exc
    return root


def uri_links(value: str, role: str) -> Iterable[ResourceLink]:
    if type(value) is not str or not value:
        raise ResourceError(f"invalid {role} URI")
    if value.lower().startswith("data:"):
        return
    uri = urlsplit(value)
    if uri.scheme or uri.netloc or uri.query or uri.fragment:
        raise ResourceError(f"unsupported external {role} URI {value!r}")
    yield ResourceLink(unquote(uri.path, errors="strict"), role)


def gltf_document(stream: BinaryIO, file_size: int, *, binary: bool) -> dict[str, Any]:
    """Read the glTF JSON, leaving any GLB binary chunk at the current offset."""
    if binary:
        header = stream.read(20)
        if len(header) != 20:
            raise ResourceError("truncated GLB header")
        magic, version, size, length, tag = struct.unpack("<4sIII4s", header)
        if (
            magic != b"glTF"
            or version != 2
            or tag != b"JSON"
            or size != file_size
            or length > size - 20
            or length % 4
        ):
            raise ResourceError("invalid GLB v2 header or JSON chunk")
        raw = stream.read(length)
    else:
        raw = stream.read()
    document = parse_json(raw.decode("utf-8-sig"))
    if document.get("asset", {}).get("version") != "2.0":
        raise ResourceError("expected glTF 2.0")
    return document


def gltf(path: Path) -> Iterable[ResourceLink]:
    with path.open("rb") as stream:
        document = gltf_document(
            stream, path.stat().st_size, binary=path.suffix.lower() == ".glb"
        )
    for section, role in (("buffers", "buffer"), ("images", "texture")):
        entries: list[Any] = document.get(section, [])
        if type(entries) is not list:
            raise ResourceError(f"expected glTF {section} array")
        for item in entries:
            if type(item) is not dict:
                raise ResourceError(f"invalid glTF {section} element")
            if "uri" in item:
                yield from uri_links(cast(str, item["uri"]), role)


def collada(path: Path) -> Iterable[ResourceLink]:
    root = xml_root(path)
    for image in root.findall(".//{*}image/{*}init_from"):
        ref = image.find("{*}ref")
        text = (ref.text if ref is not None else image.text) or ""
        if text.strip() and not text.strip().startswith("#"):
            yield from uri_links(text.strip(), "texture")


def obj(path: Path) -> Iterable[ResourceLink]:
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if not line.lstrip().startswith("mtllib"):
                continue
            parts = shlex.split(line, comments=True)
            if not parts or parts[0] != "mtllib":
                continue
            if len(parts) < 2:
                raise ResourceError("empty OBJ mtllib")
            for filename in parts[1:]:
                yield ResourceLink(filename, "material")


def _texture(tokens: list[str]) -> str:
    # Wavefront allows vector options with one, two or three numbers.
    index = 0
    while index < len(tokens) and tokens[index].startswith("-"):
        key = tokens[index].lower()
        index += 1
        if key in {"-s", "-o", "-t"}:
            start = index
            while index < min(len(tokens), start + 3):
                try:
                    float(tokens[index])
                except ValueError:
                    break
                index += 1
            if index == start:
                raise ResourceError(f"expected a numeric argument to {key}")
        elif key == "-mm":
            index += 2
        elif key in {
            "-blendu",
            "-blendv",
            "-boost",
            "-bm",
            "-cc",
            "-clamp",
            "-imfchan",
            "-texres",
            "-type",
            "-colorspace",
        }:
            index += 1
        else:
            raise ResourceError(f"unsupported texture map option {key}")
    if index >= len(tokens):
        raise ResourceError("missing MTL texture filename")
    return " ".join(tokens[index:])


def mtl(path: Path) -> Iterable[ResourceLink]:
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            fields = line.split(maxsplit=1)
            if not fields:
                continue
            op = fields[0].lower()
            if op.startswith("map_") or op in {"bump", "disp", "decal", "refl", "norm"}:
                yield ResourceLink(
                    _texture(shlex.split(line, comments=True)[1:]), "texture"
                )


def ply(path: Path) -> Iterable[ResourceLink]:
    with path.open("rb") as stream:
        # Binary PLY still stores the header as ASCII.
        if stream.readline(128).strip() != b"ply":
            raise ResourceError("missing PLY magic")
        for _ in range(65_536):
            raw = stream.readline(65_536)
            if not raw or len(raw) == 65_536:
                break
            if raw.strip() == b"end_header":
                return
            parts = raw.split(None, 2)
            if (
                len(parts) == 3
                and parts[0] == b"comment"
                and parts[1].lower() == b"texturefile"
            ):
                yield ResourceLink(parts[2].strip().decode(), "texture")
    raise ResourceError("missing or excessive PLY header")


USD_LAYERS = frozenset({".usd", ".usda", ".usdc"})


def usd(path: Path) -> Iterable[ResourceLink]:
    """Inspect each local layer with OpenUSD, including binary USDC files."""
    try:
        utils = importlib.import_module("pxr.UsdUtils")
    except ImportError as exc:
        raise ResourceError(
            "USD inspection needs the optional mani-skill[usd] extra"
        ) from exc
    try:
        groups: tuple[list[str], list[str], list[str]] = (
            utils.ExtractExternalReferences(str(path))
        )
    except Exception as exc:
        raise ResourceError(f"OpenUSD cannot inspect {path}: {exc}") from exc
    for category, names in zip(
        ("sublayer", "reference", "payload"), groups, strict=True
    ):
        for name in names:
            suffix = Path(name).suffix.lower()
            if "<UDIM>" in name or "[" in name or "]" in name:
                raise ResourceError(
                    f"unsupported tiled or packaged USD reference {name!r}"
                )
            role = category
            if category == "reference" and suffix not in USD_LAYERS | {".usdz"}:
                if suffix in {
                    ".png",
                    ".jpg",
                    ".jpeg",
                    ".tif",
                    ".tiff",
                    ".exr",
                    ".hdr",
                    ".tx",
                    ".webp",
                }:
                    role = "texture"
                elif suffix in {".mdl", ".mtlx"}:
                    role = "material"
                else:
                    role = "usd_asset"
            yield ResourceLink(name, role)
