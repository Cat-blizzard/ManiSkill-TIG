"""Authored glTF 2.0 visual metadata and reusable, immutable encoded images."""

from __future__ import annotations

import base64
import hashlib
import io
import posixpath
import struct
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from threading import RLock
from typing import Any
from urllib.parse import unquote_to_bytes

from ._formats import gltf_document, uri_links
from ._io import canonical, digest, parse_json, safe_path
from ._snapshot import Record
from .errors import ResourceError
from .reader import AssetReader


@dataclass(frozen=True)
class GltfMaterials:
    """Source image bytes are indexed in authored order. No device or file handles."""

    _json: bytes = field(repr=False)
    images: tuple[bytes, ...] = field(repr=False)

    def describe(self) -> Record:
        """Return detached primitive assignments and image fingerprints."""
        return parse_json(self._json.decode())

    @property
    def nbytes(self) -> int:
        """Payload budget, excluding Python object overhead."""
        return len(self._json) + sum(map(len, self.images))


def _number(value: Any, label: str) -> int:
    if type(value) is not int or value < 0:
        raise ResourceError(f"invalid glTF {label} {value!r}")
    return value


def _index(doc: Record, section: str, index: Any) -> Record:
    i = _number(index, section)
    items: list[Record] = doc.get(section, [])
    if type(items) is not list or i >= len(items) or type(items[i]) is not dict:
        raise ResourceError(f"invalid glTF {section} index {i}")
    return items[i]


class _Images:
    def __init__(self, reader: AssetReader, name: str, doc: Record, chunk: memoryview):
        self.reader = reader
        self.name = name
        self.doc = doc
        self.chunk = chunk
        self.buffers: dict[int, memoryview] = {}

    def uri(self, uri: str, role: str) -> tuple[str | None, bytes]:
        links = list(uri_links(uri, role))
        if not links:
            header, sep, body = uri.partition(",")
            if not sep:
                raise ResourceError("invalid glTF embedded URI")
            encoded = unquote_to_bytes(body)
            return None, base64.b64decode(
                encoded, validate=True
            ) if header.lower().endswith(";base64") else encoded
        path = safe_path(
            posixpath.normpath(
                posixpath.join(
                    posixpath.dirname(self.name),
                    links[0].path,
                )
            )
        )
        if not any(
            e.parent == self.name and e.child == path and e.role == role
            for e in self.reader.graph.references
        ):
            raise ResourceError(f"unverified glTF {role} reference {path}")
        return path, self.reader.read_bytes(path)

    def view(self, index: int) -> bytes:
        view = _index(self.doc, "bufferViews", index)
        n = _number(view["buffer"], "buffer")
        buffer = _index(self.doc, "buffers", n)
        if n not in self.buffers:
            if "uri" in buffer:
                data = memoryview(self.uri(buffer["uri"], "buffer")[1])
            elif n == 0 and self.chunk:
                data = self.chunk
            else:
                raise ResourceError("missing glTF image buffer")
            length = _number(buffer["byteLength"], "buffer length")
            if length > len(data):
                raise ResourceError("truncated glTF image buffer")
            self.buffers[n] = data[:length]
        start = _number(view.get("byteOffset", 0), "image offset")
        end = start + _number(view["byteLength"], "image length")
        if end > len(self.buffers[n]) or end <= start:
            raise ResourceError("invalid glTF image bufferView range")
        return bytes(self.buffers[n][start:end])

    def image(self, item: Record) -> tuple[Record, bytes]:
        if ("uri" in item) == ("bufferView" in item):
            raise ResourceError("expected exactly one glTF image source")
        path = None
        if "uri" in item:
            path, payload = self.uri(item["uri"], "texture")
            storage = "external" if path is not None else "data_uri"
        else:
            payload = self.view(item["bufferView"])
            storage = "buffer_view"
        return {
            "storage": storage,
            "path": path,
            "buffer_view": item.get("bufferView"),
            "name": item.get("name"),
            "mime_type": item.get("mimeType"),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "size": len(payload),
        }, payload


def _material(doc: Record, item: Record) -> Record:
    slots: dict[str, Record] = {}
    pbr = item.get("pbrMetallicRoughness", {})
    for channel, owner in (
        ("baseColorTexture", pbr),
        ("metallicRoughnessTexture", pbr),
        ("normalTexture", item),
        ("occlusionTexture", item),
        ("emissiveTexture", item),
    ):
        if channel not in owner:
            continue
        binding = owner[channel]
        texture = _index(doc, "textures", binding["index"])
        image = texture.get("source")
        if image is not None:
            _index(doc, "images", image)
        transform = binding.get("extensions", {}).get("KHR_texture_transform", {})
        uv = transform.get("texCoord", binding.get("texCoord", 0))
        slots[channel] = {
            "texture": binding["index"],
            "image": image,
            "uv_set": _number(uv, "UV set"),
        }
    factors = {
        k: pbr[k]
        for k in ("baseColorFactor", "metallicFactor", "roughnessFactor")
        if k in pbr
    }
    return {
        "name": item.get("name"),
        "definition_sha256": digest(item),
        "pbr_factors": factors,
        "slots": slots,
    }


def _load(reader: AssetReader, name: str, tree: str) -> GltfMaterials:
    suffix = Path(name).suffix.lower()
    if suffix not in (".glb", ".gltf"):
        raise ResourceError(f"expected .glb or .gltf, got {name}")
    raw = reader.read_bytes(name)
    source = io.BytesIO(raw)
    doc = gltf_document(source, len(raw), binary=suffix == ".glb")
    offset = source.tell()
    chunk = memoryview(b"")
    if offset < len(raw):
        length, tag = struct.unpack_from("<I4s", raw, offset)
        if tag == b"BIN\x00":
            if length % 4 or offset + 8 + length > len(raw):
                raise ResourceError("invalid GLB binary chunk")
            chunk = memoryview(raw)[offset + 8 : offset + 8 + length]
    images = _Images(reader, name, doc, chunk)
    pairs = [images.image(item) for item in doc.get("images", [])]
    primitives: list[Record] = []
    for i, mesh in enumerate(doc.get("meshes", [])):
        for j, primitive in enumerate(mesh["primitives"]):
            material = primitive.get("material")
            if material is not None:
                _index(doc, "materials", material)
            uv = {
                key: _number(value, "UV accessor")
                for key, value in primitive["attributes"].items()
                if key.startswith("TEXCOORD_")
            }
            for accessor in uv.values():
                _index(doc, "accessors", accessor)
            primitives.append(
                {
                    "mesh": i,
                    "name": mesh.get("name"),
                    "primitive": j,
                    "material": material,
                    "uv_accessors": uv,
                }
            )
    report: Record = {
        "asset": str(reader.graph.asset),
        "tree_sha256": tree,
        "path": name,
        "sha256": reader.resource(name).sha256,
        "linear_unit_after_node_transform": "m",
        "extensions_used": doc.get("extensionsUsed", []),
        "primitives": primitives,
        "materials": [_material(doc, m) for m in doc.get("materials", [])],
        "images": [r for r, _ in pairs],
    }
    return GltfMaterials(
        canonical(report).encode(), tuple(payload for _, payload in pairs)
    )


class GltfMaterialCache:
    """A bounded per-consumer LRU. Cache hits cause no additional read receipts.

    Keys include the exact asset ref, graph digest and logical file path. Each
    call still requires the caller's active, verified asset lease.
    """

    def __init__(self, *, max_bytes: int = 64 << 20, max_entries: int = 64) -> None:
        if any(type(n) is not int or n < 0 for n in (max_bytes, max_entries)):
            raise ValueError("expected nonnegative cache limits")
        self._max_bytes = max_bytes
        self._max_entries = max_entries
        self._data: OrderedDict[tuple[str, str, str], GltfMaterials] = OrderedDict()
        self._bytes = 0
        self._lock = RLock()

    @property
    def nbytes(self) -> int:
        with self._lock:
            return self._bytes

    def clear(self) -> None:
        """Release only this in-memory cache's references."""
        with self._lock:
            self._data.clear()
            self._bytes = 0

    def load(self, reader: AssetReader, path: str | None = None) -> GltfMaterials:
        """Read source metadata and encoded images for one glTF file in the graph."""
        name = reader.resource(path).path
        tree = reader.graph.tree_sha256
        key = (str(reader.graph.asset), tree, name)
        with self._lock:
            if key in self._data:
                self._data.move_to_end(key)
                return self._data[key]
            try:
                result = _load(reader, name, tree)
            except (
                KeyError,
                TypeError,
                AttributeError,
                ValueError,
                struct.error,
            ) as exc:
                raise ResourceError(
                    f"{key[0]} {name}: invalid glTF material data: {exc}"
                ) from exc
            if self._max_entries and result.nbytes <= self._max_bytes:
                while (
                    len(self._data) >= self._max_entries
                    or self._bytes + result.nbytes > self._max_bytes
                ):
                    self._bytes -= self._data.popitem(last=False)[1].nbytes
                self._data[key] = result
                self._bytes += result.nbytes
            return result
