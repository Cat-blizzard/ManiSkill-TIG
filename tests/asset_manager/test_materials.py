"""Asset-level visual inputs, independent of a renderer or a physics device."""

from __future__ import annotations

import hashlib
import json
import struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from mani_skill.asset_manager import (
    AssetManager,
    AssetReader,
    AssetRecorder,
    AssetRegistry,
    AssetSpec,
    GltfMaterialCache,
    ResourceError,
    verify_run,
)


def test_real_source_and_reuse(tmp_path: Path):
    r = AssetRecorder(history=True)
    cache = GltfMaterialCache()
    table = r.read("table", cache.load)
    data = table.describe()
    assert data["linear_unit_after_node_transform"] == "m"
    assert len(data["primitives"]) == 4 and len(data["materials"]) == 2
    assert {p["material"] for p in data["primitives"]} == {0, 1}
    assert all("TEXCOORD_0" in p["uv_accessors"] for p in data["primitives"])
    assert len(table.images) == 3
    assert data["materials"][0]["slots"]["baseColorTexture"]["image"] == 1
    for payload, info in zip(table.images, data["images"], strict=True):
        assert info["storage"] == "buffer_view"
        assert hashlib.sha256(payload).hexdigest() == info["sha256"]
    data.clear()
    again = r.read("table", cache.load)
    assert again is table and again.describe()["images"]
    events = r.run_record()["events"]
    assert "table.glb" in events[0]["reader_sha256"]
    assert events[1]["reader_sha256"] == {}
    path = "franka_description/meshes/visual/finger.glb"
    finger = r.read("panda", lambda v: cache.load(v, path))
    parts = finger.describe()
    assert not finger.images and len(parts["materials"]) == 2
    assert "baseColorFactor" in parts["materials"][0]["pbr_factors"]
    assert {p["mesh"] for p in parts["primitives"]} == {0}
    assert {p["primitive"] for p in parts["primitives"]} == {0, 1}
    report = tmp_path / "preflight.json"
    r.save_run(report)
    verify_run(report).require_match()
    assert cache.nbytes == table.nbytes + finger.nbytes
    cache.clear()
    assert cache.nbytes == 0 and len(table.images) == 3


def _model(tmp_path: Path) -> tuple[AssetManager, dict[str, Any]]:
    doc: dict[str, Any] = {
        "asset": {"version": "2.0"},
        "images": [
            {"uri": "../a%20b.png"},
            {"uri": "data:image/png;base64,YQ=="},
            {"bufferView": 0, "mimeType": "image/jpeg"},
        ],
        "textures": [{"source": 0}, {"source": 2}],
        "buffers": [{"uri": "pixels.bin", "byteLength": 4}],
        "bufferViews": [{"buffer": 0, "byteOffset": 1, "byteLength": 2}],
        "materials": [{"normalTexture": {"index": 1, "texCoord": 2}}],
    }
    nested = tmp_path / "scene"
    nested.mkdir()
    (tmp_path / "a b.png").write_bytes(b"external")
    (nested / "pixels.bin").write_bytes(b"0123")
    (nested / "a.gltf").write_text(json.dumps(doc))
    ids = [
        AssetSpec(key, "v1", "Material test", "visual", "scene/a.gltf")
        for key in ("first", "second")
    ]
    return AssetManager(AssetRegistry(ids, local_root=tmp_path)), doc


def test_external_image_graph_and_aliases(tmp_path: Path):
    manager, _ = _model(tmp_path)
    cache = GltfMaterialCache()
    r = AssetRecorder(manager, history=True)
    stored: list[AssetReader] = []

    def load(reader: AssetReader):
        stored.append(reader)
        return cache.load(reader)

    first = r.read("first", load)
    assert first.images == (b"external", b"a", b"12")
    data = first.describe()
    assert [i["storage"] for i in data["images"]] == [
        "external",
        "data_uri",
        "buffer_view",
    ]
    assert data["images"][0]["path"] == "a b.png"
    assert data["materials"][0]["slots"]["normalTexture"] == {
        "image": 2,
        "texture": 1,
        "uv_set": 2,
    }
    assert set(r.run_record()["events"][0]["reader_sha256"]) == {
        "scene/pixels.bin",
        "a b.png",
        "scene/a.gltf",
    }
    with pytest.raises(ResourceError, match="no longer"):
        cache.load(stored[0])
    alias = r.read("second", cache.load)
    assert alias is not first and alias.describe()["asset"] == "second@v1"
    # Changing a transitive image also invalidates the cache in a new experiment.
    (tmp_path / "a b.png").write_bytes(b"new")
    new = AssetRecorder(manager).read("first", cache.load)
    assert first.images[0] == b"external" and new.images[0] == b"new"


def test_bounded_thread_safe_reuse(tmp_path: Path):
    manager, _ = _model(tmp_path)
    cache = GltfMaterialCache(max_entries=1)
    r = AssetRecorder(manager, history=True)

    def consume(_: int):
        return r.read("first", cache.load)

    with ThreadPoolExecutor(max_workers=5) as pool:
        results = list(pool.map(consume, range(10)))
    assert all(item is results[0] for item in results)
    assert sum(bool(e["reader_sha256"]) for e in r.run_record()["events"]) == 1
    r.read("second", cache.load)
    assert r.read("first", cache.load) is not results[0]
    tiny = GltfMaterialCache(max_bytes=1)
    assert r.read("first", tiny.load).images
    assert tiny.nbytes == 0
    with pytest.raises(ValueError):
        GltfMaterialCache(max_entries=-1)


@pytest.mark.parametrize(
    "case", ["image", "view", "uri", "overflow", "texture", "buffer", "invalid-bin"]
)
def test_broken_source_never_publishes(tmp_path: Path, case: str):
    manager, doc = _model(tmp_path)
    if case == "image":
        doc["textures"][1]["source"] = False
    if case == "view":
        doc["images"][2]["bufferView"] = -1
    if case == "uri":
        doc["images"][1]["uri"] = "data:image/png;base64,!"
    if case == "overflow":
        doc["bufferViews"][0]["byteLength"] = 8
    if case == "texture":
        doc["materials"][0]["normalTexture"]["index"] = 2
    if case == "buffer":
        doc["buffers"][0]["byteLength"] = 5
    if case == "invalid-bin":
        doc["buffers"][0].pop("uri")
        raw = json.dumps(doc).encode()
        raw += b" " * (-len(raw) % 4)
        chunk = struct.pack("<I4s", 16, b"BIN\x00") + b"part"
        header = struct.pack(
            "<4sIII4s", b"glTF", 2, 20 + len(raw) + len(chunk), len(raw), b"JSON"
        )
        (tmp_path / "scene/a.glb").write_bytes(header + raw + chunk)
        manager = AssetManager(
            AssetRegistry(
                [
                    AssetSpec("first", "v1", "Sample", "model", "scene/a.glb"),
                ],
                local_root=tmp_path,
            )
        )
    else:
        (tmp_path / "scene/a.gltf").write_text(json.dumps(doc))
    cache = GltfMaterialCache()
    with pytest.raises(ResourceError):
        AssetRecorder(manager).read("first", cache.load)
    assert cache.nbytes == 0
