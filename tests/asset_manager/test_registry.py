"""Identity, portability and local resolution on real package data."""

import hashlib
import json
import os
import subprocess
import sys
from dataclasses import replace
from io import BufferedReader
from pathlib import Path

import pytest

from mani_skill import PACKAGE_ASSET_DIR
from mani_skill.asset_manager import (
    CATALOG_SCHEMA,
    AssetFile,
    AssetRef,
    AssetRegistry,
    AssetSpec,
    CatalogError,
    IntegrityError,
    MissingResourceError,
    ResourceError,
    UnknownAssetError,
    VersionError,
    ZipSource,
    tree_digest,
)


def model(key: str, version: str = "one", *deps: str) -> AssetSpec:
    return AssetSpec(
        key,
        version,
        key,
        "model",
        "model.urdf",
        dependencies=tuple(AssetRef.parse(d) for d in deps),
    )


def test_builtin_integrity_and_coverage() -> None:
    registry = AssetRegistry.builtin()
    assert [s.id for s in registry.list(kind="robot")] == [
        "panda",
        "so100",
        "xarm6_nogripper",
    ]
    assert registry.get("xarm6_nogripper").license == "Apache-2.0"
    assert registry.get("panda").license is None
    assert registry.get("table").redistribution is None
    paths: set[Path] = set()
    for spec in registry.list():
        assert registry.resolve(spec.ref) == registry.root(spec.id) / spec.entrypoint
        assert spec.source and spec.revision
        assert spec.version == f"sha256-{spec.tree_sha256}"
        assert spec.tree_sha256 == tree_digest(
            (f.path, f.sha256) for f in reversed(spec.files)
        )
        paths.update(registry.root(spec.id) / f.path for f in spec.files)
    assert len(paths) == 65
    assert paths == {p for p in PACKAGE_ASSET_DIR.rglob("*") if p.is_file()}
    text = registry.dumps()
    assert AssetRegistry.loads(text).dumps() == text
    assert str(PACKAGE_ASSET_DIR) not in text


def test_local_relocation_and_tampering(tmp_path: Path) -> None:
    root = tmp_path / "lab"
    root.mkdir()
    path = root / "model.urdf"
    path.write_bytes(b"original")
    spec = replace(model("lab/arm"), files=(AssetFile.from_path(root, path.name),))
    registry = AssetRegistry()
    registry.register(spec, root=root)
    assert registry.resolve("lab/arm@one") == path
    assert str(tmp_path) not in registry.dumps()
    snapshot = AssetRegistry.loads(registry.dumps(), local_root=root)
    assert snapshot.resolve(spec.ref) == path
    path.write_bytes(b"tampered")
    with pytest.raises(IntegrityError, match="lab/arm@one model.urdf.*SHA-256"):
        snapshot.resolve(spec.ref)
    path.unlink()
    with pytest.raises(MissingResourceError, match="lab/arm@one.*model.urdf"):
        snapshot.resolve(spec.ref)


def test_bindings_are_independent_and_absolute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.chdir(tmp_path)
    Path("models").mkdir()
    Path("models/model.urdf").touch()
    first = AssetRegistry([model("x")], local_root=Path("models"))
    other = AssetRegistry()
    monkeypatch.chdir(tmp_path.parent)
    assert first.resolve("x") == tmp_path / "models/model.urdf"
    with pytest.raises(UnknownAssetError):
        other.get("x")
    with pytest.raises(CatalogError, match="root override"):
        other.register(AssetRegistry.builtin().get("panda"), root=tmp_path)


def test_import_is_light_and_uses_ms_asset_dir(tmp_path: Path) -> None:
    code = """
import sys
from mani_skill.asset_manager import AssetRegistry
assert not set(sys.modules).intersection({'torch', 'warp', 'numpy', 'newton', 'mujoco', 'pxr'})
print(AssetRegistry().local_root)
"""
    output = subprocess.check_output(
        [sys.executable, "-c", code],
        text=True,
        env={**os.environ, "MS_ASSET_DIR": str(tmp_path)},
    )
    assert Path(output.strip()) == tmp_path / "data"
    assert not list(tmp_path.iterdir())


def test_exact_graph_and_ambiguity() -> None:
    common = model("common")
    left = model("l", "a", "common@one")
    right = model("r", "b", "common@one")
    scene = model("scene", "v1.0+local", "r@b", "l@a")
    registry = AssetRegistry([scene, left, right, common, model("l", "c")])
    assert registry.plan("scene", "r") == (common, left, right, scene)
    assert registry.get("l@a") == left
    with pytest.raises(VersionError, match="ambiguous ID.*l@a, l@c"):
        registry.get("l")
    with pytest.raises(VersionError, match="unavailable version"):
        registry.get("l@d")
    with pytest.raises(VersionError, match="l@a and l@c"):
        registry.plan("scene", "l@c")
    with pytest.raises(CatalogError, match="duplicate asset"):
        registry.register(left)


def test_cycle_missing_and_deep_plans() -> None:
    a = model("a", "1", "b@1")
    b = model("b", "1", "a@1")
    with pytest.raises(CatalogError, match="a@1 -> b@1 -> a@1"):
        AssetRegistry([a, b]).resolve("a")
    with pytest.raises(UnknownAssetError, match="a@1 requires b@1"):
        AssetRegistry([a]).validate()
    with pytest.raises(VersionError, match="a@1 requires b@1"):
        AssetRegistry([a, model("b")]).plan("a")
    deep = AssetRegistry([model("0")])
    for i in range(1, 1200):
        deep.register(model(str(i), "one", f"{i - 1}@one"))
    assert len(deep.plan("1199")) == 1200


def test_catalog_extension_is_transactional(tmp_path: Path):
    r = AssetRegistry([model("already")])
    path = tmp_path / "catalog.json"
    new = model("new", "a", "already@one")
    entries = [new.to_dict(), model("already").to_dict()]
    data = {
        "schema": CATALOG_SCHEMA,
        "assets": entries,
    }
    path.write_text(json.dumps(data))
    with pytest.raises(CatalogError, match="duplicate asset"):
        r.include(path)
    assert len(r.list()) == 1
    entries.pop()
    path.write_text(json.dumps(data))
    r.include(path, local_root=tmp_path)
    assert r.plan("new") == (r.get("already"), new)
    assert r.root("new") == tmp_path


@pytest.mark.parametrize(
    "path",
    [
        "",
        ".",
        "..",
        "../bad",
        "/tmp/item",
        "x//y",
        "a/./b",
        "a/..",
        "a\\b",
        "C:/model",
        "a\0b",
        "http://site",
        "a\nb",
    ],
)
def test_unsafe_paths(path: str):
    with pytest.raises(CatalogError):
        replace(model("a"), entrypoint=path)


def test_symlinks_cannot_escape(tmp_path: Path):
    inner = tmp_path / "inner"
    inner.mkdir()
    (tmp_path / "outside").touch()
    (inner / "model.urdf").symlink_to(tmp_path / "outside")
    with pytest.raises(ResourceError, match="escapes"):
        AssetRegistry([model("x")], local_root=inner).resolve("x")
    (inner / "link").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ResourceError, match="escapes"):
        AssetRegistry([replace(model("x"), directory="link")], local_root=inner).root(
            "x"
        )


@pytest.mark.parametrize(
    "text",
    [
        "{}",
        "[]",
        "{",
        '{"schema": "a", "schema": "b"}',
        '{"schema": "maniskill.asset-catalog/v1", "assets": [null]}',
        '{"schema": "maniskill.asset-catalog/v1", "assets": [{"id":"bad","files":{}}]}',
        '{"schema": "maniskill.asset-catalog/v1", "assets": [{"unexpected": 1}]}',
        '{"schema": "maniskill.asset-catalog/v1", "assets": [NaN]}',
    ],
)
def test_malformed_catalog(text: str):
    with pytest.raises(CatalogError):
        AssetRegistry.loads(text)


@pytest.mark.parametrize(
    "ref", ["", "id", "id@", "@abc", "a@b@c", "a/../b@1", "x@../y"]
)
def test_invalid_reference(ref: str):
    with pytest.raises(CatalogError):
        AssetRef.parse(ref)


def test_remote_invariants():
    sha = hashlib.sha256(b"payload").hexdigest()
    f = AssetFile("model.urdf", sha)
    urls = ("https://example.invalid/archive.zip",)
    archive = ZipSource(sha, urls, "release")
    spec = replace(model("bot"), origin="remote", files=(f,), archive=archive)
    registry = AssetRegistry([spec])
    assert AssetRegistry.loads(registry.dumps()).get("bot") == spec
    with pytest.raises(CatalogError, match="cache"):
        registry.resolve("bot")
    for kwargs in (
        {"files": ()},
        {"archive": None},
        {"files": (f, f)},
        {"files": (f, replace(f, path="model.urdf/a"))},
        {"files": (replace(f, urls=urls),)},
        {"directory": "ignored"},
        {"version": "sha256-" + sha},
        {"backends": ("x", "x")},
        {"source": ""},
        {"dependencies": (spec.ref, spec.ref)},
    ):
        with pytest.raises(CatalogError):
            replace(spec, **kwargs)
    for url in (
        "file:///etc/passwd",
        "https://user:secret@host/file",
        "http://",
        "https://a:b/x",
    ):
        with pytest.raises(CatalogError):
            replace(f, urls=(url,))
    with pytest.raises(CatalogError, match="SHA-256"):
        AssetFile("file", "123")


def test_catalog_validation_distinguishes_separate_roots_and_hidden_cycles():
    items = [
        model("lib", "a"),
        model("lib", "b"),
        model("first", "x", "lib@a"),
        model("second", "y", "lib@b"),
    ]
    r = AssetRegistry(items)
    restored = AssetRegistry.loads(r.dumps())
    assert restored.get("first").dependencies == (AssetRef("lib", "a"),)
    with pytest.raises(VersionError, match="ambiguous"):
        restored.get("lib")
    r.register(model("combined", "bundle", "first@x", "second@y"))
    with pytest.raises(VersionError, match="dependency conflict"):
        r.validate()
    restored.register(model("loop", "l", "loop@l"))
    with pytest.raises(CatalogError, match="cycle"):
        restored.validate()


def test_hash_rejects_swapped_file_and_fifo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from mani_skill.asset_manager import sha256_file

    fifo = tmp_path / "not-regular"
    os.mkfifo(fifo)
    with pytest.raises(MissingResourceError):
        sha256_file(fifo)
    path = tmp_path / "model"
    path.write_bytes(b"before")
    original = hashlib.file_digest

    def changed(stream: BufferedReader, digest: str):
        result = original(stream, digest)
        replacement = tmp_path / "next"
        replacement.write_bytes(b"after!")
        os.replace(replacement, path)
        return result

    monkeypatch.setattr(hashlib, "file_digest", changed)
    with pytest.raises(ResourceError, match="changed while hashing"):
        sha256_file(path)


def test_alias_target_swap_detected_while_hashing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from mani_skill.asset_manager import AssetManager

    # Keep the original target and bytes intact, changing only the logical alias.
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.write_bytes(b"same")
    second.write_bytes(b"same")
    alias = tmp_path / "current"
    alias.symlink_to(first)
    spec = AssetSpec("alias", "v1", "Alias", "data", alias.name)
    manager = AssetManager(AssetRegistry([spec], local_root=tmp_path))
    original = hashlib.file_digest

    def swap(stream: BufferedReader, digest: str):
        result = original(stream, digest)
        alias.unlink()
        alias.symlink_to(second)
        return result

    monkeypatch.setattr(hashlib, "file_digest", swap)
    with pytest.raises(ResourceError, match="changed while hashing.*current"):
        manager.inspect(spec.ref)
