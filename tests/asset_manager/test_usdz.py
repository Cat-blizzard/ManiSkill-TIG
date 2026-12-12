"""Exercise the native package resolver on real USD data and broken references."""

from __future__ import annotations

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pytest

from mani_skill.asset_manager import (
    AssetManager,
    AssetRecorder,
    AssetRegistry,
    AssetSpec,
    MissingResourceError,
    Reference,
    ResourceError,
    sha256_file,
    verify_manifest,
)

sdf = pytest.importorskip("pxr.Sdf")
utils = pytest.importorskip("pxr.UsdUtils")
zip_api = sdf if hasattr(sdf, "ZipFileWriter") else pytest.importorskip("pxr.Usd")
PANDA = Path(__file__).parents[1] / "assets/usd/converted/panda/panda.usda"


def manager(path: Path):
    spec = AssetSpec("test", "sample", "Sample package", "model", path.name)
    return AssetManager(AssetRegistry([spec], local_root=path.parent))


def package(root: Path, files: dict[str, str]) -> Path:
    path = root / "test.usdz"
    with zip_api.ZipFileWriter.CreateNew(str(path)) as writer:
        for name, value in files.items():
            data = root / "source" / name
            data.parent.mkdir(parents=True, exist_ok=True)
            data.write_text(value)
            assert writer.AddFile(str(data), name) == name
    return path


def test_real_package_and_nested_file_reference(tmp_path: Path):
    path = tmp_path / "robot.usdz"
    assert utils.CreateNewUsdzPackage(str(PANDA), str(path))
    layers, assets, missing = utils.ComputeAllDependencies(sdf.AssetPath(str(path)))
    assert len(layers) == 5 and not assets and not missing
    (graph,) = manager(path).inspect("test")
    (item,) = graph.referenced_files
    assert item.path == path.name and item.sha256 == sha256_file(path)
    scene = tmp_path / "scene.usda"
    scene.write_text("#usda 1.0\n( subLayers = [@./robot.usdz@] )\n")
    (graph,) = manager(scene).inspect("test")
    assert graph.references == (Reference(scene.name, path.name, "sublayer"),)
    assert set(tmp_path.iterdir()) == {path, scene}


def test_parse_and_verify_real_package(tmp_path: Path):
    pytest.importorskip("warp")
    path = tmp_path / "robot.usdz"
    assert utils.CreateNewUsdzPackage(str(PANDA), str(path))
    m = manager(path)
    recorder = AssetRecorder(m)
    model = recorder.parse("test")
    assert len(model.data["articulation_builders"]) == 1
    manifest = tmp_path / "record.json"
    recorder.save(manifest)
    assert verify_manifest(manifest, m).ok
    with path.open("ab") as stream:
        stream.write(b"changed")
    assert not verify_manifest(manifest, m).ok


@pytest.mark.parametrize(
    ("ref", "error", "message"),
    [
        ("./missing.usda", MissingResourceError, "missing.usda"),
        ("neighbor.usda", MissingResourceError, "inside the USDZ"),
        ("../../file.usda", ResourceError, "escapes USDZ"),
        ("/etc/fake.usda", ResourceError, "escapes USDZ"),
        ("https://example.org/child.usda", ResourceError, "local resource"),
        ("tiles.<UDIM>.png", ResourceError, "tiled"),
        ("child.usdz[part.usda]", ResourceError, "packaged"),
    ],
)
def test_no_external_search(
    tmp_path: Path, ref: str, error: type[ResourceError], message: str
):
    (tmp_path / "neighbor.usda").write_text("#usda 1.0\n")
    path = package(
        tmp_path,
        {
            "main.usda": "#usda 1.0\n( subLayers = [@./sub/child.usda@] )\n",
            "sub/child.usda": f'#usda 1.0\ndef Xform "x" {{\n asset t = @{ref}@\n}}\n',
        },
    )
    with pytest.raises(error, match=message):
        manager(path).inspect("test")


def test_package_search_and_local_anchor(tmp_path: Path):
    path = package(
        tmp_path,
        {
            "main.usda": "#usda 1.0\n( subLayers = [@./sub/child.usda@] )\n",
            "sub/child.usda": (
                '#usda 1.0\ndef Xform "x" {\n asset t = @a.png@\n'
                " asset b = @../b.png@\n}\n"
            ),
            "a.png": "albedo",
            "b.png": "bump",
        },
    )
    layers, assets, unresolved = utils.ComputeAllDependencies(sdf.AssetPath(str(path)))
    assert not unresolved and len(layers) == 2 and len(assets) == 2
    assert len(manager(path).inspect("test")[0].files) == 1


def test_corrupt_or_nonportable_package(tmp_path: Path):
    path = tmp_path / "test.usdz"
    path.write_bytes(b"broken")
    with pytest.raises(ResourceError, match="invalid USDZ"):
        manager(path).inspect("test")
    for name, method, message in (
        ("a.png", 0, "first file"),
        ("a.usda", ZIP_DEFLATED, "unsupported"),
        ("a.usda", 0, "misaligned"),
    ):
        with ZipFile(path, "w", compression=method) as z:
            z.writestr(name, "#usda 1.0\n")
        with pytest.raises(ResourceError, match=message):
            manager(path).inspect("test")
    path = package(tmp_path, {"main.usda": "#usda 1.0\n", "x.usdz": "nested"})
    with pytest.raises(ResourceError, match="unsupported"):
        manager(path).inspect("test")


def test_crc_checked_before_reading_layer(tmp_path: Path):
    path = package(tmp_path, {"main.usda": "#usda 1.0\n", "x.png": "image-content"})
    path.write_bytes(path.read_bytes().replace(b"image-content", b"wrong-content"))
    with pytest.raises(ResourceError, match="CRC"):
        manager(path).inspect("test")
