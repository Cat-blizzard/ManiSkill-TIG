"""Portable model dependencies, compared with public MS4 loaders where possible."""

from __future__ import annotations

import importlib
import json
import struct
from pathlib import Path

import pytest

from mani_skill.asset_manager import (
    AssetFile,
    AssetManager,
    AssetRegistry,
    AssetSpec,
    IntegrityError,
    MissingResourceError,
    Reference,
    ResourceError,
    ResourceLink,
    ResourceScanner,
    parse_model,
)

FIXTURES = Path(__file__).parents[1] / "assets"


def local(
    root: Path,
    entry: str,
    *,
    files: tuple[AssetFile, ...] = (),
    package_dir: str | None = None,
    srdf: str | None = None,
) -> AssetManager:
    spec = AssetSpec(
        "lab/arm",
        "example",
        "Example",
        "model",
        entry,
        files=files,
        package_dir=package_dir,
        srdf=srdf,
    )
    return AssetManager(AssetRegistry((spec,), local_root=root))


def write(root: Path, name: str, value: str | bytes = b"") -> Path:
    path = root / name
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_bytes(value.encode() if isinstance(value, str) else value)
    return path


def robot(mesh: str, other: str = "") -> str:
    return f"""<robot name="test">
      <link name="base">
        <visual><geometry><mesh filename="{mesh}"/></geometry></visual>
        <collision><geometry><mesh filename="{mesh}"/></geometry></collision>
      </link>{other}
    </robot>"""


@pytest.mark.parametrize(
    ("uid", "n", "visual", "collision"),
    [
        ("panda", 21, 10, 9),
        ("so100", 20, 13, 15),
        ("xarm6_nogripper", 16, 7, 7),
        ("table", 1, 0, 0),
    ],
)
def test_real_asset_graph(uid: str, n: int, visual: int, collision: int):
    manager = AssetManager()
    (graph,) = manager.inspect(uid)
    assert graph.tree_sha256 == manager.registry.get(uid).tree_sha256
    assert len(graph.referenced_files) == n
    assert sum(r.role == "collision_mesh" for r in graph.references) == collision
    assert sum(r.role == "visual_mesh" for r in graph.references) == visual
    if uid == "xarm6_nogripper":
        assert (
            Reference(
                "collision/link2_vhacd2.obj", "collision/link2_vhacd2.mtl", "material"
            )
            in graph.references
        )
    if uid == "so100":
        assert any(
            {"visual_mesh", "collision_mesh"}.issubset(f.roles) for f in graph.files
        )
    if uid == "table":
        assert not graph.references  # images are embedded in the GLB


def test_nested_urdf_obj_texture_chain_and_explicit_srdf(tmp_path: Path):
    write(
        tmp_path,
        "models/arm.urdf",
        robot(
            "package://parts/arm.obj",
            '<material name="m"><texture filename="file://pictures/a.png"/></material>',
        ),
    )
    write(tmp_path, "models/arm.srdf", "ignored")
    write(tmp_path, "chosen.srdf", "<robot/>")
    write(
        tmp_path,
        "resources/parts/arm.obj",
        'mtllib "brushed metal.mtl" other.mtl # more\n',
    )
    write(
        tmp_path,
        "resources/parts/brushed metal.mtl",
        'map_Kd -s 1 1 -o 0 0 0 "../pictures/base color.png"\nbump -bm 0.5 ../pictures/a.png\n',
    )
    write(tmp_path, "resources/parts/other.mtl", "# second library")
    write(tmp_path, "resources/pictures/a.png", b"test")
    tex = write(tmp_path, "resources/pictures/base color.png", b"image")
    m = local(tmp_path, "models/arm.urdf", package_dir="resources", srdf="chosen.srdf")
    (graph,) = m.inspect("lab/arm")
    assert len(graph.files) == 7
    assert "models/arm.srdf" not in {f.path for f in graph.files}
    assert any(
        r.role == "texture" and r.child.endswith("base color.png")
        for r in graph.references
    )
    tex.unlink()
    with pytest.raises(
        MissingResourceError, match="brushed metal.mtl requires texture.*base color.png"
    ):
        m.inspect("lab/arm")


def test_closed_pinned_set_rejects_implicit_srdf(tmp_path: Path):
    write(tmp_path, "robot.urdf", '<robot name="a"><link name="l"/></robot>')
    files = (AssetFile.from_path(tmp_path, "robot.urdf"),)
    m = local(tmp_path, "robot.urdf", files=files)
    m.inspect("lab/arm")
    write(tmp_path, "robot.srdf", "<robot/>")
    with pytest.raises(IntegrityError, match="unpinned resource robot.srdf"):
        m.inspect("lab/arm")


def test_local_parent_paths_file_urls_and_escape(tmp_path: Path):
    root = tmp_path / "project"
    p = write(root, "desc/robot.urdf", robot("../meshes/a.stl"))
    mesh = write(root, "meshes/a.stl")
    m = local(root, "desc/robot.urdf")
    (first,) = m.inspect("lab/arm")
    p.write_text(robot(mesh.as_uri()))
    (second,) = m.inspect("lab/arm")
    assert first.references == second.references
    p.write_text(robot("../../other.stl"))
    with pytest.raises(ResourceError, match="escapes"):
        m.inspect("lab/arm")
    write(tmp_path, "other.stl")
    mesh.unlink()
    mesh.symlink_to(tmp_path / "other.stl")
    p.write_text(robot("../meshes/a.stl"))
    with pytest.raises(ResourceError, match="escapes"):
        m.inspect("lab/arm")


@pytest.mark.parametrize(
    "text",
    [
        '<!DOCTYPE robot [<!ENTITY x "evil">]><robot name="&x;"/>',
        "<robot>",
        "<foo/>",
        robot("https://example.invalid/a.obj"),
        robot(""),
    ],
)
def test_bad_xml_or_remote_path_is_diagnostic(tmp_path: Path, text: str):
    write(tmp_path, "arm.urdf", text)
    with pytest.raises(ResourceError, match="lab/arm@example arm.urdf"):
        local(tmp_path, "arm.urdf").inspect("lab/arm")


@pytest.mark.parametrize(
    ("file", "n"),
    [
        ("features.xml", 2),
        ("ms3/ant.xml", 1),
        ("ms3/cartpole.xml", 4),
        ("ms3/hopper_mujoco.xml", 4),
        ("ms3/humanoid.xml", 4),
    ],
)
def test_real_mjcf_graph(file: str, n: int):
    (graph,) = local(FIXTURES / "mjcf", file).inspect("lab/arm")
    assert len(graph.files) == n
    if n == 4:
        assert {r.role for r in graph.references} == {"include"}


def test_mjcf_compiler_paths_and_texture_faces(tmp_path: Path):
    write(
        tmp_path,
        "main.xml",
        '<mujoco><compiler assetdir="geo" texturedir="images" strippath="true"/>'
        '<include file="sub/thing.xml"/></mujoco>',
    )
    write(
        tmp_path,
        "sub/thing.xml",
        '<mujocoinclude><include file="assets.xml"/></mujocoinclude>',
    )
    write(
        tmp_path,
        "sub/assets.xml",
        '<mujoco><asset><mesh file="old/a.obj"/><hfield file="h.png"/>'
        '<texture fileleft="old/a.png" fileright="b.png"/><skin file="s.skn"/>'
        "</asset></mujoco>",
    )
    for name in ["geo/a.obj", "geo/h.png", "geo/s.skn", "images/a.png", "images/b.png"]:
        write(tmp_path, name)
    (graph,) = local(tmp_path, "main.xml").inspect("lab/arm")
    assert len(graph.files) == 8
    assert {r.role for r in graph.references} == {
        "include",
        "mesh",
        "heightfield",
        "skin",
        "texture",
    }
    assert Reference("sub/thing.xml", "sub/assets.xml", "include") in graph.references


def test_nested_mjcf_priority_matches_real_mujoco(tmp_path: Path):
    mujoco = pytest.importorskip("mujoco")
    main = write(tmp_path, "main.xml", '<mujoco><include file="sub/a.xml"/></mujoco>')
    write(tmp_path, "sub/a.xml", '<mujoco><include file="b.xml"/></mujoco>')
    source = (
        '<mujoco><asset><mesh name="m" file="p.obj"/></asset>'
        '<worldbody><geom type="mesh" mesh="m"/></worldbody></mujoco>'
    )
    write(tmp_path, "sub/b.xml", source)
    mesh = (FIXTURES / "mjcf/prism.obj").read_bytes()
    manager = local(tmp_path, "main.xml")
    for prefix in ("sub/", ""):
        write(tmp_path, prefix + "p.obj", mesh)
        (graph,) = manager.inspect("lab/arm")
        model = mujoco.MjSpec.from_file(str(main)).compile()
        addr = int(model.mesh_pathadr[0])
        file = Path(model.paths[addr : model.paths.index(b"\0", addr)].decode())
        assert file == tmp_path / (prefix + "p.obj")
        assert (
            Reference("sub/b.xml", file.relative_to(tmp_path).as_posix(), "mesh")
            in graph.references
        )
    write(
        tmp_path, "b.xml", "<mujoco><worldbody><geom size='.1'/></worldbody></mujoco>"
    )
    (graph,) = manager.inspect("lab/arm")
    assert not mujoco.MjSpec.from_file(str(main)).compile().nmesh
    assert Reference("sub/a.xml", "b.xml", "include") in graph.references


def test_mjcf_missing_and_recursive_include(tmp_path: Path):
    write(tmp_path, "main.xml", '<mujoco><include file="nested.xml"/></mujoco>')
    m = local(tmp_path, "main.xml")
    with pytest.raises(
        MissingResourceError, match="main.xml requires include.*nested.xml"
    ):
        m.inspect("lab/arm")
    write(tmp_path, "nested.xml", '<mujoco><include file="main.xml"/></mujoco>')
    with pytest.raises(ResourceError, match="cyclic"):
        m.inspect("lab/arm")


@pytest.mark.parametrize("binary", [False, True])
def test_gltf_glb_external_embedded_and_percent_encoding(tmp_path: Path, binary: bool):
    doc = {
        "asset": {"version": "2.0"},
        "images": [
            {"uri": "a%20b.png"},
            {"uri": "data:image/png;base64,YQ=="},
            {"bufferView": 0},
        ],
        "buffers": [{"uri": "data.bin", "byteLength": 4}],
    }
    blob = json.dumps(doc).encode()
    entry = "model.gltf"
    if binary:
        entry = "model.glb"
        blob += b" " * (-len(blob) % 4)
        blob = (
            struct.pack("<4sIII4s", b"glTF", 2, len(blob) + 20, len(blob), b"JSON")
            + blob
        )
    p = write(tmp_path, entry, blob)
    write(tmp_path, "a b.png")
    write(tmp_path, "data.bin", b"abcd")
    (graph,) = local(tmp_path, entry).inspect("lab/arm")
    assert {f.path for f in graph.files} == {entry, "a b.png", "data.bin"}
    p.write_bytes(blob[:10])
    with pytest.raises(ResourceError, match=entry):
        local(tmp_path, entry).inspect("lab/arm")


def test_ply_and_collada_texture_files(tmp_path: Path):
    write(
        tmp_path,
        "a.ply",
        "ply\nformat ascii 1.0\ncomment TextureFile a.png\nend_header\n",
    )
    write(
        tmp_path,
        "a.dae",
        '<COLLADA xmlns="urn:collada"><library_images><image id="a">'
        "<init_from>a.png</init_from></image></library_images></COLLADA>",
    )
    write(tmp_path, "a.png")
    for name in ("a.ply", "a.dae"):
        (graph,) = local(tmp_path, name).inspect("lab/arm")
        assert graph.references == (Reference(name, "a.png", "texture"),)


@pytest.mark.parametrize(("name", "n"), [("ant", 6), ("humanoid", 6), ("panda", 5)])
def test_real_usd_closure_matches_openusd(name: str, n: int):
    utils = pytest.importorskip("pxr.UsdUtils")
    sdf = pytest.importorskip("pxr.Sdf")
    root = FIXTURES / "usd/converted" / name
    m = local(root, name + ".usda")
    (graph,) = m.inspect("lab/arm")
    layers, assets, unresolved = utils.ComputeAllDependencies(
        sdf.AssetPath(str(root / graph.entrypoint))
    )
    assert len(layers) == n and not assets and not unresolved
    assert {f.path for f in graph.files} == {
        Path(layer.realPath).relative_to(root).as_posix() for layer in layers
    }
    assert {"sublayer", "payload", "reference"} == {r.role for r in graph.references}
    assert any(f.path.endswith(".usdc") for f in graph.files)


def test_usd_missing_texture_layer_and_network(tmp_path: Path):
    pytest.importorskip("pxr.UsdUtils")
    p = write(
        tmp_path,
        "scene.usda",
        '#usda 1.0\ndef Xform "x" {\n asset t = @./images/albedo.png@\n}\n',
    )
    m = local(tmp_path, "scene.usda")
    with pytest.raises(MissingResourceError, match="texture.*albedo.png"):
        m.inspect("lab/arm")
    write(tmp_path, "images/albedo.png")
    (graph,) = m.inspect("lab/arm")
    assert graph.references == (
        Reference("scene.usda", "images/albedo.png", "texture"),
    )
    p.write_text("#usda 1.0\n( subLayers = [@missing.usda@] )\n")
    with pytest.raises(MissingResourceError, match="sublayer.*missing.usda"):
        m.inspect("lab/arm")
    p.write_text("#usda 1.0\n( subLayers = [@omniverse://example/thing.usda@] )\n")
    with pytest.raises(ResourceError, match="local resource"):
        m.inspect("lab/arm")


def test_optional_usd_import_diagnostic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    real = importlib.import_module

    def restricted(name: str, package: str | None = None):
        if name == "pxr.UsdUtils":
            raise ModuleNotFoundError(name)
        return real(name, package)

    monkeypatch.setattr(importlib, "import_module", restricted)
    write(tmp_path, "a.usdc")
    with pytest.raises(ResourceError, match="optional.*usd"):
        local(tmp_path, "a.usdc").inspect("lab/arm")


def test_tetrahedral_and_cloth_extensions_are_scoped(tmp_path: Path):
    write(tmp_path, "sample.cloth", "volume.tet\nfabric.json\n")
    write(tmp_path, "volume.tet")
    write(tmp_path, "fabric.json", "{}")
    m = local(tmp_path, "sample.cloth")

    def cloth(path: Path):
        a, b = path.read_text().splitlines()
        return [ResourceLink(a, "tetrahedra"), ResourceLink(b, "material")]

    custom = AssetManager(m.registry, scanner=ResourceScanner({".cloth": cloth}))
    (graph,) = custom.inspect("lab/arm")
    assert {r.role for r in graph.references} == {"tetrahedra", "material"}
    assert len(m.inspect("lab/arm")[0].files) == 1
    with pytest.raises(ValueError, match="reserved"):
        ResourceScanner({".urdf": cloth})
    with m.acquire("lab/arm") as assets, pytest.raises(ResourceError, match="no MS4"):
        parse_model(assets[0])
