"""Portable evidence. Deliberately keep all model edits in private directories."""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from mani_skill.asset_manager import (
    RUN_SCHEMA,
    AssetFile,
    AssetManager,
    AssetReader,
    AssetRecorder,
    AssetRef,
    AssetRegistry,
    AssetSpec,
    CatalogError,
    IntegrityError,
    ManifestError,
    ResolvedAsset,
    ResourceError,
    sha256_file,
    verify_manifest,
    verify_run,
)
from mani_skill.asset_manager.__main__ import main
from mani_skill.asset_manager._io import digest


@pytest.fixture
def model(tmp_path: Path) -> AssetManager:
    root = tmp_path / "input"
    root.mkdir()
    (root / "mesh.obj").write_text("mtllib paints.mtl\n")
    (root / "paints.mtl").write_text("map_Kd tex.png\nmap_Ks alias.png\n")
    (root / "tex.png").write_bytes(b"test texture")
    (root / "alias.png").symlink_to("tex.png")
    (root / "calibration.dat").write_bytes(b"test texture")
    (root / "unused.bin").write_bytes(b"no")
    dep = AssetSpec("cal", "12", "Calibration", "data", "calibration.dat")
    spec = AssetSpec("obj", "r1", "Kit", "model", "mesh.obj", dependencies=(dep.ref,))
    plain = AssetManager(AssetRegistry([spec, dep], local_root=root))
    pinned = plain.pin_local("obj")
    extra = AssetFile("unused.bin", sha256_file(root / "unused.bin"))
    return AssetManager(
        AssetRegistry(
            [
                replace(pinned, files=(*pinned.files, extra)),
                plain.pin_local("cal"),
            ],
            local_root=root,
        )
    )


def seal(path: Path, run: dict[str, Any]) -> None:
    run.pop("run_sha256")
    run["run_sha256"] = digest(run)
    path.write_text(json.dumps(run))


def test_timeline_reads_versions_relocation(model: AssetManager, tmp_path: Path):
    r = AssetRecorder(model, history=True)
    r.load("obj", lambda asset: asset.path.read_bytes())
    # No consumption inferred from successful return, even with real I/O.
    assert all(f["read"] == "unknown" for f in r.run_record()["resources"])
    kept: list[AssetReader] = []

    def consume(reader: AssetReader):
        kept.append(reader)
        return reader.read_bytes("paints.mtl"), reader.read_bytes("tex.png")

    assert r.read(AssetRef("obj", "r1"), consume)[1] == b"test texture"
    with pytest.raises(ResourceError, match="no longer active"):
        kept[0].read_bytes()
    r.read("obj", lambda v: v.read_bytes("tex.png"))
    data = r.run_record(metadata={"seed": 123})
    assert data["schema"] == RUN_SCHEMA and data["metadata"]["seed"] == 123
    assert data["manifest"] == r.manifest() and len(data["manifest"]["uses"]) == 1
    assert [e["requests"][0]["requested"] for e in data["events"]] == [
        "obj",
        "obj@r1",
        "obj",
    ]
    assert {e["requests"][0]["resolved"] for e in data["events"]} == {"obj@r1"}
    files = {f["path"]: f for f in data["resources"]}
    assert files["mesh.obj"]["discovery"] == "entrypoint"
    assert files["unused.bin"]["discovery"] == "declared"
    assert files["tex.png"]["discovery"] == "dependency"
    assert files["tex.png"]["reader_at"] == [1, 2]
    assert files["paints.mtl"]["reader_at"] == [1]
    for other in ("calibration.dat", "alias.png"):
        assert files[other]["sha256"] == files["tex.png"]["sha256"]
        assert files[other]["read"] == "unknown"
    data["events"][0].clear()
    path = tmp_path / "record.json"
    r.save_run(path, metadata={"seed": 123})
    assert str(tmp_path) not in path.read_text()
    old = tmp_path / "v1.json"
    r.save(old)
    fresh = tmp_path / "relocated"
    shutil.copytree(model.registry.local_root, fresh, symlinks=False)
    reg = AssetRegistry(model.registry.list(), local_root=fresh)
    # New versions must never silently replace the frozen resolution.
    reg.register(replace(reg.get("obj"), version="r2"))
    moved = AssetManager(reg)
    verify_manifest(old, moved).require_match()
    verify_run(
        path,
        moved,
        manifest_sha256=data["manifest_sha256"],
        run_sha256=data["run_sha256"],
    ).require_match()
    (fresh / "tex.png").write_bytes(b"changed")
    assert "obj@r1 tex.png: expected SHA-256" in str(verify_run(path, moved).errors)
    verify_run(path, model).require_match()


def test_cli_and_pins(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    recorder = AssetRecorder(history=True)
    recorder.read("table", lambda v: v.read_bytes())
    path = tmp_path / "run.json"
    recorder.save_run(path)
    pin = recorder.run_record()["manifest_sha256"]
    assert main(["verify-run", str(path), "--manifest-sha256", pin]) == 0
    assert json.loads(capsys.readouterr().out)["ok"]
    assert main(["verify-run", str(path), "--run-sha256", "0" * 64]) == 1
    assert "run SHA-256 mismatch" in capsys.readouterr().out
    assert not verify_run(path, manifest_sha256="1" * 64).ok
    assert not verify_run(path, runtime_config={}).ok
    assert not verify_manifest(path).ok


def test_scoped_io_and_alias_ambiguity(model: AssetManager, tmp_path: Path):
    root = model.registry.local_root
    inside = False

    @contextmanager
    def monitor(paths: tuple[Path, ...]) -> Generator[dict[Path, int], None, None]:
        nonlocal inside
        assert root / "mesh.obj" in paths
        inside = True
        yield {root / "mesh.obj": 1, root / "tex.png": 3, root / "unknown": 1}
        inside = False

    def load(asset: ResolvedAsset):
        assert inside
        return asset.path.read_bytes()

    with pytest.raises(ValueError, match="history"):
        AssetRecorder(model, read_observer=monitor)
    r = AssetRecorder(model, history=True, read_observer=monitor)
    r.load("obj", load)
    assert not inside
    result = r.run_record()
    assert result["events"][0]["observed_reads"] == [
        {"asset": "obj@r1", "path": "mesh.obj", "bytes": 1},
    ]
    files = {x["path"]: x for x in result["resources"]}
    assert files["mesh.obj"]["read"] == "positive_io"
    assert files["tex.png"]["read"] == files["alias.png"]["read"] == "unknown"
    out = tmp_path / "run.json"
    r.save_run(out)
    verify_run(out, model).require_match()


def test_failed_receipts_and_guards(model: AssetManager):
    root = model.registry.local_root
    r = AssetRecorder(model, history=True)
    r.read("obj", lambda v: v.read_bytes())
    before = r.run_record()
    with pytest.raises(ResourceError, match="untracked"):
        r.read("obj", lambda v: v.read_bytes("calibration.dat"))
    with pytest.raises(CatalogError):
        r.read("obj", lambda v: v.read_bytes("../mesh.obj"))
    with pytest.raises(ManifestError, match="overwrite"):
        r.save_run(root / "alias.png")
    with pytest.raises(ManifestError, match="finite JSON"):
        r.run_record(metadata={"value": float("nan")})

    def change(reader: AssetReader):
        path = root / "paints.mtl"
        old = path.read_bytes()
        try:
            path.write_bytes(b"temporary")
            reader.read_bytes("paints.mtl")
        finally:
            path.write_bytes(old)

    with pytest.raises(IntegrityError, match="paints.mtl: read SHA-256"):
        r.read("obj", change)

    def replace_identical(asset: ResolvedAsset):
        replacement = asset.root / "replacement"
        replacement.write_bytes(asset.path.read_bytes())
        os.replace(replacement, asset.path)

    with pytest.raises(IntegrityError, match="mesh.obj: file identity"):
        r.load("obj", replace_identical)
    assert before == r.run_record()
    with pytest.raises(ManifestError, match="history=True"):
        AssetRecorder(model).run_record()


@pytest.mark.parametrize(
    "case",
    [
        "checksum",
        "manifest",
        "resolution",
        "missing",
        "uses",
        "reader",
        "io",
        "index",
        "runtime",
        "duplicate",
        "type",
        "op",
        "integrity",
    ],
)
def test_edited_run_rejected(case: str, model: AssetManager, tmp_path: Path):
    r = AssetRecorder(model, history=True)
    r.read("obj", lambda v: v.read_bytes())
    path = tmp_path / "altered.json"
    data = r.run_record()
    event = data["events"][0]
    if case == "checksum":
        data["metadata"]["changed"] = 1
        path.write_text(json.dumps(data))
        assert "run SHA-256" in str(verify_run(path, model).errors)
        return
    if case == "manifest":
        data["manifest_sha256"] = "0" * 64
    if case == "resolution":
        event["requests"][0]["resolved"] = "obj@r2"
    if case == "missing":
        data["events"] = []
    if case == "uses":
        event["uses"] = ["unlinked"]
    if case == "reader":
        event["reader_sha256"]["mesh.obj"] = "0" * 64
    if case == "io":
        event["observed_reads"] = [
            {"path": "mesh.obj", "bytes": False, "asset": "obj@r1"}
        ]
    if case == "index":
        data["resources"][0]["read"] = "verified_bytes"
    if case == "runtime":
        data["runtime_configs"][digest({})] = {}
    if case == "duplicate":
        event["requests"] *= 2
    if case == "type":
        event["uses"] = [{}]
    if case == "op":
        event["operation"] = "parse"
    if case == "integrity":
        event["integrity"] = True
    seal(path, data)
    assert not verify_run(path, model).ok


def test_parallel_history_is_a_detached_commit_order(
    model: AssetManager, tmp_path: Path
):
    r = AssetRecorder(model, history=True)

    def load(i: int):
        key = "obj" if i % 2 else "cal"
        r.read(key, lambda v: v.read_bytes())

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(load, range(12)))
    path = tmp_path / "run.json"
    r.save_run(path)
    verify_run(path, model).require_match()
    result = r.run_record()
    assert len(result["events"]) == 12
    assert len(result["manifest"]["uses"]) == 2


@pytest.mark.parametrize("uid", ["panda", "so100", "xarm6_nogripper"])
def test_parser_does_not_imply_mesh_reads(uid: str, tmp_path: Path):
    pytest.importorskip("warp")
    r = AssetRecorder(history=True)
    r.parse(uid)
    out = tmp_path / "run.json"
    r.save_run(out)
    verify_run(out).require_match()
    files = r.run_record()["resources"]
    assert sum(bool(f["parser_report_at"]) for f in files) == 2
    assert any(f["builder_at"] for f in files)
    assert all(f["read"] == "unknown" for f in files if f["builder_at"])


def test_private_surface_volume_and_parameters_stay_distinct(tmp_path: Path):
    """A small custom dataset. No assumption about a simulated material or solver."""
    from mani_skill.asset_manager import ResourceLink, ResourceScanner

    source = tmp_path / "input"
    source.mkdir()
    (source / "assembly.bundle").write_text(
        "surface surface.obj\nvolume volume.tet\nparameters material.json\n"
    )
    (source / "surface.obj").write_text(
        "mtllib paint.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n"
    )
    (source / "volume.tet").write_text("0 1 2 3\n")
    (source / "material.json").write_text('{"parameter_source":"test fixture"}')
    (source / "paint.mtl").write_text("newmtl paint\nKd 1 0 0\n")

    def read_bundle(path: Path):
        for line in path.read_text().splitlines():
            role, child = line.split()
            yield ResourceLink(child, role)

    scanner = ResourceScanner({".bundle": read_bundle})
    base = AssetSpec(
        "private/assembly", "dataset-release", "Sample", "assembly", "assembly.bundle"
    )
    m = AssetManager(AssetRegistry([base], local_root=source), scanner=scanner)
    pinned = m.pin_local(base.ref)
    assert len(pinned.files) == 5
    catalog = AssetRegistry([pinned]).dumps()
    recorder = AssetRecorder(
        AssetManager(
            AssetRegistry.loads(catalog, local_root=source),
            scanner=scanner,
        ),
        history=True,
    )
    recorder.read(
        base.ref, lambda v: (v.read_bytes("surface.obj"), v.read_bytes("paint.mtl"))
    )
    files = {r["path"]: r for r in recorder.run_record()["resources"]}
    assert files["volume.tet"]["read"] == files["material.json"]["read"] == "unknown"
    assert (
        files["surface.obj"]["read"] == files["paint.mtl"]["read"] == "verified_bytes"
    )
    output = tmp_path / "custom.json"
    recorder.save_run(output)
    new = tmp_path / "other"
    shutil.copytree(source, new)
    bound = AssetRegistry.loads(catalog, local_root=new)
    # Missing the custom reference reader changes the graph, even for matching bytes.
    assert not verify_run(output, AssetManager(bound)).ok
    restored = AssetManager(bound, scanner=scanner)
    verify_run(output, restored).require_match()
    (new / "material.json").write_text("{}")
    assert "material.json: expected SHA-256" in str(verify_run(output, restored).errors)
