"""Acceptance tests for the public python -m interface."""

from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from mani_skill.asset_manager import (
    AssetFile,
    AssetManager,
    AssetRegistry,
    AssetSpec,
    CatalogError,
    ZipSource,
)

if TYPE_CHECKING:
    from .conftest import Origin

ROOT = Path(__file__).parents[2]


def invoke(
    tmp_path: Path, *args: str | Path, expected: int = 0
) -> subprocess.CompletedProcess[str]:
    env = {
        **os.environ,
        "MS_ASSET_DIR": str(tmp_path / "base"),
        "MS_ASSET_OFFLINE": "0",
        "MS_ASSET_CACHE": str(tmp_path / "managed"),
        "PYTHONPATH": os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")]),
    }
    result = subprocess.run(
        [sys.executable, "-m", "mani_skill.asset_manager", *map(str, args)],
        env=env,
        capture_output=True,
        text=True,
        cwd=tmp_path,
        stdin=subprocess.DEVNULL,
        timeout=120,
        check=False,
    )
    assert result.returncode == expected, (result.stdout, result.stderr)
    assert "Traceback" not in result.stderr
    return result


def test_query_and_fetch_without_network(tmp_path: Path):
    assert "inspect" in invoke(tmp_path, "--help").stdout
    rows = json.loads(invoke(tmp_path, "--offline", "list", "--kind", "robot").stdout)
    assert {row["id"] for row in rows} == {"panda", "so100", "xarm6_nogripper"}
    (table,) = json.loads(invoke(tmp_path, "fetch", "table").stdout)
    assert Path(table["path"]).samefile(ROOT / "mani_skill/assets/table.glb")
    assert not (tmp_path / "managed").exists()
    missing = invoke(tmp_path, "fetch", "panda@other", expected=1)
    assert "VersionError" in missing.stderr
    unknown = invoke(tmp_path, "fetch", "absent", expected=1)
    assert "UnknownAssetError" in unknown.stderr


def test_pin_and_move_local_tree(tmp_path: Path):
    root = tmp_path / "input"
    root.mkdir()
    path = root / "model.obj"
    path.write_text("mtllib example.mtl")
    (root / "example.mtl").write_text("map_Kd image.png")
    (root / "image.png").write_bytes(b"data")
    catalog = tmp_path / "catalog.json"
    invoke(
        tmp_path,
        "--local-root",
        root,
        "pin",
        "lab/model@v1",
        "model.obj",
        "--kind",
        "object",
        "--license",
        "sample license",
        "-o",
        catalog,
    )
    moved = tmp_path / "moved"
    root.rename(moved)
    common = ("--local-root", moved, "--catalog", catalog)
    (model,) = json.loads(invoke(tmp_path, *common, "inspect", "lab/model").stdout)
    assert model["license"] == "sample license"
    assert len(model["files"]) == 3 and len(model["references"]) == 2
    registry = AssetRegistry.from_file(catalog, local_root=moved)
    assert AssetManager(registry).pin_local("lab/model") == registry.get("lab/model")
    with pytest.raises(CatalogError):
        AssetManager().pin_local("panda")
    bad = invoke(
        tmp_path,
        "--local-root",
        moved,
        "pin",
        "lab/model@v1",
        "model.obj",
        "-o",
        moved / "image.png",
        expected=1,
    )
    assert "overwrite" in bad.stderr and (moved / "image.png").read_bytes() == b"data"
    (moved / "image.png").write_bytes(b"changed")
    assert (
        "image.png"
        in invoke(tmp_path, *common, "inspect", "lab/model", expected=1).stderr
    )


def test_external_catalog_cache_lifecycle(tmp_path: Path, origin: Origin):
    content = b"remote example"
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as z:
        z.writestr("assets/example.bin", content)
    archive = tmp_path / "source.zip"
    archive.write_bytes(stream.getvalue())
    url = origin.route("/download", archive.read_bytes())
    source = ZipSource(
        hashlib.sha256(archive.read_bytes()).hexdigest(), (url,), "assets"
    )
    spec = AssetSpec(
        "remote",
        "v1",
        "Remote",
        "data",
        "example.bin",
        origin="remote",
        files=(AssetFile("example.bin", hashlib.sha256(content).hexdigest()),),
        archive=source,
    )
    catalog = tmp_path / "external.json"
    catalog.write_text(AssetRegistry([spec]).dumps())
    args = ("--catalog", catalog, "--cache-dir", tmp_path / "cache")
    assert (
        "OfflineError"
        in invoke(tmp_path, *args, "--offline", "fetch", "remote", expected=1).stderr
    )
    assert (
        "OfflineError"
        in invoke(tmp_path, *args, "cache-check", "remote", expected=1).stderr
    )
    invoke(tmp_path, *args, "--offline", "seed", "remote", archive)
    checked = json.loads(invoke(tmp_path, *args, "cache-check", "remote").stdout)
    assert Path(checked["path"]).read_bytes() == content
    assert not origin.requests
    invoke(tmp_path, *args, "evict", "remote", expected=1)
    invoke(tmp_path, *args, "evict", "remote@v1")
    invoke(tmp_path, *args, "fetch", "remote")
    invoke(tmp_path, *args, "--offline", "fetch", "remote")
    assert len(origin.requests) == 1


def test_record_verify_and_tamper_cli(tmp_path: Path):
    pytest.importorskip("warp")
    path = tmp_path / "manifest.json"
    result = invoke(
        tmp_path, "record", "panda", "so100", "xarm6_nogripper", "--output", path
    )
    assert (
        json.loads(result.stdout)["sha256"]
        == json.loads(path.read_text())["manifest_sha256"]
    )
    assert json.loads(invoke(tmp_path, "verify", path).stdout)["ok"]
    path.write_text(path.read_text().replace("panda", "other"))
    report = json.loads(invoke(tmp_path, "verify", path, expected=1).stdout)
    assert not report["ok"] and "SHA-256" in report["errors"][0]


@pytest.mark.slow
def test_probe_cli_success_and_unsupported(tmp_path: Path):
    pytest.importorskip("newton")
    pytest.importorskip("mujoco_warp")
    success = invoke(tmp_path, "probe", "panda", "--backend", "newton.mj_warp")
    (row,) = json.loads(success.stdout)
    assert row["solver"] == "SolverMuJoCo"
    assert set(row) == {"asset", "backend", "detail", "solver", "status", "tree_sha256"}
    failure = invoke(
        tmp_path, "probe", "table", "--backend", "newton.steel", "--agent", expected=1
    )
    assert json.loads(failure.stdout)[0]["status"] == "unsupported"


@pytest.mark.slow
def test_probe_cli_detailed_rejection(tmp_path: Path):
    pytest.importorskip("newton")
    pytest.importorskip("mujoco")
    root = ROOT / "tests/assets/mjcf"
    catalog = tmp_path / "catalog.json"
    invoke(
        tmp_path,
        "--local-root",
        root,
        "pin",
        "local@one",
        "features.xml",
        "-o",
        catalog,
    )
    result = invoke(
        tmp_path,
        "--offline",
        "--local-root",
        root,
        "--catalog",
        catalog,
        "probe",
        "local",
        "--backend",
        "newton.steel",
        "--evidence",
        expected=1,
    )
    (row,) = json.loads(result.stdout)
    assert row["status"] == "failed" and row["solver"] is None
    trace = row["evidence"]
    assert trace["stage"] == "build" and trace["scene_compile"] == "not_called"
    assert (
        trace["inspected_tree_sha256"]
        == AssetRegistry.from_file(catalog, local_root=root).get("local").tree_sha256
    )
    assert trace["source_sha256"] is None
    assert any(
        r["engine_params"]["mujoco:margin"] == 0 for r in trace["parsed_collisions"]
    )


@pytest.mark.slow
def test_examples_from_repository(tmp_path: Path):
    pytest.importorskip("newton")
    pytest.importorskip("mujoco_warp")
    for module, args, file in [
        (
            "local_model",
            ["tests/assets/mjcf/features.xml", "--id", "lab/example@fixture"],
            "experiment.json",
        ),
        ("record_pickcube", ["--backend", "newton.steel"], "assets.json"),
    ]:
        out = tmp_path / module
        subprocess.run(
            [
                sys.executable,
                "-m",
                "examples.assets." + module,
                *args,
                "--out",
                str(out),
            ],
            cwd=ROOT,
            check=True,
            timeout=120,
            capture_output=True,
        )
        doc = json.loads((out / file).read_text())
        assert doc["assets"] and doc["manifest_sha256"]
        if module == "record_pickcube":
            runtime = json.loads((out / "runtime.json").read_text())
            assert runtime["asset_manifest_sha256"] == doc["manifest_sha256"]


def test_protect_manifest_and_catalog_inputs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    from mani_skill.asset_manager import AssetRecorder, ManifestError
    from mani_skill.asset_manager.__main__ import main

    model = tmp_path / "model.obj"
    model.write_text("mtllib sample.mtl")
    mtl = tmp_path / "sample.mtl"
    mtl.write_text("# empty")
    catalog = tmp_path / "test.json"
    args = ["--local-root", str(tmp_path)]
    assert main([*args, "pin", "local@v1", model.name, "-o", str(catalog)]) == 0
    assert json.loads(capsys.readouterr().out)["asset"] == "local@v1"
    common = [*args, "--catalog", str(catalog)]
    assert main([*common, "list", "--origin", "local"]) == 0
    assert json.loads(capsys.readouterr().out)[0]["id"] == "local"
    assert main([*common, "fetch", "local"]) == 0
    assert json.loads(capsys.readouterr().out)[0]["path"] == str(model)
    assert main([*common, "inspect", "local"]) == 0
    assert len(json.loads(capsys.readouterr().out)[0]["files"]) == 2
    assert main([*common, "record", "local", "-o", str(catalog)]) == 1
    assert "overwrite" in capsys.readouterr().err
    m = AssetManager(AssetRegistry.from_file(catalog, local_root=tmp_path))
    recorder = AssetRecorder(m)
    recorder.load("local", lambda a: a.path.read_bytes())
    link = tmp_path / "alias"
    link.symlink_to(mtl)
    for path in model, mtl, link:
        with pytest.raises(ManifestError, match="overwrite"):
            recorder.save(path)
    assert link.is_symlink() and mtl.read_text() == "# empty"
    history = tmp_path / "record.json"
    recorder.save(history)
    assert main([*common, "verify", str(history)]) == 0
    assert json.loads(capsys.readouterr().out)["ok"]


def test_preflight_requires_neither_cache_nor_model_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    from mani_skill.asset_manager.__main__ import main

    catalog = ROOT / "examples/assets/xarm6.json"
    extra = tmp_path / "scene.json"
    remote = AssetRegistry.from_file(catalog).list()[0]
    scene = AssetSpec(
        "scene/model",
        "a",
        "Testing",
        "scene",
        "absent.usda",
        dependencies=(remote.ref,),
        source="https://example.org/asset?token=private",
    )
    doc = json.loads(AssetRegistry([remote, scene]).dumps())
    doc["assets"] = [a for a in doc["assets"] if a["id"] == scene.id]
    extra.write_text(json.dumps(doc))
    assert (
        main(
            [
                "--catalog",
                str(catalog),
                "--catalog",
                str(extra),
                "--local-root",
                str(tmp_path / "models"),
                "--cache-dir",
                str(tmp_path / "cache"),
                "plan",
                "scene/model",
            ]
        )
        == 0
    )
    output = capsys.readouterr().out
    assert "private" not in output
    assert remote.archive is not None
    child, main_asset = json.loads(output)
    assert child["asset"] == str(remote.ref) and child["pinned_files"] == 18
    assert (
        child["license"] == "Apache-2.0"
        and child["archive_sha256"] == remote.archive.sha256
    )
    assert (
        main_asset["dependencies"] == [str(remote.ref)]
        and main_asset["pinned_files"] == 0
    )
    assert not (tmp_path / "models").exists() and not (tmp_path / "cache").exists()


def test_cli_limits_apply_to_http_and_cache_locks(tmp_path: Path, origin: Origin):
    import fcntl

    content = b"remote example"
    url = origin.route("/too-many", 503)
    spec = AssetSpec(
        "budget",
        "v1",
        "Budget",
        "data",
        "example.bin",
        origin="remote",
        files=(AssetFile("example.bin", hashlib.sha256(content).hexdigest(), (url,)),),
    )
    catalog = tmp_path / "catalog.json"
    catalog.write_text(AssetRegistry([spec]).dumps())
    root = tmp_path / "private"
    args = ("--catalog", catalog, "--cache-dir", root)
    bad = invoke(tmp_path, *args, "--total-timeout", "0", "fetch", "budget", expected=1)
    assert "total_timeout" in bad.stderr and not origin.requests
    miss = invoke(
        tmp_path, *args, "--total-timeout", "0.05", "fetch", "budget", expected=1
    )
    assert "total timeout" in miss.stderr and len(origin.requests) <= 1
    origin.route("/too-many", content)
    (entry,) = json.loads(invoke(tmp_path, *args, "fetch", "budget").stdout)
    lock = root / "locks" / Path(entry["path"]).parent.parent.name
    with lock.open("rb") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        busy = invoke(
            tmp_path,
            *args,
            "--lock-timeout",
            "0.15",
            "cache-check",
            "budget",
            expected=1,
        )
        assert "CacheBusyError" in busy.stderr and "timed out" in busy.stderr
