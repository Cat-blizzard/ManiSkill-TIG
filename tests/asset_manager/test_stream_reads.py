"""Returned buffers are independent from inspection and kernel read counts."""

from __future__ import annotations

import builtins
import hashlib
import importlib
import json
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from mani_skill.asset_manager import (
    RUN_SCHEMA,
    AssetManager,
    AssetRecorder,
    AssetRegistry,
    AssetSpec,
    IntegrityError,
    ManifestError,
    ResolvedAsset,
    explain_run,
    verify_run,
)
from mani_skill.asset_manager._io import digest


def _trimesh() -> Any:
    pytest.importorskip("trimesh")
    return importlib.import_module("trimesh.exchange.load")


def test_open_and_discontinuous_reads_never_verify_content(tmp_path: Path):
    from examples.assets.trimesh_reads import TrimeshReads

    module = _trimesh()
    f = tmp_path / "mesh.stl"
    f.write_bytes(b"abcdefgh")
    read = TrimeshReads()
    original = builtins.open
    assert "open" not in vars(module)
    with read((f,)) as unused:
        assert builtins.open is original
        module.open(f, "rb").close()
        assert f.read_bytes() == b"abcdefgh"  # An unrelated inspection.
    assert not unused
    assert "open" not in vars(module)
    with read((f,)) as partial, module.open(f, "rb") as stream:
        assert stream.read(4) == b"abcd"
        stream.seek(0)
        assert stream.read(4) == b"abcd"
    assert partial[f] == 8  # Eight bytes, only four distinct positions.
    with read((f,)) as split:
        with module.open(f, "rb") as first, module.open(f, "rb") as second:
            assert first.read(4) == b"abcd"
            second.seek(4)
            assert second.read(4) == b"efgh"
    assert split[f] == 8  # No assembly across handles.
    with read((f,)) as bypass, module.open(f, "rb") as stream:
        assert stream.readinto(bytearray(8)) == 8
    assert not bypass


def test_window_ownership_and_exception_restoration(tmp_path: Path):
    from examples.assets.trimesh_reads import TrimeshReads

    module = _trimesh()
    f = tmp_path / "mesh.stl"
    f.write_bytes(b"abc")
    observer = TrimeshReads()
    with pytest.raises(RuntimeError, match="loader failed"), observer((f,)):
        with pytest.raises(RuntimeError, match="concurrent"), TrimeshReads()((f,)):
            pass
        with module.open(f, "rb") as stream:
            assert stream.read(1) == b"a"
        raise RuntimeError("loader failed")
    assert "open" not in vars(module)
    with observer((f,)) as captured:
        retained = module.open(f, "rb")
    try:
        assert retained.read() == b"abc"
    finally:
        retained.close()
    assert not captured and "open" not in vars(module)


def test_real_trimesh_streams_and_repeated_handles(tmp_path: Path):
    from examples.assets.trimesh_reads import TrimeshReads
    from mani_skill.asset_manager import STREAM_RUN_SCHEMA

    trimesh = pytest.importorskip("trimesh")
    recorder = AssetRecorder(history=True, read_observer=TrimeshReads())
    recorder.load("table", lambda asset: None)

    def load(asset: ResolvedAsset) -> None:
        for _ in range(2):
            scene = trimesh.load_scene(str(asset.path), process=False)
            assert scene.geometry

    recorder.load("table", load)
    output = tmp_path / "run.json"
    recorder.save_run(output)
    run = json.loads(output.read_bytes())
    assert run["schema"] == STREAM_RUN_SCHEMA and run["schema"] != RUN_SCHEMA
    assert run["events"][0]["observed_reads"] == []
    (row,) = run["resources"]
    assert row["read"] == "verified_bytes"
    assert row["stream_at"] == row["io_at"] == [1]
    assert not row["parser_report_at"] and not row["reader_at"]
    (receipt,) = run["events"][1]["observed_reads"]
    table = AssetManager().resolve("table")
    assert receipt["bytes"] == 2 * table.stat().st_size
    assert receipt["complete_reads"] == 2
    assert receipt["stream_sha256"] == hashlib.sha256(table.read_bytes()).hexdigest()
    assert explain_run(output)["resources"][0]["stream_at"] == [1]


@pytest.mark.parametrize(
    "key", ["stream_sha256", "complete_reads", "bytes", "schema", "index"]
)
def test_resealed_stream_tampering_rejected(tmp_path: Path, key: str):
    from examples.assets.trimesh_reads import TrimeshReads

    module = _trimesh()
    recorder = AssetRecorder(history=True, read_observer=TrimeshReads())

    def load(asset: ResolvedAsset) -> None:
        with module.open(asset.path, "rb") as stream:
            stream.read()

    recorder.load("table", load)
    run = recorder.run_record()
    receipt = run["events"][0]["observed_reads"][0]
    if key == "stream_sha256":
        receipt[key] = "0" * 64
    elif key == "complete_reads":
        receipt[key] = True
    elif key == "bytes":
        receipt[key] -= 1
    elif key == "schema":
        run[key] = RUN_SCHEMA
    else:
        run["resources"][0]["stream_at"] = []
    run.pop("run_sha256")
    run["run_sha256"] = digest(run)
    output = tmp_path / "tampered.json"
    output.write_text(json.dumps(run))
    assert not verify_run(output).ok


@pytest.mark.parametrize("failure", ["hash", "short", "count"])
def test_mismatched_stream_rejected_before_commit(failure: str):
    from mani_skill.asset_manager import StreamReceipt

    @contextmanager
    def bad(
        paths: tuple[Path, ...],
    ) -> Generator[dict[Path, StreamReceipt], None, None]:
        (path,) = paths
        data = path.read_bytes()
        yield {
            path: StreamReceipt(
                bytes_read=len(data) - int(failure == "short"),
                sha256="0" * 64
                if failure == "hash"
                else hashlib.sha256(data).hexdigest(),
                complete_reads=0 if failure == "count" else 1,
            )
        }

    recorder = AssetRecorder(history=True, read_observer=bad)
    with pytest.raises((IntegrityError, ManifestError), match="stream"):
        recorder.load("table", lambda asset: None)
    with pytest.raises(ManifestError, match="no successful loads"):
        recorder.run_record()


def test_shared_path_does_not_assign_bytes_to_multiple_assets(tmp_path: Path):
    from examples.assets.trimesh_reads import TrimeshReads

    module = _trimesh()
    f = tmp_path / "same.stl"
    f.write_bytes(b"synthetic")
    one = AssetSpec("first", "1", "First", "model", f.name)
    two = AssetSpec("second", "1", "Second", "model", f.name, dependencies=(one.ref,))
    manager = AssetManager(AssetRegistry([one, two], local_root=tmp_path))
    recorder = AssetRecorder(manager, history=True, read_observer=TrimeshReads())

    def consume(asset: ResolvedAsset):
        with module.open(asset.path, "rb") as stream:
            assert stream.read() == b"synthetic"

    recorder.load("second", consume)
    run = recorder.run_record()
    assert run["schema"] == RUN_SCHEMA
    assert run["events"][0]["observed_reads"] == []
    assert {row["read"] for row in run["resources"]} == {"unknown"}


@pytest.mark.slow
def test_pickcube_streams_follow_rebuild_in_private_children(tmp_path: Path):
    import os
    import stat
    import subprocess
    import sys

    pytest.importorskip("newton")
    pytest.importorskip("mujoco_warp")
    pytest.importorskip("trimesh")
    root = Path(__file__).parents[2]
    folder = tmp_path / "experiment"
    cmd = [
        sys.executable,
        "-m",
        "examples.assets.reproduce_pickcube",
        "--out",
        str(folder),
    ]
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([str(root), os.getenv("PYTHONPATH", "")]),
        "MS_ASSET_OFFLINE": "1",
        "MS_ASSET_SHARED_OUTPUTS": "1",
        "CUDA_VISIBLE_DEVICES": "",
        "TMPDIR": str(tmp_path),
    }
    for extra in (["--vision", "--trace-mesh-reads"], ["--verify"]):
        subprocess.run(
            [*cmd, *extra], cwd=tmp_path, env=env, umask=0o027, check=True, timeout=300
        )
    comparison = json.loads((folder / "comparison.json").read_bytes())
    assert comparison["vision"] and comparison["io_observer"] == "trimesh.read"
    assert comparison["unknown_reads"] == ["README.md"]
    assert comparison["trimesh_version"]
    assert stat.S_IMODE((folder / "comparison.json").stat().st_mode) == 0o640
    for name in ("original", "relocated"):
        capture = folder / name
        run = json.loads((capture / "run.json").read_bytes())
        for filename in ("assets.json", "run.json", "samples.npz", "preflight.json"):
            assert stat.S_IMODE((capture / filename).stat().st_mode) == 0o640
        verify_run(capture / "run.json").require_match()
        events = run["events"]
        (rebuild,) = [
            i for i, e in enumerate(events) if e["details"].get("scene_changed")
        ]
        meshes = [row for row in run["resources"] if "stream_at" in row]
        assert len(meshes) == 20 and all(
            row["stream_at"] == [0, rebuild] for row in meshes
        )
        assert sum(row["read"] == "verified_bytes" for row in run["resources"]) == 22
        for i, e in enumerate(events):
            if i not in (0, rebuild):
                assert not e["observed_reads"]
                continue
            reads = e["observed_reads"]
            assert len(reads) == 20
            assert sum(r["complete_reads"] for r in reads) == 21
            (twice,) = [r for r in reads if r["complete_reads"] == 2]
            assert twice["path"].endswith("/finger.glb")
            assert sum(r["path"].endswith(".stl") for r in reads) == 9
            assert sum(r["path"].endswith(".glb") for r in reads) == 11
        assert str(tmp_path) not in json.dumps(run)


def test_conflicting_complete_streams_do_not_replace_each_other(tmp_path: Path):
    from examples.assets.trimesh_reads import TrimeshReads

    module = _trimesh()
    path = tmp_path / "changed.glb"
    path.write_bytes(b"aaa")
    with (
        pytest.raises(IntegrityError, match="conflicting stream"),
        TrimeshReads()((path,)),
    ):
        for content in (b"aaa", b"bbb"):
            path.write_bytes(content)
            with module.open(path, "rb") as stream:
                assert stream.read() == content
    assert "open" not in vars(module)


def test_other_thread_and_other_opener_are_not_attributed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from concurrent.futures import ThreadPoolExecutor

    from examples.assets.trimesh_reads import TrimeshReads

    module = _trimesh()
    path = tmp_path / "other.glb"
    path.write_bytes(b"example")

    def unrelated() -> bytes:
        with module.open(path, "rb") as stream:
            return stream.read()

    with TrimeshReads()((path,)) as result, ThreadPoolExecutor(1) as pool:
        assert pool.submit(unrelated).result(timeout=3) == b"example"
    assert not result
    with monkeypatch.context() as patcher:
        patcher.setattr(module, "open", builtins.open, raising=False)
        with (
            pytest.raises(RuntimeError, match="custom opener"),
            TrimeshReads()((path,)),
        ):
            pass
        assert module.open is builtins.open
