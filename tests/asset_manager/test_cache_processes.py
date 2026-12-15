"""Multiple independent Linux clients. No shared user data or external servers."""

from __future__ import annotations

import hashlib
import io
import json
import multiprocessing
import os
import subprocess
import sys
import threading
import zipfile
from concurrent.futures import ProcessPoolExecutor
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import pytest

from mani_skill.asset_manager import (
    AssetCache,
    AssetFile,
    AssetManager,
    AssetRecorder,
    AssetRegistry,
    AssetSpec,
    CacheBusyError,
    DownloadError,
    DownloadPolicy,
    IntegrityError,
    OfflineError,
    ZipSource,
    verify_run,
)
from mani_skill.asset_manager.__main__ import main

if TYPE_CHECKING:
    from .conftest import Origin


def _sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _model(url: str) -> tuple[AssetSpec, bytes]:
    data = {f"part/{i:03}.bin": i.to_bytes(4, "little") * 4096 for i in range(32)}
    entry = "assembly.gltf"
    data[entry] = json.dumps(
        {
            "asset": {"version": "2.0"},
            "buffers": [
                {"uri": name, "byteLength": len(payload)}
                for name, payload in data.items()
            ],
        }
    ).encode()
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as z:
        for name, payload in data.items():
            z.writestr("dataset/" + name, payload)
    body = stream.getvalue()
    return AssetSpec(
        "test/zip",
        "release",
        "Test assembly",
        "scene",
        entry,
        origin="remote",
        files=tuple(AssetFile(name, _sha(payload)) for name, payload in data.items()),
        archive=ZipSource(_sha(body), (url,), prefix="dataset"),
        license="synthetic test",
        redistribution="test only",
    ), body


def _consume(root: Path, spec: AssetSpec, marker: Path) -> str:
    # Count actual publications attempted in each isolated worker, not just GETs.
    import mani_skill.asset_manager.cache as module

    materialize = module.materialize

    def counted(*args: Any, **kwargs: Any):
        with marker.open("ab", buffering=0) as stream:
            stream.write(b"x")
        materialize(*args, **kwargs)

    with patch.object(module, "materialize", counted):
        manager = AssetManager(
            AssetRegistry([spec]), cache=AssetCache(root, offline=False)
        )
        r = AssetRecorder(manager, history=True)
        r.read(spec.ref, lambda v: v.read_bytes("part/017.bin"))
        data = r.run_record()
        assert len(data["resources"]) == 33
        assert sum(f["read"] == "verified_bytes" for f in data["resources"]) == 1
        return data["manifest"]["assets"][0]["tree_sha256"]


def _evict_if_free(root: Path, spec: AssetSpec) -> bool:
    try:
        return AssetCache(root, offline=True).evict(spec, wait=False)
    except CacheBusyError:
        return False


def test_concurrent_zip_resume_repair_and_lease(origin: Origin, tmp_path: Path):
    spec, body = _model(origin.url + "/bundle")
    split = len(body) // 3
    reached = threading.Event()
    release = threading.Event()

    def truncated(h: BaseHTTPRequestHandler):
        h.send_response(200)
        h.send_header("Content-Length", str(len(body)))
        h.end_headers()
        h.wfile.write(body[:split])

    def resume(h: BaseHTTPRequestHandler):
        h.send_response(206)
        h.send_header("Content-Range", f"bytes {split}-{len(body) - 1}/{len(body)}")
        h.send_header("Content-Length", str(len(body) - split))
        h.end_headers()
        reached.set()
        release.wait(15)
        h.wfile.write(body[split:])

    origin.route("/bundle", truncated, resume, body)
    root = tmp_path / "private"
    marker = tmp_path / "installs"
    online = AssetCache(root, offline=False, policy=DownloadPolicy(attempts=1))
    cold = AssetCache(root, offline=True)
    with pytest.raises(DownloadError, match="interrupted"):
        online.fetch(spec)
    with pytest.raises(OfflineError):
        cold.fetch(spec)
    (part,) = root.rglob("*.part")
    assert part.stat().st_size == split
    with ProcessPoolExecutor(
        6, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        first = [pool.submit(_consume, root, spec, marker) for _ in range(12)]
        try:
            assert reached.wait(15)
            assert not online.path(spec).exists() and not list(
                (root / "trees").iterdir()
            )
            assert marker.read_bytes() == b"x"
        finally:
            release.set()
        assert {f.result(timeout=30) for f in first} == {spec.tree_sha256}
        assert marker.read_bytes() == b"x"
        assert origin.requests == [("/bundle", None), ("/bundle", f"bytes={split}-")]
        assert not list(root.rglob("*.part"))
        # Corrupt only the synthetic cache. Cold verification diagnoses without repair.
        damaged = cold.check(spec).parent / "part/003.bin"
        damaged.write_bytes(b"#" * damaged.stat().st_size)
        with pytest.raises(IntegrityError, match="part/003.bin: expected SHA-256"):
            cold.fetch(spec)
        assert len(origin.requests) == 2
        repairs = [pool.submit(_consume, root, spec, marker) for _ in range(12)]
        assert {f.result(timeout=30) for f in repairs} == {spec.tree_sha256}
        assert len(origin.requests) == 3 and marker.read_bytes() == b"xx"
        with cold.lease(spec) as leased:
            assert not pool.submit(_evict_if_free, root, spec).result(timeout=10)
            assert (leased / spec.entrypoint).is_file()
        assert pool.submit(_evict_if_free, root, spec).result(timeout=10)
        assert not online.path(spec).exists()
    assert not list((root / "work").iterdir())


def test_exit_during_extraction_recovers_verified_archive(
    origin: Origin, tmp_path: Path
):
    spec, body = _model(origin.url + "/bundle")
    origin.route("/bundle", body)
    cache = AssetCache(tmp_path / "private", offline=False)
    code = """
import os,sys
from pathlib import Path
from mani_skill.asset_manager import AssetRegistry, AssetCache
import mani_skill.asset_manager._download as http
copy=http.copy_stream
def interrupted(stream,path,**kwargs):
    n=copy(stream,path,**kwargs)
    if path.name=="005.bin":
        os._exit(26)
    return n
http.copy_stream=interrupted
spec=AssetRegistry.loads(sys.stdin.read()).list()[0]
AssetCache(Path(sys.argv[1]),offline=False).fetch(spec)
"""
    process = subprocess.run(
        [sys.executable, "-c", code, str(cache.root)],
        input=AssetRegistry([spec]).dumps(),
        text=True,
        timeout=20,
        check=False,
    )
    assert process.returncode == 26 and not cache.path(spec).exists()
    assert not list((cache.root / "trees").iterdir())
    assert list(cache.root.rglob("005.bin"))
    with pytest.raises(OfflineError):
        AssetCache(cache.root, offline=True).fetch(spec)
    assert cache.fetch(spec).is_file()
    assert len(origin.requests) == 1 and not list((cache.root / "work").iterdir())


def _tree_state(root: Path) -> dict[Path, tuple[int, int, int, str | None]]:
    result: dict[Path, tuple[int, int, int, str | None]] = {}
    for path in (root, *root.rglob("*")):
        st = path.lstat()
        digest = _sha(path.read_bytes()) if path.is_file() else None
        result[path.relative_to(root)] = (st.st_ino, st.st_mode, st.st_mtime_ns, digest)
    return result


@pytest.mark.parametrize(
    "read_only",
    [
        pytest.param(False, id="integrity"),
        pytest.param(
            True,
            id="read-only",
            marks=pytest.mark.skipif(
                os.geteuid() == 0,
                reason="root may bypass chmod, run the permission check as an unprivileged user",
            ),
        ),
    ],
)
def test_no_wait_cli_and_read_only_shared_copy(
    read_only: bool,
    origin: Origin,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
):
    spec, body = _model(origin.url + "/bundle")
    origin.route("/bundle", body)
    root = tmp_path / "private"
    registry = AssetRegistry([spec])
    catalog = tmp_path / "catalog.json"
    catalog.write_text(registry.dumps())
    AssetCache(root, offline=False).fetch(spec)
    cold = AssetCache(root, offline=True)
    args = [
        "--catalog",
        str(catalog),
        "--cache-dir",
        str(root),
        "evict",
        str(spec.ref),
        "--no-wait",
    ]
    with cold.lease(spec):
        with pytest.raises(CacheBusyError, match="in use"):
            cold.evict(spec, wait=False)
        assert main(args) == 1 and "CacheBusyError" in capsys.readouterr().err
    paths = [root, *root.rglob("*")]
    original = {path: path.stat().st_mode & 0o777 for path in paths}
    try:
        if read_only:
            for path in paths:
                path.chmod(0o555 if path.is_dir() else 0o444)
            assert not any(os.access(path, os.W_OK) for path in paths)
            with pytest.raises(PermissionError):
                cold.path(spec).open("r+b").close()
        before = _tree_state(root)
        r = AssetRecorder(AssetManager(registry, cache=cold), history=True)
        r.read(spec.ref, lambda v: v.read_bytes("part/000.bin"))
        report = tmp_path / "lease.json"
        r.save_run(report)
        verify_run(report, r.manager).require_match()
        assert len(origin.requests) == 1
        assert _tree_state(root) == before
    finally:
        for path, mode in original.items():
            path.chmod(mode)
    assert main(args) == 0 and json.loads(capsys.readouterr().out)["removed"]
