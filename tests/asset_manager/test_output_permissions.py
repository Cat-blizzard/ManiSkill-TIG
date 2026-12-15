"""Keep private caches and explicitly shared result artifacts separate on Linux."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from mani_skill.asset_manager import ManifestError
from mani_skill.asset_manager._snapshot import write_atomic

if TYPE_CHECKING:
    from .conftest import Origin


@pytest.mark.parametrize(
    ("shared", "mask", "expected"),
    [
        (False, 0o022, 0o600),
        (False, 0o000, 0o600),
        (True, 0o022, 0o644),
        (True, 0o027, 0o640),
        (True, 0o077, 0o600),
    ],
)
def test_new_outputs_use_explicit_sharing_and_process_umask(
    tmp_path: Path, shared: bool, mask: int, expected: int
):
    # Change only this child process's umask. Replacing os.umask catches
    # implementations that briefly make unrelated file creation less private.
    script = """
import os,sys
from pathlib import Path
from unittest.mock import patch
from mani_skill.asset_manager import AssetRecorder, verify_run, verify_manifest
from mani_skill.asset_manager._snapshot import atomic_output, write_atomic
out = Path(sys.argv[1])
r = AssetRecorder(history=True)
r.read("table", lambda reader: reader.read_bytes())
with patch.object(os, "umask", side_effect=AssertionError("changed process state")):
    r.save(out / "assets.json")
    r.save_run(out / "run.json")
    write_atomic(out / "comparison.json", {"ok": True})
    with atomic_output(out / "samples.npz") as fd, open(fd, "wb", closefd=False) as stream:
        assert os.fstat(fd).st_mode & 0o777 == 0o600
        stream.write(b"sample")
verify_manifest(out / "assets.json").require_match()
verify_run(out / "run.json").require_match()
"""
    env = dict(os.environ)
    env.pop("MS_ASSET_SHARED_OUTPUTS", None)
    if shared:
        env["MS_ASSET_SHARED_OUTPUTS"] = "1"
    subprocess.run(
        [sys.executable, "-B", "-c", script, str(tmp_path)],
        check=True,
        env=env,
        umask=mask,
        timeout=30,
    )
    for name in ("assets.json", "run.json", "comparison.json", "samples.npz"):
        assert stat.S_IMODE((tmp_path / name).stat().st_mode) == expected


@pytest.mark.parametrize("mode", [0o600, 0o640, 0o644, 0o660])
def test_atomic_replacement_retains_existing_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: int
):
    target = tmp_path / "catalog.json"
    target.write_text("{}")
    target.chmod(mode)
    before = target.stat()
    monkeypatch.setenv("MS_ASSET_SHARED_OUTPUTS", "1")
    write_atomic(target, {"pinned": True})
    assert stat.S_IMODE(target.stat().st_mode) == mode
    assert before.st_ino != target.stat().st_ino
    assert json.loads(target.read_bytes()) == {"pinned": True}


def test_output_link_and_bad_sharing_option_do_not_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    original = tmp_path / "model"
    original.write_bytes(b"unchanged")
    target = tmp_path / "report.json"
    target.symlink_to(original)
    with pytest.raises(ManifestError, match="regular"):
        write_atomic(target, {"abc": 123})
    assert target.is_symlink() and original.read_bytes() == b"unchanged"
    target.unlink()
    monkeypatch.setenv("MS_ASSET_SHARED_OUTPUTS", "typo")
    with pytest.raises(ManifestError, match="MS_ASSET_SHARED_OUTPUTS"):
        write_atomic(target, {"abc": 123})
    assert not target.exists() and not list(tmp_path.glob(".assets-*"))


def test_chmod_failure_keeps_previous_contents_and_permissions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    target = tmp_path / "output.json"
    target.write_bytes(b"previous")
    target.chmod(0o640)

    def fail(fd: int, mode: int) -> None:
        raise PermissionError("cannot set requested mode")

    monkeypatch.setattr(os, "fchmod", fail)
    with pytest.raises(ManifestError, match="requested mode"):
        write_atomic(target, {"new": True})
    assert target.read_bytes() == b"previous"
    assert stat.S_IMODE(target.stat().st_mode) == 0o640
    assert not list(tmp_path.glob(".assets-*"))


def test_sharing_never_opens_the_cache_or_its_partials(tmp_path: Path, origin: Origin):
    from http.server import BaseHTTPRequestHandler

    def incomplete(h: BaseHTTPRequestHandler) -> None:
        h.send_response(200)
        h.send_header("Content-Length", "7")
        h.end_headers()
        h.wfile.write(b"pay")

    origin.route("/download", incomplete, b"payload")
    script = """
import hashlib, sys
from pathlib import Path
from mani_skill.asset_manager import AssetFile, AssetSpec, AssetCache, DownloadError, DownloadPolicy
folder = Path(sys.argv[1])
spec = AssetSpec("probe","1","Example","data","sub/dir/sample.bin",
    origin="remote", files=(AssetFile("sub/dir/sample.bin", hashlib.sha256(b"payload").hexdigest(),
    (sys.argv[2],)),))
cache = AssetCache(folder, offline=False, policy=DownloadPolicy(attempts=1))
def check():
    for p in (folder,*folder.rglob("*")):
        expected = 0o700 if p.is_dir() else 0o600
        assert p.stat().st_mode & 0o777 == expected, (p.name, oct(p.stat().st_mode))
try:
    cache.fetch(spec)
except DownloadError as exc:
    assert "interrupted" in str(exc)
else:
    raise AssertionError("expected an incomplete download")
assert list(folder.rglob("*.part"))
check()
assert cache.fetch(spec).read_bytes() == b"payload"
check()
"""
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            script,
            str(tmp_path / "private"),
            origin.url + "/download",
        ],
        check=True,
        env={**os.environ, "MS_ASSET_SHARED_OUTPUTS": "1"},
        umask=0,
        timeout=30,
    )


def test_sharing_without_procfs_falls_back_to_private(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("MS_ASSET_SHARED_OUTPUTS", "yes")
    target = tmp_path / "safe.json"

    def hidden(path: Path) -> bytes:
        raise PermissionError("procfs unavailable")

    monkeypatch.setattr(Path, "read_bytes", hidden)
    write_atomic(target, {"x": 1})
    assert stat.S_IMODE(target.stat().st_mode) == 0o600


def test_existing_mode_kept_even_if_new_reports_are_private(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.delenv("MS_ASSET_SHARED_OUTPUTS", raising=False)
    path = tmp_path / "project.json"
    path.touch()
    path.chmod(0o640)
    write_atomic(path, {"shared": True})
    assert stat.S_IMODE(path.stat().st_mode) == 0o640
