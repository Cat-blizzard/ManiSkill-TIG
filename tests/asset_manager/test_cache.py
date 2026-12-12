"""Exercise actual files, Range requests, inter-process locks and failure boundaries."""

from __future__ import annotations

import hashlib
import io
import json
import multiprocessing
import socket
import stat
import threading
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import replace
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from mani_skill.asset_manager import (
    AssetCache,
    AssetFile,
    AssetManager,
    AssetRegistry,
    AssetSpec,
    CatalogError,
    DownloadError,
    DownloadPolicy,
    IntegrityError,
    MissingResourceError,
    OfflineError,
    ResourceError,
    VersionError,
    ZipSource,
)

if TYPE_CHECKING:
    from .conftest import Origin, Responder

DATA = b"pinned model data\n" * 2000


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def remote(url: str, *mirrors: str, content: bytes = DATA) -> AssetSpec:
    return AssetSpec(
        "lab/robot",
        "2026.1",
        "Lab robot",
        "robot",
        "robot.urdf",
        origin="remote",
        files=(AssetFile("robot.urdf", sha(content), (url, *mirrors)),),
        source="Lab public archive",
        revision="example-revision",
        license="example terms",
        redistribution="test only",
    )


def cache(tmp_path: Path, **policy: int) -> AssetCache:
    return AssetCache(
        tmp_path / "cache", offline=False, policy=DownloadPolicy(**policy)
    )


def transfer(root: Path, spec: AssetSpec) -> str:
    return sha(AssetCache(root, offline=False).fetch(spec).read_bytes())


def truncated(handler: BaseHTTPRequestHandler) -> None:
    handler.send_response(200)
    handler.send_header("Content-Length", str(len(DATA)))
    handler.end_headers()
    handler.wfile.write(DATA[:743])


def partial(handler: BaseHTTPRequestHandler) -> None:
    handler.send_response(206)
    handler.send_header("Content-Range", f"bytes 743-{len(DATA) - 1}/{len(DATA)}")
    handler.end_headers()
    handler.wfile.write(DATA[743:])


def bad_range(handler: BaseHTTPRequestHandler) -> None:
    handler.send_response(206)
    handler.send_header("Content-Range", f"bytes 744-{len(DATA) - 1}/{len(DATA)}")
    handler.end_headers()
    handler.wfile.write(DATA[744:])


@pytest.mark.parametrize("answer", [partial, DATA, bad_range, 416])
def test_interrupted_range_restart_and_recovery(
    origin: Origin, tmp_path: Path, answer: Responder | int | bytes
):
    spec = remote(origin.route("/asset", truncated, answer, DATA))
    store = cache(tmp_path, attempts=1)
    with pytest.raises(DownloadError, match="interrupted"):
        store.fetch(spec)
    assert not store.path(spec).exists()
    assert len(list(store.root.rglob("*.part"))) == 1
    with pytest.raises(OfflineError):
        AssetCache(store.root, offline=True).fetch(spec)
    assert origin.requests == [("/asset", None)]
    assert cache(tmp_path).fetch(spec).read_bytes() == DATA
    assert origin.requests[1] == ("/asset", "bytes=743-")
    if answer in (bad_range, 416):
        assert origin.requests[2] == ("/asset", None)
    assert not list(store.root.rglob("*.part"))


def test_no_publish_until_all_files_are_verified(origin: Origin, tmp_path: Path):
    spec = remote(origin.route("/a", DATA))
    extra = AssetFile(
        "textures/base.png", sha(b"image"), (origin.route("/b", b"bad", b"image"),)
    )
    spec = replace(spec, files=(*spec.files, extra))
    store = cache(tmp_path, attempts=1)
    with pytest.raises(DownloadError, match="expected SHA-256"):
        store.fetch(spec)
    assert not store.path(spec).exists()
    assert not list((store.root / "trees").iterdir())
    assert store.fetch(spec).read_bytes() == DATA
    assert origin.requests == [("/a", None), ("/b", None), ("/b", None)]
    assert (store.path(spec).parent / extra.path).read_bytes() == b"image"


def test_offline_hit_miss_and_provenance(
    origin: Origin, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    url = origin.route("/item?access=secret", DATA)
    spec = remote(url)
    monkeypatch.setenv("MS_ASSET_CACHE", str(tmp_path))
    monkeypatch.setenv("MS_ASSET_OFFLINE", "true")
    store = AssetCache()
    assert store.offline and store.root == tmp_path
    with pytest.raises(OfflineError, match="lab/robot@2026.1"):
        store.fetch(spec)
    assert not origin.requests
    path = AssetCache(offline=False).fetch(spec)
    receipt = (path.parent.parent / "receipt.json").read_text()
    assert "secret" not in receipt
    obj = json.loads(receipt)
    for k in ("license", "revision", "source", "redistribution", "version"):
        assert obj[k] == getattr(spec, k)

    def unexpected_network(*args: object, **kwargs: object) -> None:
        pytest.fail("network attempt")

    monkeypatch.setattr(socket, "getaddrinfo", unexpected_network)
    assert store.fetch(spec) == store.check(spec) == path
    with pytest.raises(OfflineError):
        store.fetch(replace(spec, version="2026.2"))
    assert len(origin.requests) == 1
    monkeypatch.setenv("MS_ASSET_OFFLINE", "typo")
    with pytest.raises(ValueError):
        AssetCache()


@pytest.mark.parametrize(
    "damage", ["bytes", "missing", "receipt", "extra", "symlink", "directory"]
)
def test_corruption_offline_diagnosis_online_repair(
    origin: Origin, tmp_path: Path, damage: str
):
    spec = remote(origin.route("/item", DATA))
    store = cache(tmp_path)
    path = store.fetch(spec)
    external = tmp_path / "unrelated"
    external.write_bytes(DATA)
    if damage == "bytes":
        path.write_bytes(b"X" * len(DATA))
    elif damage == "missing":
        path.unlink()
    elif damage == "receipt":
        (path.parent.parent / "receipt.json").write_text('{"incomplete":')
    elif damage == "extra":
        path.with_suffix(".srdf").touch()
    elif damage == "symlink":
        path.unlink()
        path.symlink_to(external)
    else:
        path.unlink()
        path.mkdir()
    with pytest.raises(IntegrityError):
        AssetCache(store.root, offline=True).fetch(spec)
    with pytest.raises(IntegrityError):
        store.check(spec)
    assert len(origin.requests) == 1
    assert store.fetch(spec).read_bytes() == DATA
    assert not path.is_symlink() and not path.with_suffix(".srdf").exists()
    assert external.read_bytes() == DATA
    assert len(origin.requests) == 2


def test_conflicting_pin_is_never_silently_reused(origin: Origin, tmp_path: Path):
    first = remote(origin.route("/original", DATA))
    next_spec = remote(origin.route("/next", b"next"), content=b"next")
    store = cache(tmp_path)
    one = store.fetch(first)
    with pytest.raises(VersionError, match="cached tree_sha256"):
        store.fetch(next_spec)
    assert len(origin.requests) == 1
    next_spec = replace(next_spec, version="2026.2")
    two = store.fetch(next_spec)
    assert one != two
    assert one.read_bytes() == DATA and two.read_bytes() == b"next"
    assert store.evict(first)
    assert not store.evict(first)
    assert store.check(next_spec) == two
    with pytest.raises(CatalogError):
        store.evict(AssetRegistry.builtin().get("table"))


def test_retry_fallback_and_limits(origin: Origin, tmp_path: Path):
    spec = remote(origin.route("/a", 404), origin.route("/b", 503, DATA))
    store = cache(tmp_path, attempts=2)
    assert store.fetch(spec).read_bytes() == DATA
    assert origin.requests == [("/a", None), ("/b", None), ("/b", None)]
    store.evict(spec)
    with pytest.raises(DownloadError, match="byte limit"):
        cache(tmp_path, attempts=1, max_file_bytes=1).fetch(spec)
    with pytest.raises(ValueError):
        DownloadPolicy(timeout=float("inf"))
    with pytest.raises(ValueError):
        DownloadPolicy(attempts=0)


def test_cache_symlink_parent_is_rejected(origin: Origin, tmp_path: Path):
    spec = remote(origin.route("/item", DATA))
    store = cache(tmp_path)
    external = tmp_path / "external"
    external.mkdir()
    store.root.mkdir()
    (store.root / "trees").symlink_to(external, target_is_directory=True)
    with pytest.raises((ResourceError, IntegrityError)):
        store.fetch(spec)
    assert not list(external.iterdir()) and not origin.requests


def test_dependency_acquisition_orders_local_before_network(
    origin: Origin, tmp_path: Path
):
    spec = remote(origin.route("/item", DATA))
    local = AssetSpec(
        "scene", "x", "scene", "scene", "table.glb", dependencies=(spec.ref,)
    )
    manager = AssetManager(
        AssetRegistry([spec, local], local_root=tmp_path), cache=cache(tmp_path)
    )
    with pytest.raises(MissingResourceError):
        manager.resolve("scene")
    assert not origin.requests
    (tmp_path / "table.glb").touch()
    with manager.acquire("scene") as resolved:
        assert [a.spec for a in resolved] == [spec, local]
        assert resolved[0].path.read_bytes() == DATA
        assert manager.resolve("scene") == tmp_path / "table.glb"
    assert len(origin.requests) == 1


def test_atomic_publication_multiple_processes(origin: Origin, tmp_path: Path):
    started = threading.Event()
    release = threading.Event()

    def slow(h: BaseHTTPRequestHandler):
        h.send_response(200)
        h.send_header("Content-Length", str(len(DATA)))
        h.end_headers()
        h.wfile.write(DATA[:100])
        started.set()
        release.wait(12)
        h.wfile.write(DATA[100:])

    store = cache(tmp_path)
    spec = remote(origin.route("/slow", slow))
    with ProcessPoolExecutor(
        5, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        futures = [pool.submit(transfer, store.root, spec) for _ in range(10)]
        try:
            assert started.wait(10)
            assert not store.path(spec).exists()
            assert not list((store.root / "trees").iterdir())
        finally:
            release.set()
        assert all(f.result(timeout=20) == sha(DATA) for f in futures)
    assert origin.requests == [("/slow", None)]
    assert store.check(spec).read_bytes() == DATA


def test_shared_readers_guard_eviction(origin: Origin, tmp_path: Path):
    spec = remote(origin.route("/item", DATA))
    store = cache(tmp_path)
    entered = threading.Event()

    def remove():
        entered.set()
        return store.evict(spec)

    with ThreadPoolExecutor(3) as pool:
        with store.lease(spec) as root:
            assert (
                pool.submit(store.check, spec).result(timeout=5)
                == root / spec.entrypoint
            )
            future = pool.submit(remove)
            assert entered.wait(5)
            time.sleep(0.05)
            assert not future.done() and store.path(spec).read_bytes() == DATA
        assert future.result(timeout=5)
    assert not store.path(spec).exists()


def zipped(
    origin: Origin,
    members: list[tuple[str | zipfile.ZipInfo, bytes]],
    *,
    archive_digest: str | None = None,
    member_digest: str | None = None,
) -> AssetSpec:
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name, content in members:
            z.writestr(name, content)
    data = stream.getvalue()
    url = origin.route("/archive.zip", data)
    return replace(
        remote(url),
        files=(AssetFile("robot.urdf", member_digest or sha(DATA)),),
        archive=ZipSource(archive_digest or sha(data), (url,), "package"),
    )


def test_zip_extract_only_declared_subset(origin: Origin, tmp_path: Path):
    spec = zipped(
        origin, [("package/robot.urdf", DATA), ("other/license.txt", b"extra")]
    )
    store = cache(tmp_path)
    path = store.fetch(spec)
    assert path.read_bytes() == DATA and set(path.parent.iterdir()) == {path}
    assert store.fetch(spec) == path
    assert len(origin.requests) == 1


@pytest.mark.parametrize(
    "case",
    [
        "../bad",
        "package/../../bad",
        "/abs",
        "C:/file",
        "a\\b",
        "link",
        "duplicate",
        "missing",
        "file_digest",
        "archive_digest",
        "expanded",
        "count",
    ],
)
def test_zip_rejection(origin: Origin, tmp_path: Path, case: str):
    items: list[tuple[str | zipfile.ZipInfo, bytes]] = [("package/robot.urdf", DATA)]
    kwargs: dict[str, str] = {}
    policy = {"attempts": 1}
    if case == "link":
        link = zipfile.ZipInfo("package/bad")
        link.external_attr = (stat.S_IFLNK | 0o777) << 16
        items.append((link, b"../target"))
    elif case == "duplicate":
        items *= 2
    elif case == "missing":
        items = []
    elif case == "file_digest":
        kwargs["member_digest"] = "0" * 64
    elif case == "archive_digest":
        kwargs["archive_digest"] = "0" * 64
    elif case == "expanded":
        policy["max_file_bytes"] = 100
    elif case == "count":
        items.append(("package/a", b"x"))
        policy["max_zip_members"] = 1
    else:
        items.append((case, b"x"))
    if case == "duplicate":
        with pytest.warns(UserWarning):
            spec = zipped(origin, items, **kwargs)
    else:
        spec = zipped(origin, items, **kwargs)
    store = cache(tmp_path, **policy)
    with pytest.raises((DownloadError, IntegrityError)):
        store.fetch(spec)
    assert not store.path(spec).exists()
    assert not (tmp_path / "bad").exists()


def test_failure_at_commit_preserves_only_verified_partials(
    origin: Origin, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import os

    spec = remote(origin.route("/item", DATA))
    store = cache(tmp_path)
    original = os.replace

    def interrupt(src: Path, dst: Path) -> None:
        if Path(src).name == "stage":
            raise OSError("simulated failure at rename")
        original(src, dst)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", interrupt)
        with pytest.raises(DownloadError, match="simulated failure"):
            store.fetch(spec)
    assert not store.path(spec).exists()
    assert not list(store.root.rglob("stage"))
    assert store.fetch(spec).read_bytes() == DATA
    assert len(origin.requests) == 1


def test_crash_before_publication_leaves_no_lock_or_visible_partial(
    origin: Origin, tmp_path: Path
):
    import subprocess
    import sys

    spec = remote(origin.route("/item", DATA))
    store = cache(tmp_path)
    child = """
import os, sys
from pathlib import Path
from typing import TYPE_CHECKING
from mani_skill.asset_manager import AssetRegistry, AssetCache
spec=AssetRegistry.loads(sys.stdin.read()).list()[0]
original=os.replace
def stop(src,dst):
    if Path(src).name=="stage":
        os._exit(25)
    original(src,dst)
os.replace=stop
AssetCache(Path(sys.argv[1]),offline=False).fetch(spec)
"""
    result = subprocess.run(
        [sys.executable, "-c", child, str(store.root)],
        input=AssetRegistry([spec]).dumps(),
        text=True,
        timeout=15,
        check=False,
    )
    assert result.returncode == 25
    assert not store.path(spec).exists()
    assert store.fetch(spec).read_bytes() == DATA
    assert len(origin.requests) == 1


def test_downloaded_xarm_catalog_pins_match_provenance():
    from mani_skill import PACKAGE_ASSET_DIR

    root = Path(__file__).resolve().parents[2]
    example = AssetRegistry.from_file(root / "examples/assets/xarm6.json").get(
        "ms3/xarm6_nogripper"
    )
    text = (PACKAGE_ASSET_DIR / "robots/xarm6/PROVENANCE.md").read_text()
    assert example.archive and example.archive.sha256 in text
    assert example.revision is not None
    assert example.revision in text and example.version in text
    assert len(example.files) == 18 and all(
        f.sha256[:16] in text for f in example.files
    )
    assert (
        example.tree_sha256
        != AssetRegistry.builtin().get("xarm6_nogripper").tree_sha256
    )


def test_offline_seed_verifies_both_layers_without_network(
    origin: Origin, tmp_path: Path
):
    spec = zipped(origin, [("package/robot.urdf", DATA)])
    archive = tmp_path / "transferred.zip"
    payload = origin.routes["/archive.zip"][0]
    assert isinstance(payload, bytes)
    archive.write_bytes(payload)
    store = AssetCache(tmp_path / "cold", offline=True)
    result = store.seed(spec, archive)
    assert store.fetch(spec) == result and result.read_bytes() == DATA
    assert archive.is_file() and not origin.requests
    archive.write_bytes(b"unverified")
    with pytest.raises(IntegrityError, match="ZIP SHA-256"):
        store.seed(spec, archive)
    assert store.fetch(spec) == result
    with pytest.raises(CatalogError):
        store.seed(remote(origin.url), archive)
    assert not origin.requests


def test_offline_and_checks_are_read_only(
    origin: Origin, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    spec = remote(origin.route("/item", DATA))
    target = tmp_path / "absent"
    cold = AssetCache(target, offline=True)
    with pytest.raises(OfflineError):
        cold.fetch(spec)
    with pytest.raises(OfflineError):
        AssetCache(target).check(spec)
    assert not target.exists()
    entry = AssetCache(target, offline=False).fetch(spec)
    with monkeypatch.context() as mp:

        def fail(*args: object, **kwargs: object) -> None:
            pytest.fail("cache hit must not need mkdir")

        mp.setattr(Path, "mkdir", fail)
        assert cold.check(spec) == entry
        assert cold.fetch(spec) == entry


def test_repair_nonfinite_receipt(origin: Origin, tmp_path: Path):
    spec = remote(origin.route("/item", DATA))
    store = cache(tmp_path)
    path = store.fetch(spec)
    receipt = path.parent.parent / "receipt.json"
    receipt.write_text('{"version":1e999}')
    with pytest.raises(IntegrityError):
        store.check(spec)
    assert store.fetch(spec) == path
    assert len(origin.requests) == 2


def test_metadata_conflict_and_mirror_change(origin: Origin, tmp_path: Path):
    from mani_skill.asset_manager import AssetRef

    spec = remote(origin.route("/first", DATA))
    store = cache(tmp_path)
    first = store.fetch(spec)
    for field, other in (
        ("package_dir", "."),
        ("revision", "different"),
        ("license", "changed terms"),
        ("redistribution", "changed policy"),
        ("source", "different source"),
        ("dependencies", (AssetRef("other", "1"),)),
    ):
        with pytest.raises(VersionError, match="cached " + field):
            store.fetch(replace(spec, **{field: other}))
    assert store.fetch(remote(origin.route("/mirror", DATA))) == first
    assert origin.requests == [("/first", None)]


@pytest.mark.parametrize(
    ("code", "headers", "message"),
    [
        (200, {"Content-Length": "-1"}, "invalid Content-Length"),
        (200, {"Content-Encoding": "gzip"}, "encoded response"),
        (206, {"Content-Range": "bytes 0-1/2"}, "Content-Range"),
        (204, {}, "HTTP status 204"),
        (200, {}, "byte limit"),
    ],
)
def test_malformed_http_rejected_before_commit(
    origin: Origin, tmp_path: Path, code: int, headers: dict[str, str], message: str
):
    def response(h: BaseHTTPRequestHandler) -> None:
        h.send_response(code)
        for key, value in headers.items():
            h.send_header(key, value)
        h.end_headers()
        if code == 200 and not headers:
            h.wfile.write(DATA)

    spec = remote(origin.route("/invalid", response))
    store = cache(tmp_path, attempts=1, max_file_bytes=len(DATA) - 1)
    with pytest.raises(DownloadError, match=message):
        store.fetch(spec)
    assert not store.path(spec).exists()


def test_redirect_mirror_and_downgrade(origin: Origin, tmp_path: Path):
    from urllib.request import Request

    from mani_skill.asset_manager._download import _Redirect

    def redirect(h: BaseHTTPRequestHandler) -> None:
        h.send_response(302)
        h.send_header("Location", "/ok")
        h.end_headers()

    origin.route("/ok", DATA)
    spec = remote(origin.route("/go", redirect))
    assert cache(tmp_path).fetch(spec).read_bytes() == DATA
    assert origin.requests == [("/go", None), ("/ok", None)]
    for value in (
        "http://example.test/file",
        "https://u:p@example.test/path",
        "file:///file",
    ):
        with pytest.raises(DownloadError, match="redirect"):
            _Redirect().redirect_request(
                Request("https://example.test"), None, 302, "", {}, value
            )


def test_invalid_deflate_reports_asset_error(origin: Origin, tmp_path: Path):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("robot.urdf", DATA)
    body = bytearray(stream.getvalue())
    # Reserved DEFLATE block type in the first compressed byte.
    body[30 + len("robot.urdf")] = 0x07
    raw = bytes(body)
    url = origin.route("/corrupt.zip", raw)
    spec = replace(
        remote(url),
        files=(AssetFile("robot.urdf", sha(DATA)),),
        archive=ZipSource(sha(raw), (url,)),
    )
    store = cache(tmp_path)
    with pytest.raises(DownloadError, match="ZIP"):
        store.fetch(spec)
    assert not store.path(spec).exists()
