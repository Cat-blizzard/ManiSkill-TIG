"""Loopback HTTP only. Count actual requests, Range headers and elapsed time."""

from __future__ import annotations

import hashlib
import threading
import time
from dataclasses import replace
from email.utils import formatdate
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from mani_skill.asset_manager import (
    AssetCache,
    AssetFile,
    AssetSpec,
    DownloadError,
    DownloadPolicy,
)

if TYPE_CHECKING:
    from .conftest import Origin

DATA = bytes(range(256)) * 32
SHA = hashlib.sha256(DATA).hexdigest()


def _asset(*urls: str) -> AssetSpec:
    return AssetSpec(
        "test/transport",
        "one",
        "Transfer fixture",
        "data",
        "payload.bin",
        origin="remote",
        files=(AssetFile("payload.bin", SHA, urls),),
    )


def _online(root: Path, **policy: Any) -> AssetCache:
    return AssetCache(root / "cache", policy=DownloadPolicy(**policy), offline=False)


def _incomplete(handler: BaseHTTPRequestHandler) -> None:
    handler.send_response(200)
    handler.send_header("Content-Length", str(len(DATA)))
    handler.end_headers()
    handler.wfile.write(DATA[:20])


def _resume(handler: BaseHTTPRequestHandler) -> None:
    start = int(handler.headers["Range"].removeprefix("bytes=").removesuffix("-"))
    handler.send_response(206)
    handler.send_header("Content-Length", str(len(DATA) - start))
    handler.send_header("Content-Range", f"bytes {start}-{len(DATA) - 1}/{len(DATA)}")
    handler.end_headers()
    handler.wfile.write(DATA[start:])


def test_bad_full_replies_advance_once_per_mirror(origin: Origin, tmp_path: Path):
    spec = _asset(
        origin.route("/wrong1", b"bad"),
        origin.route("/wrong2", DATA[::-1]),
        origin.route("/right", DATA),
    )
    cache = _online(tmp_path, attempts=4)
    assert cache.fetch(spec).read_bytes() == DATA
    assert origin.requests == [("/wrong1", None), ("/wrong2", None), ("/right", None)]
    assert not list(cache.root.rglob("*.part"))


def test_one_corrupt_resume_can_restart_cleanly(origin: Origin, tmp_path: Path):
    spec = _asset(origin.route("/object", _incomplete, _resume, DATA))
    cache = _online(tmp_path, attempts=1)
    with pytest.raises(DownloadError, match="interrupted"):
        cache.fetch(spec)
    (partial,) = cache.root.rglob("*.part")
    partial.write_bytes(b"!" * 20)
    assert _online(tmp_path, attempts=2).fetch(spec).read_bytes() == DATA
    assert origin.requests == [
        ("/object", None),
        ("/object", "bytes=20-"),
        ("/object", None),
    ]


@pytest.mark.parametrize("actual_resume", [True, False])
def test_ignored_range_is_already_a_full_reply(
    origin: Origin, tmp_path: Path, actual_resume: bool
):
    response = _resume if actual_resume else b"wrong full response"
    spec = _asset(
        origin.route("/first", _incomplete, response, b"wrong again"),
        origin.url + "/backup",
    )
    cache = _online(tmp_path, attempts=1)
    # Install the partial without using the fallback mirror yet.
    first = _asset(origin.url + "/first")
    with pytest.raises(DownloadError):
        cache.fetch(first)
    (partial,) = cache.root.rglob("*.part")
    partial.write_bytes(b"!" * 20)
    origin.route("/backup", DATA)
    assert _online(tmp_path, attempts=4).fetch(spec).read_bytes() == DATA
    expected = [("/first", None), ("/first", "bytes=20-")]
    if actual_resume:
        expected.append(("/first", None))
    assert origin.requests == [*expected, ("/backup", None)]


@pytest.mark.parametrize("status", [429, 503])
def test_retry_after_seconds_and_http_date(origin: Origin, tmp_path: Path, status: int):
    instants: list[float] = []

    def unavailable(handler: BaseHTTPRequestHandler) -> None:
        instants.append(time.monotonic())
        handler.send_response(status)
        value = "1" if status == 429 else formatdate(time.time() + 2, usegmt=True)
        handler.send_header("Retry-After", value)
        handler.end_headers()

    def success(handler: BaseHTTPRequestHandler) -> None:
        instants.append(time.monotonic())
        handler.send_response(200)
        handler.end_headers()
        handler.wfile.write(DATA)

    spec = _asset(origin.route("/limited", unavailable, success))
    assert _online(tmp_path, attempts=2).fetch(spec).read_bytes() == DATA
    assert origin.requests == [("/limited", None), ("/limited", None)]
    assert instants[1] - instants[0] >= 0.95


@pytest.mark.parametrize("header", ["999999999999999999999", "nonsense", "-10"])
def test_retry_after_cap_and_malformed_values(
    origin: Origin, tmp_path: Path, header: str
):
    instants: list[float] = []

    def limited(h: BaseHTTPRequestHandler) -> None:
        instants.append(time.monotonic())
        h.send_response(503)
        h.send_header("Retry-After", header)
        h.end_headers()

    spec = _asset(origin.route("/limit", limited, limited))
    with pytest.raises(DownloadError, match="HTTP 503"):
        _online(tmp_path, attempts=2, max_retry_after=0.25, total_timeout=4).fetch(spec)
    elapsed = instants[1] - instants[0]
    assert len(instants) == 2
    assert (0.23 if header.isdecimal() else 0.09) <= elapsed < 1.5


@pytest.mark.parametrize("part", ["headers", "body", "chunked"])
def test_total_timeout_stops_dripping_response_and_allows_reuse(
    origin: Origin, tmp_path: Path, part: str
):
    disconnected = threading.Event()

    def trickle(handler: BaseHTTPRequestHandler) -> None:
        try:
            if part == "headers":
                handler.wfile.write(b"HTTP/1.1 200 OK\r\nX-Slow: ")
            else:
                handler.send_response(200)
                if part == "chunked":
                    handler.send_header("Transfer-Encoding", "chunked")
                else:
                    handler.send_header("Content-Length", str(len(DATA)))
                handler.end_headers()
            for index in range(90):
                value = DATA[index : index + 1] if part != "headers" else b"x"
                if part == "chunked":
                    value = b"1\r\n" + value + b"\r\n"
                handler.wfile.write(value)
                time.sleep(0.05)
        except OSError:
            disconnected.set()

    spec = _asset(origin.route("/slow", trickle))
    cache = _online(tmp_path, attempts=3, timeout=2.5, total_timeout=0.85)
    started = time.monotonic()
    with pytest.raises(DownloadError, match="total timeout"):
        cache.fetch(spec)
    elapsed = time.monotonic() - started
    assert 0.7 <= elapsed < 2.0
    assert origin.requests == [("/slow", None)]
    assert disconnected.wait(1.5)
    assert not cache.path(spec).exists()
    assert not list(cache.root.rglob("stage"))
    if part == "headers":
        expected = None
        origin.route("/slow", DATA)
    else:
        (partial,) = cache.root.rglob("*.part")
        length = partial.stat().st_size
        assert 0 < length < 90 and partial.read_bytes() == DATA[:length]
        expected = f"bytes={length}-"
        origin.route("/slow", _resume)
    assert _online(tmp_path).fetch(spec).read_bytes() == DATA
    assert origin.requests == [("/slow", None), ("/slow", expected)]


def test_retry_after_cannot_exceed_total_budget(origin: Origin, tmp_path: Path):
    def busy(h: BaseHTTPRequestHandler) -> None:
        h.send_response(429)
        h.send_header("Retry-After", "4")
        h.end_headers()

    spec = _asset(origin.route("/backoff", busy))
    started = time.monotonic()
    with pytest.raises(DownloadError, match="total timeout") as exc:
        _online(tmp_path, attempts=5, total_timeout=0.9).fetch(spec)
    assert time.monotonic() - started < 2.0
    assert "429" in str(exc.value) and origin.requests == [("/backoff", None)]


def test_total_includes_every_retry_and_backoff(origin: Origin, tmp_path: Path):
    spec = _asset(origin.route("/busy", 503))
    started = time.monotonic()
    with pytest.raises(DownloadError, match="total timeout"):
        _online(tmp_path, attempts=30, total_timeout=0.95).fetch(spec)
    assert time.monotonic() - started < 2.0
    assert 1 < len(origin.requests) <= 4


@pytest.mark.parametrize("combination", ["mirrors", "files"])
def test_total_budget_is_not_reset_between_transfers(
    origin: Origin, tmp_path: Path, combination: str
):
    def slow(handler: BaseHTTPRequestHandler) -> None:
        time.sleep(0.6)
        try:
            handler.send_response(200 if combination == "files" else 404)
            handler.end_headers()
            handler.wfile.write(DATA)
        except OSError:
            pass

    def second(handler: BaseHTTPRequestHandler) -> None:
        time.sleep(0.65)
        try:
            handler.send_response(200)
            handler.end_headers()
            handler.wfile.write(DATA[::-1] if combination == "files" else DATA)
        except OSError:
            pass

    first, other = origin.route("/start", slow), origin.route("/next", second)
    spec = _asset(first, other)
    if combination == "files":
        spec = _asset(first)
        extra = AssetFile(
            "second.bin", hashlib.sha256(DATA[::-1]).hexdigest(), (other,)
        )
        spec = replace(spec, files=(*spec.files, extra))
    cache = _online(tmp_path, attempts=1, total_timeout=1.05)
    started = time.monotonic()
    with pytest.raises(DownloadError, match="total timeout"):
        cache.fetch(spec)
    assert time.monotonic() - started < 2
    assert origin.requests == [("/start", None), ("/next", None)]
    assert not cache.path(spec).exists()


@pytest.mark.parametrize(
    "name", ["timeout", "total_timeout", "lock_timeout", "max_retry_after"]
)
@pytest.mark.parametrize("value", [0, -1, True, float("inf"), float("nan")])
def test_timeout_values_are_positive_and_finite(name: str, value: float):
    values: dict[str, Any] = {name: value}
    with pytest.raises(ValueError, match=name):
        DownloadPolicy(**values)


def test_corrupt_resume_reports_its_scope_and_discards_prefix(
    origin: Origin, tmp_path: Path
):
    spec = _asset(
        origin.route("/secret?token=not-for-logs", _incomplete, _resume, DATA)
    )
    cache = _online(tmp_path, attempts=1)
    with pytest.raises(DownloadError, match="interrupted"):
        cache.fetch(spec)
    (partial,) = cache.root.rglob("*.part")
    partial.write_bytes(b"!" * 20)
    with pytest.raises(DownloadError, match="after resume") as error:
        cache.fetch(spec)
    assert "expected SHA-256" in str(error.value)
    assert "not-for-logs" not in str(error.value)
    assert not partial.exists() and not cache.path(spec).exists()
    assert cache.fetch(spec).read_bytes() == DATA
    assert [header for _, header in origin.requests] == [None, "bytes=20-", None]


def test_duplicate_mirror_is_not_an_extra_full_retry(origin: Origin, tmp_path: Path):
    bad = origin.route("/wrong", b"wrong")
    cache = _online(tmp_path)
    with pytest.raises(DownloadError, match="expected SHA-256"):
        cache.fetch(_asset(bad, bad))
    assert origin.requests == [("/wrong", None)]


def test_total_timeout_also_limits_a_waiting_reader(origin: Origin, tmp_path: Path):
    import fcntl
    from concurrent.futures import ThreadPoolExecutor

    from mani_skill.asset_manager import CacheBusyError

    spec = _asset(origin.route("/blocked", DATA))
    path = _online(tmp_path).fetch(spec)
    cache = _online(tmp_path, total_timeout=0.25, lock_timeout=4)
    with (
        ThreadPoolExecutor(1) as pool,
        (cache.root / "locks" / path.parent.parent.name).open("rb") as lock,
    ):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        start = time.monotonic()
        with pytest.raises(CacheBusyError, match="timed out"):
            pool.submit(cache.check, spec).result(timeout=1.5)
        assert 0.2 <= time.monotonic() - start < 1.5
    assert cache.check(spec) == path


def test_large_packet_and_independent_multi_file_digests(
    origin: Origin, tmp_path: Path
):
    # Exercise multiple channel packets and two requests in one worker.
    large = DATA * 257 + b"last"
    spec = _asset(origin.route("/one", DATA))
    member = AssetFile(
        "second.bin",
        hashlib.sha256(large).hexdigest(),
        (origin.route("/large", large),),
    )
    spec = replace(spec, files=(*spec.files, member))
    cache = _online(tmp_path)
    entry = cache.fetch(spec)
    assert entry.read_bytes() == DATA
    assert (entry.parent / "second.bin").read_bytes() == large
    assert origin.requests == [("/one", None), ("/large", None)]


def test_retry_longer_than_budget_can_still_use_another_origin(
    origin: Origin, tmp_path: Path
):
    def limited(handler: BaseHTTPRequestHandler) -> None:
        handler.send_response(429)
        handler.send_header("Retry-After", "120")
        handler.end_headers()

    spec = _asset(origin.route("/wait", limited), origin.route("/other", DATA))
    cache = _online(tmp_path, total_timeout=2.0)
    assert cache.fetch(spec).read_bytes() == DATA
    assert origin.requests == [("/wait", None), ("/other", None)]


def test_network_worker_lifetime_and_private_inputs(origin: Origin, tmp_path: Path):
    import subprocess
    from unittest.mock import patch

    start = subprocess.Popen
    workers: list[subprocess.Popen[Any]] = []

    def spawn(*args: Any, **kwargs: Any) -> subprocess.Popen[Any]:
        process: subprocess.Popen[Any] = start(*args, **kwargs)
        workers.append(process)
        return process

    spec = _asset(origin.route("/one?token=private", 503, DATA))
    extra = AssetFile(
        "second.bin", hashlib.sha256(b"b").hexdigest(), (origin.route("/two", b"b"),)
    )
    spec = replace(spec, files=(*spec.files, extra))
    cache = _online(tmp_path)
    with patch.object(subprocess, "Popen", spawn):
        assert cache.fetch(spec).read_bytes() == DATA
        assert cache.fetch(spec) == cache.check(spec)
        (worker,) = workers
        assert worker.returncode == 0
        assert "token=" not in str(worker.args)
        assert str(cache.root) not in str(worker.args)
    assert origin.requests == [("/one?token=private", None)] * 2 + [("/two", None)]


def test_idle_socket_timeout_is_still_retryable(origin: Origin, tmp_path: Path):
    def idle(h: BaseHTTPRequestHandler) -> None:
        h.send_response(200)
        h.send_header("Content-Length", str(len(DATA)))
        h.end_headers()
        h.wfile.write(DATA[:20])
        time.sleep(0.5)

    spec = _asset(origin.route("/idle", idle, _resume))
    cache = _online(tmp_path, attempts=2, timeout=0.15, total_timeout=3)
    assert cache.fetch(spec).read_bytes() == DATA
    assert origin.requests == [("/idle", None), ("/idle", "bytes=20-")]


def test_abrupt_client_exit_releases_workspace_before_http_finishes(
    origin: Origin, tmp_path: Path
):
    import subprocess
    import sys

    from mani_skill.asset_manager import AssetRegistry

    payload = DATA * 64
    reached, release = threading.Event(), threading.Event()

    def interrupted(h: BaseHTTPRequestHandler) -> None:
        h.send_response(200)
        h.send_header("Content-Length", str(len(payload)))
        h.end_headers()
        h.wfile.write(payload[:320_000])
        reached.set()
        assert release.wait(15)

    def resumed(h: BaseHTTPRequestHandler) -> None:
        start = int(h.headers["Range"].removeprefix("bytes=").removesuffix("-"))
        h.send_response(206)
        h.send_header(
            "Content-Range", f"bytes {start}-{len(payload) - 1}/{len(payload)}"
        )
        h.end_headers()
        h.wfile.write(payload[start:])

    url = origin.route("/exit", interrupted, resumed)
    spec = replace(
        _asset(url),
        files=(AssetFile("payload.bin", hashlib.sha256(payload).hexdigest(), (url,)),),
    )
    cache = _online(tmp_path, lock_timeout=0.5, attempts=1)
    code = """
import os, sys
from pathlib import Path
from mani_skill.asset_manager import AssetCache, AssetRegistry, DownloadPolicy
from mani_skill.asset_manager._http import HTTPClient
spec = AssetRegistry.loads(sys.stdin.read()).list()[0]
original = HTTPClient._read
received = 0
def abrupt(self, channel):
    global received
    packet = original(self, channel)
    if packet.startswith(b"D"):
        received += len(packet) - 1
        if received >= 220000:
            os._exit(33)
    return packet
HTTPClient._read = abrupt
AssetCache(Path(sys.argv[1]), offline=False, policy=DownloadPolicy(total_timeout=6)).fetch(spec)
"""
    try:
        client = subprocess.run(
            [sys.executable, "-B", "-c", code, str(cache.root)],
            input=AssetRegistry([spec]).dumps(),
            text=True,
            timeout=12,
            check=False,
        )
        assert client.returncode == 33 and reached.is_set()
        (part,) = cache.root.rglob("*.part")
        prefix = part.read_bytes()
        assert 0 < len(prefix) < 220_000 and payload.startswith(prefix)
        assert not cache.path(spec).exists()
        assert cache.fetch(spec).read_bytes() == payload
        assert origin.requests == [("/exit", None), ("/exit", f"bytes={len(prefix)}-")]
        assert not list((cache.root / "work").iterdir())
    finally:
        release.set()
