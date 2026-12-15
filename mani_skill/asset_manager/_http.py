"""Deadline-bounded HTTP for Linux. Only the caller can write cache files.

urllib's timeout limits idle socket operations. DNS, redirects, response headers
and chunk framing can all block longer. Run urllib in one disposable interpreter
per online installation, reused across files and retries. A local packet socket
preserves message boundaries. Only JSON control messages and raw data packets
cross it. The child receives no cache path, lock or writable file descriptor.
"""

from __future__ import annotations

import http.client
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from ._io import private_opener
from .errors import DownloadError, IntegrityError

_RANGE = re.compile(r"bytes ([0-9]{1,20})-([0-9]{1,20})/([0-9]{1,20})")
_PACKET = 64 * 1024
_BOOT = (
    "import sys; sys.path.insert(0, sys.argv[1]); "
    "from mani_skill.asset_manager._http import serve; serve(float(sys.argv[2]))"
)


class HTTPStatus(DownloadError):
    def __init__(self, code: int, retry_after: str | None):
        super().__init__(f"HTTP {code}")
        self.code = code
        self.retry_after = retry_after


def remaining(deadline: float) -> float:
    seconds = deadline - time.monotonic()
    if seconds <= 0:
        raise DownloadError("asset acquisition exceeded total timeout")
    return seconds


class SafeRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        target = urlsplit(newurl)
        if (
            target.scheme not in ("http", "https")
            or target.username is not None
            or (req.type == "https" and target.scheme != "https")
        ):
            raise DownloadError("disallowed download redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _send(channel: socket.socket, *fields: object) -> None:
    packet = json.dumps(fields).encode()
    if len(packet) > _PACKET:
        raise DownloadError("HTTP request metadata too large")
    channel.sendall(packet)


def _stream(
    channel: socket.socket, url: str, offset: int, timeout: float, limit: int
) -> None:
    headers = {"Accept-Encoding": "identity", "User-Agent": "ManiSkill-AssetManager/1"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    request = urllib.request.Request(url, headers=headers)
    opener = urllib.request.build_opener(SafeRedirect)
    with opener.open(request, timeout=timeout) as response:
        size = response.headers.get("Content-Length")
        if size is not None and not re.fullmatch(r"[0-9]{1,20}", size):
            raise DownloadError("invalid Content-Length")
        expected = int(size) if size is not None else None
        if response.headers.get("Content-Encoding", "identity").lower() != "identity":
            raise DownloadError("unexpected encoded response")
        if response.status == 206:
            match = _RANGE.fullmatch(response.headers.get("Content-Range", ""))
            if not match or not offset:
                raise IntegrityError("unexpected or invalid Content-Range")
            start, end, total = map(int, match.groups())
            if (
                start != offset
                or end < start
                or end + 1 != total
                or (expected is not None and expected != total - offset)
            ):
                raise IntegrityError(f"inconsistent Content-Range for offset {offset}")
            expected = total - offset
        elif response.status == 200:
            offset = 0
        else:
            raise DownloadError(f"unexpected HTTP status {response.status}")
        if expected is not None and offset + expected > limit:
            raise DownloadError(f"download exceeds {limit} byte limit")
        _send(channel, "start", offset)
        count = 0
        # read1 forwards even slow, short replies for a subsequent Range attempt.
        while chunk := response.read1(_PACKET - 1):
            count += len(chunk)
            if offset + count > limit:
                raise DownloadError(f"transfer exceeds {limit} byte limit")
            channel.sendmsg([b"D", chunk])
        if expected is not None and count != expected:
            raise DownloadError(
                f"interrupted transfer: expected {expected} bytes, received {count}"
            )
        _send(channel, "done", count)


def serve(deadline: float) -> None:
    """Child entry point. Never put URLs in argv, diagnostics or tracebacks."""
    # Bound a stranded worker even if its parent exits mid-header. This
    # interpreter owns the timer. The caller never changes signal handlers.
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    signal.setitimer(signal.ITIMER_REAL, max(0.1, deadline - time.monotonic() + 1.0))
    with socket.socket(fileno=0) as channel:
        while request := channel.recv(_PACKET):
            try:
                _stream(channel, *json.loads(request))
            except urllib.error.HTTPError as exc:
                exc.close()
                _send(
                    channel, "http", exc.code, exc.headers.get("Retry-After", "")[:128]
                )
            except IntegrityError as exc:
                _send(channel, "range", str(exc))
            except DownloadError as exc:
                _send(channel, "error", str(exc))
            except (OSError, http.client.HTTPException, ValueError) as exc:
                _send(channel, "error", type(exc).__name__)


class HTTPClient(AbstractContextManager["HTTPClient"]):
    """Start lazily. Closing the client also interrupts unfinished network I/O."""

    def __init__(self, deadline: float) -> None:
        self.deadline = deadline
        self._process: subprocess.Popen[bytes] | None = None
        self._socket: socket.socket | None = None

    def __exit__(self, *args: object) -> None:
        self._close()

    def _close(self) -> None:
        if self._socket is not None:
            self._socket.close()
            self._socket = None
        if self._process is not None:
            # An idle worker sees EOF and exits normally. Do not add a grace
            # period after the deadline when a network operation is stuck.
            grace = min(0.5, max(0.0, self.deadline - time.monotonic()))
            try:
                self._process.wait(timeout=grace)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()
            self._process = None

    def _connect(self) -> socket.socket:
        if self._socket is None:
            local, remote = socket.socketpair(type=socket.SOCK_SEQPACKET)
            self._socket = local
            with remote:
                self._process = subprocess.Popen(
                    [
                        sys.executable,
                        "-I",
                        "-B",
                        "-S",
                        "-c",
                        _BOOT,
                        str(Path(__file__).resolve().parents[2]),
                        str(self.deadline),
                    ],
                    stdin=remote.fileno(),
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    close_fds=True,
                )
        return self._socket

    def _read(self, channel: socket.socket) -> bytes:
        channel.settimeout(remaining(self.deadline))
        packet = channel.recv(_PACKET)
        if not packet:
            raise ConnectionError("HTTP worker exited unexpectedly")
        if packet.startswith(b"D"):
            return packet
        kind, value, *args = json.loads(packet)
        if kind == "http":
            raise HTTPStatus(value, args[0])
        if kind == "range":
            raise IntegrityError(value)
        if kind == "error":
            raise DownloadError(value)
        return packet

    def receive(
        self, url: str, path: Path, offset: int, timeout: float, limit: int
    ) -> bool:
        """Return True only when HTTP 206 actually extended the existing prefix."""
        try:
            channel = self._connect()
            channel.settimeout(remaining(self.deadline))
            _send(channel, url, offset, timeout, limit)
            kind, start = json.loads(self._read(channel))
            if kind != "start" or start not in (0, offset):
                raise ConnectionError("invalid HTTP transfer start")
            written = 0
            with open(path, "ab" if start else "wb", opener=private_opener) as target:
                # Tighten legacy partials opened for an online retry.
                if os.fstat(target.fileno()).st_mode & 0o077:
                    os.fchmod(target.fileno(), 0o600)
                while (packet := self._read(channel)).startswith(b"D"):
                    written += len(packet) - 1
                    if start + written > limit:
                        raise DownloadError(f"transfer exceeds {limit} byte limit")
                    target.write(memoryview(packet)[1:])
                if json.loads(packet) != ["done", written]:
                    raise ConnectionError("invalid HTTP transfer end")
                target.flush()
                os.fsync(target.fileno())
            return bool(start)
        except OSError:
            # A local write error can leave unconsumed packets. Never pass them
            # to a different request.
            self._close()
            remaining(self.deadline)
            raise
