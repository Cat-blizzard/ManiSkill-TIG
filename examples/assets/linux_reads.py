"""Optional Linux QA observer for one explicitly launched Python experiment.

Only positive completed reads on known paths between paired markers count.
The temporary trace has no buffer contents. Never attach to an existing PID.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from collections import Counter
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path

_LOG = "_MS4_ASSET_QA_READ_LOG"
_START = re.compile(rb"^(\d+)\s+(read|pread64|readv|preadv|preadv2)\(\d+<([^>]+)>,")
_RESUME = re.compile(rb"^(\d+)\s+<\.\.\. (read|pread64|readv|preadv|preadv2) resumed>")
_RESULT = re.compile(rb"\s+=\s+(\d+)$")
_MAX_WINDOW = 64 << 20


def trace_python(
    args: Sequence[str],
    *,
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> int:
    """Run one child under strace, returning its status. args omit the interpreter."""
    tool = shutil.which("strace")
    if not tool:
        raise RuntimeError(
            "optional --trace-reads needs strace and permission to trace a child"
        )
    with tempfile.TemporaryDirectory(prefix="ms4-reads-") as folder:
        log = Path(folder).resolve() / "syscalls"
        result = subprocess.run(
            [
                tool,
                "-f",
                "-qq",
                "-y",
                "-s",
                "0",
                "-e",
                "trace=read,readv,pread64,preadv,preadv2,write",
                "-o",
                str(log),
                sys.executable,
                *args,
            ],
            env={**(os.environ if env is None else env), _LOG: str(log)},
            cwd=cwd,
            check=False,
        )
        return result.returncode


def _rows(
    raw: bytes, paths: tuple[Path, ...], start: Path, stop: Path
) -> Counter[Path]:
    known = {os.fsencode(p): p for p in paths}
    markers = [b"<" + os.fsencode(p) + b">," for p in (start, stop)]
    counts: Counter[Path] = Counter()
    pending: dict[tuple[bytes, bytes], bytes] = {}
    active = False
    for line in raw.splitlines():
        if b"write(" in line and markers[int(active)] in line and line.endswith(b"= 1"):
            if active:
                return counts
            active = True
            continue
        if not active:
            continue
        if match := _START.match(line):
            pid, call, name = match.groups()
            if line.endswith(b"<unfinished ...>"):
                pending[pid, call] = name
                continue
        elif resumed := _RESUME.match(line):
            name = pending.pop((resumed[1], resumed[2]), b"")
        else:
            continue
        result = _RESULT.search(line)
        if name in known and result and (n := int(result[1])) > 0:
            counts[known[name]] += n
    raise RuntimeError("incomplete strace window, read evidence is unavailable")


class LinuxReads:
    """A single-flight observer for calls in a process launched by trace_python."""

    def __init__(self) -> None:
        log = os.environ.get(_LOG)
        if not log:
            raise RuntimeError("start this experiment with trace_python")
        self.log = Path(log)
        self._lock = threading.Lock()

    @contextmanager
    def __call__(self, paths: tuple[Path, ...]) -> Generator[Counter[Path], None, None]:
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("concurrent observation windows are ambiguous")
        try:
            counts: Counter[Path] = Counter()
            with (
                tempfile.NamedTemporaryFile(dir=self.log.parent, buffering=0) as start,
                tempfile.NamedTemporaryFile(dir=self.log.parent, buffering=0) as stop,
                self.log.open("rb", buffering=0) as trace,
            ):
                offset = os.fstat(trace.fileno()).st_size
                start.write(b"1")
                yield counts
                stop.write(b"1")
                # This read itself produces a trace line. Bound the read strictly
                # to a previously observed size. Never follow a live trace to EOF.
                size = os.fstat(trace.fileno()).st_size - offset
                if not 0 < size <= _MAX_WINDOW:
                    raise RuntimeError(
                        f"invalid or oversized strace window ({size} bytes)"
                    )
                raw = os.pread(trace.fileno(), size, offset)
                counts.update(_rows(raw, paths, Path(start.name), Path(stop.name)))
        finally:
            self._lock.release()
