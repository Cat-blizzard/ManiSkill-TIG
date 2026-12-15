"""Opt-in Trimesh buffer observation for an isolated Python QA process.

Only Trimesh's loader module gets a temporary local open binding. The process
builtin, Core loaders and the installed package files stay untouched. Hash the
bytes its binary streams return. Do not read a single extra model byte here.
"""

from __future__ import annotations

import builtins
import hashlib
import importlib
import io
import os
import threading
from collections import Counter
from collections.abc import Callable, Generator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any

from mani_skill.asset_manager import IntegrityError, StreamReceipt

_LOCK = threading.Lock()


class TrimeshReads:
    """One synchronous observation window in the dedicated capture child."""

    @contextmanager
    def __call__(
        self, paths: tuple[Path, ...]
    ) -> Generator[dict[Path, int | StreamReceipt], None, None]:
        if not _LOCK.acquire(blocking=False):
            raise RuntimeError("concurrent Trimesh observations are ambiguous")
        with ExitStack() as cleanup:
            cleanup.callback(_LOCK.release)
            loader = importlib.import_module("trimesh.exchange.load")
            if "open" in vars(loader):
                raise RuntimeError("Trimesh already has a custom opener")
            owner = threading.get_ident()
            known = set(paths)
            totals: Counter[Path] = Counter()
            complete: Counter[Path] = Counter()
            hashes: dict[Path, str] = {}
            conflicts: set[Path] = set()
            result: dict[Path, int | StreamReceipt] = {}
            opener: Callable[..., Any] = builtins.open

            def observed_open(*args: Any, **kwargs: Any) -> Any:
                stream = opener(*args, **kwargs)
                if (
                    threading.get_ident() != owner
                    or type(stream) is not io.BufferedReader
                    or not isinstance(stream.name, str)
                ):
                    return stream
                path = Path(stream.name).resolve()
                if path not in known:
                    return stream
                info = os.fstat(stream.fileno())
                if not os.path.samestat(info, path.stat()):
                    stream.close()
                    raise IntegrityError("Trimesh opened a different file")
                original = stream.read
                hasher = hashlib.sha256()
                offset = 0

                def read(*a: Any, **kw: Any) -> bytes:
                    nonlocal offset
                    start = stream.tell()
                    data = original(*a, **kw)
                    if not data or threading.get_ident() != owner:
                        return data
                    totals[path] += len(data)
                    # No stitching handles, overlaps, holes or unrelated reads.
                    # A seek to the end and back without reading is harmless.
                    if offset != start or stream.tell() != start + len(data):
                        offset = -1
                    else:
                        hasher.update(data)
                        offset += len(data)
                        if offset == info.st_size:
                            actual = hasher.hexdigest()
                            if hashes.setdefault(path, actual) != actual:
                                conflicts.add(path)
                            complete[path] += 1
                    return data

                stream.read = read
                cleanup.callback(delattr, stream, "read")
                return stream

            vars(loader)["open"] = observed_open
            cleanup.callback(delattr, loader, "open")
            yield result
            if conflicts:
                names = sorted(path.name for path in conflicts)
                raise IntegrityError(f"conflicting stream digests for {names}")
            for path, count in totals.items():
                result[path] = (
                    StreamReceipt(count, hashes[path], complete[path])
                    if complete[path]
                    else count
                )
