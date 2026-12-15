"""Verified, process-safe asset trees on Linux filesystems with flock and rename."""

from __future__ import annotations

import fcntl
import json
import os
import shutil
import stat
import time
from collections.abc import Generator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any

from mani_skill import ASSET_DIR

from ._download import DownloadPolicy, copy_stream, materialize
from ._http import remaining
from ._io import digest, private_opener, read_json, sha256_file
from .errors import (
    CacheBusyError,
    CatalogError,
    DownloadError,
    IntegrityError,
    OfflineError,
    ResourceError,
    VersionError,
)
from .model import AssetSpec, public_url
from .registry import verify_files


def _offline() -> bool:
    value = os.getenv("MS_ASSET_OFFLINE", "0").lower()
    if value not in {"0", "1", "true", "false", "yes", "no"}:
        raise ValueError("set MS_ASSET_OFFLINE to 1 or 0")
    return value in {"1", "true", "yes"}


def _directory(path: Path) -> Path:
    if path.is_symlink():
        raise IntegrityError(f"refusing cache directory symlink {path}")
    path.mkdir(mode=0o700, exist_ok=True)
    return path


def _discard(path: Path) -> None:
    if path.is_symlink() or not path.is_dir():
        path.unlink(missing_ok=True)
    else:
        shutil.rmtree(path)


def _sync_dir(path: Path) -> None:
    fd = os.open(path, os.O_DIRECTORY | os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _receipt(spec: AssetSpec) -> dict[str, Any]:
    urls = (
        spec.archive.urls
        if spec.archive
        else tuple(u for f in spec.files for u in f.urls)
    )
    return {
        "schema": "maniskill.asset-cache/v1",
        "id": spec.id,
        "version": spec.version,
        "entrypoint": spec.entrypoint,
        "tree_sha256": spec.tree_sha256,
        "archive_sha256": spec.archive.sha256 if spec.archive else None,
        "package_dir": spec.package_dir,
        "srdf": spec.srdf,
        "dependencies": [str(dep) for dep in spec.dependencies],
        "source": public_url(spec.source) if spec.source else None,
        "revision": spec.revision,
        "locations": [public_url(url) for url in urls],
        "license": spec.license,
        "redistribution": spec.redistribution,
    }


def _check_tree(spec: AssetSpec, tree: Path) -> Path:
    if tree.is_symlink() or not tree.is_dir():
        raise IntegrityError(f"invalid cache directory {tree}")
    receipt = tree / "receipt.json"
    root = tree / "files"
    if (
        receipt.is_symlink()
        or not receipt.is_file()
        or root.is_symlink()
        or not root.is_dir()
    ):
        raise IntegrityError(f"invalid receipt or files directory in {tree}")
    try:
        recorded = read_json(receipt)
    except CatalogError as exc:
        raise IntegrityError(f"bad cache receipt: {exc}") from exc
    checksum = recorded.pop("receipt_sha256", None)
    if checksum != digest(recorded):
        raise IntegrityError(f"corrupt receipt for {spec.ref}")
    expected = _receipt(spec)
    if recorded.get("schema") != expected["schema"]:
        raise IntegrityError(f"unsupported cache receipt schema for {spec.ref}")
    # Changing mirrors is harmless. Resolution parameters and provenance are
    # part of the selection, even when every downloaded byte still matches.
    for key in (
        "id",
        "version",
        "tree_sha256",
        "entrypoint",
        "archive_sha256",
        "package_dir",
        "srdf",
        "dependencies",
        "revision",
        "source",
        "license",
        "redistribution",
    ):
        if expected[key] != recorded.get(key, [] if key == "dependencies" else None):
            raise VersionError(
                f"{spec.ref}: cached {key} is {recorded.get(key)!r}, expected {expected[key]!r}. "
                "Select a new version or explicitly evict the old entry."
            )
    # Reject extra files too. An undeclared adjacent SRDF could change collisions.
    declared = {file.path for file in spec.files}
    for parent, dirs, files in os.walk(root, onerror=_walk_error):
        for name in dirs + files:
            path = Path(parent) / name
            if path.is_symlink():
                raise IntegrityError(f"symlink in cached tree: {path}")
        for name in files:
            path = Path(parent) / name
            if path.relative_to(root).as_posix() not in declared:
                raise IntegrityError(f"undeclared file in cached tree: {path}")
    try:
        verify_files(spec, root)
    except ResourceError as exc:
        raise IntegrityError(f"{spec.ref}: {exc}") from exc
    return root


def _walk_error(error: OSError) -> None:
    raise IntegrityError(f"cannot enumerate cached files: {error}") from error


class _Budget:
    """Charge all contended acquisitions for one operation to a single allowance."""

    def __init__(self, policy: DownloadPolicy) -> None:
        self.remaining = policy.lock_timeout
        self.deadline = time.monotonic() + policy.total_timeout

    def acquire(
        self, fd: int, mode: int, spec: AssetSpec, *, wait: bool, workspace: bool
    ) -> None:
        label = "workspace" if workspace else "published tree"
        started = time.monotonic()
        until = min(started + self.remaining, self.deadline)
        interval = 0.005
        while True:
            try:
                fcntl.flock(fd, mode | fcntl.LOCK_NB)
                self.remaining -= time.monotonic() - started
                return
            except BlockingIOError as exc:
                if not wait:
                    raise CacheBusyError(f"{spec.ref}: {label} in use") from exc
            left = until - time.monotonic()
            if left > 0:
                time.sleep(min(interval, left))
                interval = min(interval * 2, 0.05)
            if time.monotonic() >= until:
                raise CacheBusyError(f"{spec.ref}: timed out waiting for {label} lock")


class AssetCache:
    """Cache immutable remote IDs and versions. Construction performs no downloads.

    A lease protects a verified tree from eviction through this API until the
    caller finishes reading. Readers share a tree lock. Producers and eviction
    serialize access to the workspace separately from the published tree.
    """

    def __init__(
        self,
        root: Path | None = None,
        *,
        offline: bool | None = None,
        policy: DownloadPolicy | None = None,
    ) -> None:
        if root is None:
            root = Path(
                os.getenv("MS_ASSET_CACHE", ASSET_DIR.parent / "cache" / "assets-v1")
            )
        self.root = Path(root).expanduser().resolve()
        self.offline = _offline() if offline is None else offline
        self.policy = policy or DownloadPolicy()

    @staticmethod
    def _key(spec: AssetSpec) -> str:
        if spec.origin != "remote":
            raise CatalogError(f"only remote assets use the cache: {spec.ref}")
        return digest(str(spec.ref))

    def path(self, spec: AssetSpec) -> Path:
        """Expected entry path, for inspection only. Does not validate or create it."""
        return self.root / "trees" / self._key(spec) / "files" / spec.entrypoint

    @contextmanager
    def _lock(
        self,
        spec: AssetSpec,
        budget: _Budget,
        *,
        write: bool,
        workspace: bool = False,
        readonly: bool = False,
        wait: bool = True,
    ) -> Generator[Path, None, None]:
        key = self._key(spec)
        try:
            # Both locks live outside the replaceable directories. Keep the R2
            # tree lock name so a populated read-only cache needs no migration.
            lock = self.root / "locks" / (key + ".work" if workspace else key)
            trees = self.root / "trees"
            flags = os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK
            if readonly:
                if lock.parent.is_symlink() or trees.is_symlink():
                    raise IntegrityError(f"invalid cache directory under {self.root}")
            else:
                self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
                _directory(lock.parent)
                _directory(trees)
                flags |= os.O_CREAT
            try:
                fd = os.open(lock, flags | (os.O_RDWR if write else os.O_RDONLY), 0o600)
            except FileNotFoundError as exc:
                raise OfflineError(
                    f"{spec.ref} has no cached lock in {self.root}. Fetch it once online with "
                    f"python -m mani_skill.asset_manager --catalog CATALOG fetch {spec.ref}"
                ) from exc
            try:
                if not stat.S_ISREG(os.fstat(fd).st_mode):
                    raise IntegrityError(f"bad lock file {lock}")
                mode = fcntl.LOCK_EX if write else fcntl.LOCK_SH
                budget.acquire(fd, mode, spec, wait=wait, workspace=workspace)
            except BaseException:
                os.close(fd)
                raise
        except OSError as exc:
            raise ResourceError(f"cannot lock cache {self.root}: {exc}") from exc
        try:
            yield trees / key
        finally:
            os.close(fd)

    @contextmanager
    def lease(self, spec: AssetSpec) -> Generator[Path, None, None]:
        """Yield a verified root. A missing or corrupt tree is fetched only online."""
        budget = _Budget(self.policy)
        with ExitStack() as reader:

            def probe() -> Path | None:
                tree = reader.enter_context(
                    self._lock(spec, budget, write=False, readonly=self.offline)
                )
                if tree.exists() or tree.is_symlink():
                    try:
                        return _check_tree(spec, tree)
                    except IntegrityError:
                        if self.offline:
                            raise
                elif self.offline:
                    raise OfflineError(
                        f"{spec.ref} is absent from {self.root}. Fetch it once online with "
                        f"python -m mani_skill.asset_manager --catalog CATALOG fetch {spec.ref}"
                    )
                # Never queue for a writer while holding a tree lease.
                reader.close()
                return None

            ready = probe()
            if ready is None:
                with self._lock(spec, budget, write=True, workspace=True):
                    # A previous producer might have published while we waited.
                    ready = probe()
                    if ready is None:
                        self._install(spec, budget)
                        # Take the shared lease before letting an evictor through.
                        tree = reader.enter_context(
                            self._lock(spec, budget, write=False)
                        )
                        ready = _check_tree(spec, tree)
            yield ready

    def seed(self, spec: AssetSpec, archive: Path) -> Path:
        """Import a local ZIP against its catalog pins, even when offline."""
        key = self._key(spec)
        if spec.archive is None:
            raise CatalogError(f"{spec.ref} has no ZIP source")
        if not Path(archive).is_file():
            raise ResourceError(f"expected a local ZIP file: {archive}")
        budget = _Budget(self.policy)
        with self._lock(spec, budget, write=True, workspace=True):
            # A killed seed may leave a full private ZIP. Keep it under the
            # locked key so retry and exact-version eviction can reclaim it.
            work = _directory(_directory(self.root / "work") / key)
            private = work / "seed.zip"
            try:
                supplied = Path(os.path.abspath(archive))
                if supplied.is_relative_to(work) or supplied.resolve().is_relative_to(
                    work
                ):
                    raise ResourceError(
                        "supply a seed outside its disposable cache workspace"
                    )
                _discard(private)
                try:
                    with Path(archive).open("rb") as stream:
                        copy_stream(
                            stream,
                            private,
                            limit=self.policy.max_asset_bytes,
                            deadline=budget.deadline,
                        )
                    actual = sha256_file(private)
                    remaining(budget.deadline)
                    if actual != spec.archive.sha256:
                        raise IntegrityError(
                            f"{spec.ref}: expected ZIP SHA-256 {spec.archive.sha256}, got {actual}"
                        )
                    with self._lock(spec, budget, write=False) as tree:
                        try:
                            _check_tree(spec, tree)
                        except IntegrityError:
                            pass
                        else:
                            return self.path(spec)
                    self._install(spec, budget, seed=private)
                finally:
                    private.unlink(missing_ok=True)
                    if work.is_dir() and not any(work.iterdir()):
                        work.rmdir()
            except OSError as exc:
                raise ResourceError(f"cannot seed {spec.ref}: {exc}") from exc
            return self.path(spec)

    def _install(
        self, spec: AssetSpec, budget: _Budget, *, seed: Path | None = None
    ) -> None:
        """Prepare under the workspace lock. Only the rename needs tree exclusion."""
        try:
            work = _directory(_directory(self.root / "work") / self._key(spec))
            partials = _directory(work / "downloads")
            stage = work / "stage"
            _discard(stage)
            files = _directory(_directory(stage) / "files")
            try:
                materialize(
                    spec,
                    partials,
                    files,
                    self.policy,
                    seed=seed,
                    deadline=budget.deadline,
                )
                remaining(budget.deadline)
                record = _receipt(spec)
                record["receipt_sha256"] = digest(record)
                with open(
                    stage / "receipt.json", "x", encoding="utf-8", opener=private_opener
                ) as out:
                    json.dump(record, out, sort_keys=True, indent=2)
                    out.flush()
                    os.fsync(out.fileno())
                _check_tree(spec, stage)
                for directory, _, _ in os.walk(
                    stage, topdown=False, onerror=_walk_error
                ):
                    remaining(budget.deadline)
                    _sync_dir(Path(directory))
                rejected = work / "rejected"
                _discard(rejected)
                with self._lock(spec, budget, write=True) as tree:
                    remaining(budget.deadline)
                    replacing = tree.exists() or tree.is_symlink()
                    if replacing:
                        os.replace(tree, rejected)
                    try:
                        os.replace(stage, tree)
                    except OSError:
                        if replacing:
                            os.replace(rejected, tree)
                            _sync_dir(tree.parent)
                        raise
                    _sync_dir(tree.parent)
            finally:
                _discard(stage)
            _discard(work)
        except (OSError, DownloadError) as exc:
            raise DownloadError(f"{spec.ref}: {exc}") from exc

    def fetch(self, spec: AssetSpec) -> Path:
        """Return the verified entry point. Use a lease for concurrent eviction."""
        with self.lease(spec) as root:
            return root / spec.entrypoint

    def check(self, spec: AssetSpec) -> Path:
        """Verify a cache entry without downloading or repairing it."""
        with self._lock(spec, _Budget(self.policy), write=False, readonly=True) as tree:
            if not tree.exists() and not tree.is_symlink():
                raise OfflineError(f"{spec.ref} is absent from {self.root}")
            return _check_tree(spec, tree) / spec.entrypoint

    def evict(self, spec: AssetSpec, *, wait: bool = True) -> bool:
        """Remove one version. wait=False fails on a busy workspace or tree."""
        key = self._key(spec)
        budget = _Budget(self.policy)
        with self._lock(spec, budget, write=True, workspace=True, wait=wait):
            root = _directory(self.root / "work")
            work, removed = root / key, root / (key + ".evicted")
            _discard(removed)
            with self._lock(spec, budget, write=True, wait=wait) as tree:
                present = tree.exists() or tree.is_symlink()
                if present:
                    os.replace(tree, removed)
                    _sync_dir(tree.parent)
            present = present or work.exists() or work.is_symlink()
            _discard(removed)
            _discard(work)
            return present
