"""Explicit reads made by a consumer, scoped to one successful callback."""

from __future__ import annotations

import hashlib
from pathlib import Path

from ._io import require_file, safe_path
from .errors import IntegrityError, ResourceError
from .manager import ResolvedAsset
from .resources import Resource, ResourceGraph


class AssetReader:
    """Read a resource by its logical path and verify the bytes actually returned.

    Constructed by AssetRecorder.read. Keeping this object after the callback
    does not extend its lease. Files opened outside this API have no receipt here.
    """

    def __init__(self, asset: ResolvedAsset, graph: ResourceGraph) -> None:
        self.asset = asset
        self.graph = graph
        self._expected = {item.path: item for item in graph.files}
        self._receipts: dict[str, str] = {}
        self._closed = False

    def resource(self, path: str | None = None) -> Resource:
        """Inspect a logical file under the active lease without claiming a read."""
        if self._closed:
            raise ResourceError("asset reader is no longer active")
        name = self.graph.entrypoint if path is None else safe_path(path)
        if name not in self._expected:
            raise ResourceError(f"{self.graph.asset}: untracked path {name}")
        return self._expected[name]

    def read_bytes(self, path: str | None = None) -> bytes:
        """Read the entry by default. The name must occur in the scanned graph."""
        item = self.resource(path)
        name = item.path
        root = self.asset.root
        try:
            data = require_file(root, root / Path(name)).read_bytes()
        except OSError as exc:
            raise ResourceError(f"{self.graph.asset} {name}: {exc}") from exc
        actual = hashlib.sha256(data).hexdigest()
        if actual != item.sha256:
            raise IntegrityError(
                f"{self.graph.asset} {name}: read SHA-256 {actual}, "
                f"expected {item.sha256}"
            )
        self._receipts[name] = actual
        return data

    def finish(self) -> dict[str, str]:
        """Invalidate the reader and detach its receipts."""
        self._closed = True
        return self._receipts.copy()
