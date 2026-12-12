"""Inspect a self-contained USDZ as a single pinned file, without extraction."""

from __future__ import annotations

import importlib
import posixpath
import stat
from pathlib import Path
from zipfile import ZIP_STORED, BadZipFile, ZipFile

from ._descriptions import local_name
from ._formats import USD_LAYERS, usd
from ._io import safe_path
from .errors import MissingResourceError, ResourceError


def _index(path: Path) -> list[str]:
    """Check the ZIP directory and the local headers used by OpenUSD agree."""
    if "[" in str(path) or "]" in str(path):
        raise ResourceError(f"ambiguous USDZ package path {path}")
    try:
        # In usd-core 25.5 these classes live in Usd. In 26.8 they live in Sdf.
        api = importlib.import_module("pxr.Sdf")
        if not hasattr(api, "ZipFile"):
            api = importlib.import_module("pxr.Usd")
    except ImportError as exc:
        raise ResourceError(
            "USDZ inspection needs the optional mani-skill[usd] extra"
        ) from exc
    try:
        with ZipFile(path) as archive:
            names = archive.namelist()
            if not names or Path(names[0]).suffix.lower() not in USD_LAYERS:
                raise ResourceError("USDZ requires a USD layer as the first file")
            if len(set(names)) != len(names):
                raise ResourceError("duplicate paths in USDZ")
            for entry in archive.infolist():
                name = safe_path(entry.orig_filename)
                if (
                    "[" in name
                    or "]" in name
                    or name.lower().endswith(".usdz")
                    or stat.S_ISLNK(entry.external_attr >> 16)
                    or entry.compress_type != ZIP_STORED
                    or entry.flag_bits & 1
                    or entry.compress_size != entry.file_size
                ):
                    raise ResourceError(f"unsupported USDZ member {name!r}")
            native = api.ZipFile.Open(str(path))
            if not native or native.GetFileNames() != names:
                raise ResourceError("OpenUSD and ZIP disagree on the USDZ directory")
            for entry in archive.infolist():
                info = native.GetFileInfo(entry.filename)
                if (
                    info.dataOffset % 64
                    or info.size != entry.file_size
                    or info.crc != entry.CRC
                    or info.encrypted
                    or info.compressionMethod
                ):
                    raise ResourceError(
                        f"invalid or misaligned USDZ member {entry.filename!r}"
                    )
            if bad := archive.testzip():
                raise ResourceError(f"bad CRC in USDZ member {bad!r}")
            return names
    except (BadZipFile, RuntimeError, NotImplementedError) as exc:
        raise ResourceError(f"invalid USDZ package {path}: {exc}") from exc


def validate_usdz(path: Path) -> None:
    """Resolve reachable layers using the package search rules, with no external fallback."""
    names = _index(path)
    members = set(names)
    default = names[0]
    pending = [default]
    visited: set[str] = set()
    while pending:
        owner = pending.pop()
        if owner in visited:
            continue
        visited.add(owner)
        for link in usd(Path(f"{path}[{owner}]")):
            name = local_name(link.path)
            anchors = [owner]
            if not name.startswith(("./", "../")):
                anchors.append(default)
            for anchor in anchors:
                target = posixpath.normpath(
                    posixpath.join(posixpath.dirname(anchor), name)
                )
                if target.startswith(("/", "../")) or target == "..":
                    raise ResourceError(f"{owner}: {name!r} escapes USDZ package")
                if target in members:
                    if Path(target).suffix.lower() in USD_LAYERS:
                        pending.append(target)
                    break
            else:
                raise MissingResourceError(
                    f"{path}[{owner}] requires {link.role} {name!r} inside the USDZ package"
                )
