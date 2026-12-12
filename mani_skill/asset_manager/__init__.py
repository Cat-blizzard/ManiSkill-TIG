"""Explicit, backend-independent access to ManiSkill model and scene assets."""

from ._io import sha256_file, tree_digest
from .errors import (
    AssetError,
    CatalogError,
    DownloadError,
    IntegrityError,
    MissingResourceError,
    OfflineError,
    ResourceError,
    UnknownAssetError,
    VersionError,
)
from .model import AssetFile, AssetRef, AssetSpec, ZipSource
from .registry import CATALOG_SCHEMA, AssetRegistry

__all__ = [
    "CATALOG_SCHEMA",
    "AssetError",
    "AssetFile",
    "AssetRef",
    "AssetRegistry",
    "AssetSpec",
    "CatalogError",
    "DownloadError",
    "IntegrityError",
    "MissingResourceError",
    "OfflineError",
    "ResourceError",
    "UnknownAssetError",
    "VersionError",
    "ZipSource",
    "sha256_file",
    "tree_digest",
]
