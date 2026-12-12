"""Explicit, backend-independent access to ManiSkill model and scene assets."""

from ._download import DownloadPolicy
from ._formats import ResourceLink
from ._io import sha256_file, tree_digest
from .cache import AssetCache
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
from .integration import BackendCheck, ParsedModel, check_backend, parse_model
from .manager import AssetManager, ResolvedAsset
from .model import AssetFile, AssetRef, AssetSpec, ZipSource
from .registry import CATALOG_SCHEMA, AssetRegistry
from .resources import Reference, Resource, ResourceGraph, ResourceScanner

__all__ = [
    "BackendCheck",
    "ParsedModel",
    "check_backend",
    "parse_model",
    "Reference",
    "Resource",
    "ResourceGraph",
    "ResourceLink",
    "ResourceScanner",
    "AssetCache",
    "AssetManager",
    "DownloadPolicy",
    "ResolvedAsset",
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
