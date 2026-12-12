"""Explicit, backend-independent access to ManiSkill model and scene assets."""

from ._download import DownloadPolicy
from ._formats import ResourceLink
from ._io import sha256_file, tree_digest
from ._snapshot import MANIFEST_SCHEMA
from .cache import AssetCache
from .errors import (
    AssetError,
    CatalogError,
    DownloadError,
    IntegrityError,
    ManifestError,
    MissingResourceError,
    OfflineError,
    ResourceError,
    UnknownAssetError,
    VersionError,
)
from .integration import BackendCheck, ParsedModel, check_backend, parse_model
from .manager import AssetManager, ResolvedAsset
from .model import AssetFile, AssetRef, AssetSpec, ZipSource
from .recording import AssetRecorder
from .registry import CATALOG_SCHEMA, AssetRegistry
from .resources import Reference, Resource, ResourceGraph, ResourceScanner
from .verification import VerificationReport, verify_manifest

__all__ = [
    "AssetCache",
    "AssetError",
    "AssetFile",
    "AssetManager",
    "AssetRecorder",
    "AssetRef",
    "AssetRegistry",
    "AssetSpec",
    "BackendCheck",
    "CATALOG_SCHEMA",
    "CatalogError",
    "check_backend",
    "DownloadError",
    "DownloadPolicy",
    "IntegrityError",
    "MANIFEST_SCHEMA",
    "ManifestError",
    "MissingResourceError",
    "OfflineError",
    "parse_model",
    "ParsedModel",
    "Reference",
    "ResolvedAsset",
    "Resource",
    "ResourceError",
    "ResourceGraph",
    "ResourceLink",
    "ResourceScanner",
    "sha256_file",
    "tree_digest",
    "UnknownAssetError",
    "VerificationReport",
    "verify_manifest",
    "VersionError",
    "ZipSource",
]
