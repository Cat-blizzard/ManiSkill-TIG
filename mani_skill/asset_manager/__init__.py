"""Explicit, backend-independent access to ManiSkill model and scene assets."""

from ._download import DownloadPolicy
from ._formats import ResourceLink
from ._history import RUN_SCHEMA, STREAM_RUN_SCHEMA, ReadObserver, StreamReceipt
from ._io import sha256_file, tree_digest
from ._snapshot import MANIFEST_SCHEMA
from .cache import AssetCache
from .errors import (
    AssetError,
    CacheBusyError,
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
from .integration import BackendCheck as BackendCheck
from .integration import BackendEvidence as BackendEvidence
from .integration import ParsedModel as ParsedModel
from .integration import check_backend as check_backend
from .integration import parse_model as parse_model
from .manager import AssetManager, ResolvedAsset
from .materials import GltfMaterialCache, GltfMaterials
from .model import AssetFile, AssetRef, AssetSpec, ZipSource
from .reader import AssetReader
from .recording import AssetRecorder
from .registry import CATALOG_SCHEMA, AssetRegistry
from .resources import Reference, Resource, ResourceGraph, ResourceScanner
from .run import explain_run, verify_run
from .session import EnvironmentSession
from .verification import VerificationReport, verify_manifest
from .visual import VisualExporter

__all__ = [
    "AssetCache",
    "AssetError",
    "AssetFile",
    "AssetManager",
    "AssetReader",
    "AssetRecorder",
    "AssetRef",
    "AssetRegistry",
    "AssetSpec",
    "BackendCheck",
    "BackendEvidence",
    "CacheBusyError",
    "CATALOG_SCHEMA",
    "CatalogError",
    "check_backend",
    "DownloadError",
    "DownloadPolicy",
    "EnvironmentSession",
    "explain_run",
    "GltfMaterialCache",
    "GltfMaterials",
    "IntegrityError",
    "MANIFEST_SCHEMA",
    "ManifestError",
    "MissingResourceError",
    "OfflineError",
    "parse_model",
    "ParsedModel",
    "ReadObserver",
    "Reference",
    "ResolvedAsset",
    "Resource",
    "ResourceError",
    "ResourceGraph",
    "ResourceLink",
    "ResourceScanner",
    "RUN_SCHEMA",
    "STREAM_RUN_SCHEMA",
    "StreamReceipt",
    "sha256_file",
    "tree_digest",
    "UnknownAssetError",
    "VerificationReport",
    "verify_manifest",
    "verify_run",
    "VersionError",
    "VisualExporter",
    "ZipSource",
]
