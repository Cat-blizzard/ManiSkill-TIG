"""Library errors. No interactive prompts or process exits."""


class AssetError(Exception):
    """Base for catalog, acquisition, resolution and experiment failures."""


class CatalogError(AssetError, ValueError):
    """Invalid metadata or inconsistent dependency graph."""


class UnknownAssetError(CatalogError):
    """A required ID is missing from this registry."""


class VersionError(CatalogError):
    """A selection is ambiguous, unavailable or incompatible."""


class ResourceError(AssetError):
    """A referenced path is invalid, inaccessible or unsupported."""


class MissingResourceError(ResourceError, FileNotFoundError):
    """A required local resource is missing."""


class IntegrityError(AssetError):
    """The bytes do not match the selected asset."""


class OfflineError(AssetError):
    """Network access is disabled and no complete verified copy is available."""


class CacheBusyError(AssetError):
    """An active reader or publisher owns this cache version."""


class DownloadError(AssetError):
    """A remote source could not be materialized."""


class ManifestError(AssetError):
    """An experiment is invalid or cannot be reproduced."""
