"""Record distribution resolution in the current interpreter without importing packages."""

import re
import sys
from importlib import metadata
from types import ModuleType
from typing import TypedDict


class PackageEvidence(TypedDict):
    """Keep the existing package mapping alongside process-specific import evidence."""

    packages: dict[str, str]
    duplicate_packages: dict[str, list[dict[str, str]]]
    python_path: list[str]
    executable: str
    loaded_modules: dict[str, str]


def package_evidence() -> PackageEvidence:
    """Follow importlib resolution and retain all distinct, shadowed distributions."""
    groups: dict[str, list[dict[str, str]]] = {}
    for dist in metadata.distributions():
        name = dist.name
        key = re.sub(r"[-_.]+", "-", name).lower()
        row = dict(name=name, version=dist.version, location=str(dist.locate_file("")))
        rows = groups.setdefault(key, [])
        if row not in rows:
            rows.append(row)

    packages: dict[str, str] = {}
    duplicates: dict[str, list[dict[str, str]]] = {}
    for rows in groups.values():
        name = rows[0]["name"]
        if len(rows) == 1:
            packages[name] = rows[0]["version"]
        else:
            # Query the same resolver as the runtime, including custom import finders.
            packages[name] = metadata.version(name)
            duplicates[name] = rows

    # Module names need not equal distribution names. Keep the actual loaded
    # top-level files separately, without triggering optional or lazy imports.
    loaded: dict[str, str] = {}
    for module, value in sys.modules.copy().items():
        if type(value) is ModuleType and "." not in module:
            path = vars(value).get("__file__")
            if isinstance(path, str):
                loaded[module] = path
    return PackageEvidence(
        packages=packages,
        duplicate_packages=duplicates,
        python_path=list(sys.path),
        executable=sys.executable,
        loaded_modules=loaded,
    )
