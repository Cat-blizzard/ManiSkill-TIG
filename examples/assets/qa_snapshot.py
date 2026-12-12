"""Assemble a CPU QA source tree from committed, trusted local Git objects."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any, cast

CORE = "75836858103141831531d8afb41df695d1e749a7"
ASSET_PATHS = (
    "mani_skill/asset_manager",
    "tests/asset_manager",
    "examples/assets",
    "docs/assets",
)
VISION_PATHS = (
    "mani_skill/vision",
    "tests/vision",
    "examples/vision",
    "benchmarks/vision",
    "docs/vision",
)
INDEX = "ms4-asset-snapshot.json"


def source_digest(package: Path) -> str:
    """Hash package Python files by portable names, separately from asset reads."""
    result = hashlib.sha256()
    for path in sorted(package.rglob("*.py")):
        relative = path.relative_to(package)
        if relative.parts[0] == "assets":
            continue
        result.update(relative.as_posix().encode() + b"\0")
        result.update(hashlib.sha256(path.read_bytes()).digest())
    return result.hexdigest()


def _object(value: object) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError("expected a QA snapshot object")
    return cast(dict[str, Any], value)


def source_context(package: Path, index: Path) -> dict[str, Any]:
    """Reject accidental code drift from the archive used for a capture."""
    digest = source_digest(package)
    revisions = None
    if index.is_file():
        data = _object(json.loads(index.read_bytes()))
        revisions = _object(data.get("revisions"))
        if (
            data.get("schema") != "ms4.assets.qa-snapshot/v1"
            or data.get("package_python_sha256") != digest
            or revisions.keys() != {"base", "assets", "vision"}
            or not all(
                (k == "vision" and v is None)
                or isinstance(v, str)
                and re.fullmatch("[0-9a-f]{40}", v)
                for k, v in revisions.items()
            )
        ):
            raise ValueError("invalid QA snapshot or changed package Python files")
    return {"package_python_sha256": digest, "revisions": revisions}


def assemble(
    repo: Path,
    out: Path,
    *,
    base: str = CORE,
    assets: str = "HEAD",
    vision: str | None = None,
) -> Path:
    """Preserve the base's vision component unless an explicit overlay is given."""
    repo = repo.resolve()
    git = ("git", "-C", str(repo))

    def read(*args: str) -> str:
        return subprocess.check_output([*git, *args], text=True)

    def commit(ref: str) -> str:
        return read(
            "rev-parse", "--verify", "--end-of-options", ref + "^{commit}"
        ).strip()

    if out.is_symlink() or out.exists():
        raise FileExistsError(out)
    out = out.resolve()
    # The Linux integration host has Git 2.34 without worktree list -z.
    trees = read("-c", "core.quotePath=false", "worktree", "list", "--porcelain")
    for row in trees.splitlines():
        if row.startswith("worktree "):
            root = Path(row.removeprefix("worktree "))
            if not root.is_absolute() or out.is_relative_to(root.resolve()):
                raise ValueError("choose a new directory outside all worktrees")

    base, assets = commit(base), commit(assets)
    excluded: list[str] = list(ASSET_PATHS)
    if vision is not None:
        vision = commit(vision)
        excluded.extend(VISION_PATHS)
    # Stage only archives from the selected revisions, never a mutable working copy.
    out.mkdir(mode=0o700)

    def unpack(revision: str, *paths: str) -> None:
        with tempfile.TemporaryFile(dir=out) as archive:
            subprocess.run(
                [*git, "archive", "--format=tar", revision, "--", *paths],
                check=True,
                stdout=archive,
            )
            archive.seek(0)
            subprocess.run(
                ["tar", "--no-same-owner", "-xf", "-", "-C", str(out)],
                stdin=archive,
                check=True,
            )

    unpack(base, ".", *(f":(exclude){path}" for path in excluded))
    unpack(assets, *ASSET_PATHS)
    if vision is not None:
        unpack(vision, *VISION_PATHS)
    elif (out / "mani_skill/vision").is_dir():
        vision = base
    for name in ("mani_skill/__init__.py", "mani_skill/asset_manager/__init__.py"):
        if not (out / name).is_file():
            raise ValueError(f"incomplete archive, missing {name}")
    data = {
        "schema": "ms4.assets.qa-snapshot/v1",
        "revisions": {"base": base, "assets": assets, "vision": vision},
        "package_python_sha256": source_digest(out / "mani_skill"),
    }
    # Publish the index last. A failed archive has no completion record.
    with (out / INDEX).open("x", encoding="utf8") as stream:
        json.dump(data, stream, sort_keys=True, indent=2)
        stream.write("\n")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, required=True, help="new directory in an existing parent"
    )
    parser.add_argument(
        "--base", default=CORE, help="local core or coordinator revision"
    )
    parser.add_argument("--assets", default="HEAD", help="local asset revision")
    parser.add_argument(
        "--vision", help="replace the base's vision component with this revision"
    )
    args = parser.parse_args()
    path = assemble(
        Path(__file__).resolve().parents[2],
        args.out,
        base=args.base,
        assets=args.assets,
        vision=args.vision,
    )
    print((path / INDEX).read_text(), end="")


if __name__ == "__main__":
    main()
