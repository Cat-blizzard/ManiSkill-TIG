"""Build an isolated, pinned source tree for vision QA from local Git objects."""

from __future__ import annotations

import argparse
import json
import subprocess
import tarfile
import tempfile
from pathlib import Path

CORE = "HEAD"
ASSETS = "HEAD"
SOURCE_PATHS = ("mani_skill", "pyproject.toml", "tests", "examples", "benchmarks")
VISION_PATHS = (
    "mani_skill/vision",
    "tests/vision",
    "examples/vision",
    "benchmarks/vision",
    "docs/vision",
)
ASSET_PATHS = ("mani_skill/asset_manager", "tests/asset_manager")
ROOT = Path(__file__).resolve().parents[2]


def _git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def _commit(ref: str) -> str:
    return _git("rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}")


def _export(out: Path, revision: str, *paths: str) -> None:
    with tempfile.TemporaryFile() as archive:
        subprocess.run(
            ["git", "archive", "--format=tar", revision, "--", *paths],
            cwd=ROOT,
            stdout=archive,
            check=True,
        )
        archive.seek(0)
        with tarfile.open(fileobj=archive, mode="r:") as tree:
            tree.extractall(out, filter="data")


def assemble(
    out: Path,
    *,
    core: str = CORE,
    assets: str | None = ASSETS,
    vision: str = "HEAD",
    replace_components: bool = False,
) -> dict[str, str]:
    """Export one integrated commit by default, or an explicit historical overlay.

    Resolve each symbolic ref only once, even if HEAD moves during packaging.
    Replacing components in a mixed tree requires explicit opt-in.
    """
    requested = {"core": core, "vision": vision}
    if assets is not None:
        requested["assets"] = assets
    resolved = {ref: _commit(ref) for ref in dict.fromkeys(requested.values())}
    refs = {role: resolved[ref] for role, ref in requested.items()}
    revision = refs["core"]
    integrated = len(set(refs.values())) == 1
    additions = VISION_PATHS + ASSET_PATHS
    if not integrated and not replace_components:
        conflicts = _git("ls-tree", "--name-only", revision, "--", *additions)
        if conflicts:
            raise ValueError(
                f"overlay already present in the core archive: {conflicts}"
            )

    out.mkdir(parents=True, exist_ok=False)
    if integrated:
        omit = ASSET_PATHS if assets is None else ()
        _export(
            out,
            revision,
            *SOURCE_PATHS,
            "docs/vision",
            *(f":(exclude){p}" for p in omit),
        )
    else:
        _export(
            out,
            revision,
            *SOURCE_PATHS,
            *(f":(exclude){p}" for p in additions if replace_components),
        )
        if any((out / p).exists() for p in additions):
            raise ValueError("Git archive did not exclude all replaced components")
        if assets is not None:
            _export(out, refs["assets"], *ASSET_PATHS)
        _export(out, refs["vision"], *VISION_PATHS)
    (out / "VISION_SOURCES.json").write_text(json.dumps(refs, indent=2) + "\n", "utf8")
    return refs


def main() -> None:
    """Resolve all refs locally and leave the source worktrees and branches untouched."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--core", default=CORE)
    asset_options = parser.add_mutually_exclusive_group()
    asset_options.add_argument("--assets", default=ASSETS)
    asset_options.add_argument("--without-assets", action="store_true")
    parser.add_argument("--vision", default="HEAD")
    parser.add_argument(
        "--replace-components",
        action="store_true",
        help="exclude integrated vision and asset directories before applying selected commits",
    )
    args = parser.parse_args()
    refs = assemble(
        args.out,
        core=args.core,
        assets=None if args.without_assets else args.assets,
        vision=args.vision,
        replace_components=args.replace_components,
    )
    print(json.dumps(refs, sort_keys=True))


if __name__ == "__main__":
    main()
