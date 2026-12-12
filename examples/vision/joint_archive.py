"""Build an isolated, pinned source tree for vision QA from local Git objects."""

from __future__ import annotations

import argparse
import json
import subprocess
import tarfile
import tempfile
from pathlib import Path

CORE = "75836858103141831531d8afb41df695d1e749a7"
ASSETS = "61362a95e965c4ee87d7ddb5190ef964b4d9ab88"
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
    out: Path, *, core: str = CORE, assets: str | None = ASSETS, vision: str = "HEAD"
) -> dict[str, str]:
    """Read commits only. Abort on any path already supplied by the core."""
    refs = {"core": _commit(core), "vision": _commit(vision)}
    additions = VISION_PATHS
    if assets:
        refs["assets"] = _commit(assets)
        additions += ASSET_PATHS
    conflicts = _git("ls-tree", "--name-only", refs["core"], "--", *additions)
    if conflicts:
        raise ValueError(f"overlay already present in the core archive: {conflicts}")
    out.mkdir(parents=True, exist_ok=False)
    _export(
        out,
        refs["core"],
        "mani_skill",
        "pyproject.toml",
        "tests",
        "examples",
        "benchmarks",
    )
    if assets:
        _export(out, refs["assets"], *ASSET_PATHS)
    _export(out, refs["vision"], *VISION_PATHS)
    (out / "VISION_SOURCES.json").write_text(json.dumps(refs, indent=2) + "\n", "utf8")
    return refs


def main() -> None:
    """Resolve all refs locally and leave the source worktrees and branches untouched."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--core", default=CORE)
    parser.add_argument("--assets", default=ASSETS)
    parser.add_argument("--without-assets", action="store_true")
    parser.add_argument("--vision", default="HEAD")
    args = parser.parse_args()
    refs = assemble(
        args.out,
        core=args.core,
        assets=None if args.without_assets else args.assets,
        vision=args.vision,
    )
    print(json.dumps(refs, sort_keys=True))


if __name__ == "__main__":
    main()
