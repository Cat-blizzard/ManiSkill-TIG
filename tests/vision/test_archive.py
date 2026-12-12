"""Check the archive assembly boundary with actual Git objects in a private repository."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from examples.vision import joint_archive as archive


def test_replacement_is_opt_in_and_complete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "objects"
    root.mkdir()
    monkeypatch.setattr(archive, "ROOT", root)

    def git(*args: str) -> str:
        return subprocess.check_output(
            [
                "git",
                "-c",
                "user.name=QA",
                "-c",
                "user.email=test@example.invalid",
                "-c",
                "commit.gpgsign=false",
                "-c",
                "core.hooksPath=/dev/null",
                *args,
            ],
            cwd=root,
            text=True,
        ).strip()

    def commit(message: str) -> str:
        git("add", ".")
        git("commit", "-qm", message)
        return git("rev-parse", "HEAD")

    git("init", "-q")
    (root / "pyproject.toml").write_text("", "utf8")
    paths = archive.VISION_PATHS + archive.ASSET_PATHS
    for path in paths:
        directory = root / path
        directory.mkdir(parents=True)
        (directory / "old").write_text("integrated", "utf8")
    for name in ("mani_skill", "tests", "examples", "benchmarks"):
        (root / name / "keep").write_text("core", "utf8")
    core = commit("integrated")
    for path in paths:
        (root / path / "old").unlink()
        (root / path / "new").write_text(path, "utf8")
    revision = commit("replacement")
    (root / "mani_skill/vision/new").write_text("dirty", "utf8")
    target = tmp_path / "joint"
    with pytest.raises(ValueError, match="already present"):
        archive.assemble(target, core=core, assets=revision)
    assert not target.exists()
    refs = archive.assemble(target, core=core, assets=revision, replace_components=True)
    assert refs == {"vision": revision, "assets": revision, "core": core}
    assert json.loads((target / "VISION_SOURCES.json").read_bytes()) == refs
    for path in paths:
        assert (target / path / "new").read_text("utf8") == path
        assert not (target / path / "old").exists()
    assert (target / "mani_skill/keep").read_text("utf8") == "core"
    with pytest.raises(FileExistsError):
        archive.assemble(target, core=core, assets=None, replace_components=True)
    simple = tmp_path / "no-assets"
    archive.assemble(simple, core=core, assets=None, replace_components=True)
    assert not any((simple / p).exists() for p in archive.ASSET_PATHS)
    assert (root / "mani_skill/vision/new").read_text("utf8") == "dirty"
