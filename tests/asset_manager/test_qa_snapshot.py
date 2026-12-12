"""Use an isolated little repository, including from an archive without .git."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from examples.assets.qa_snapshot import (
    ASSET_PATHS,
    INDEX,
    VISION_PATHS,
    assemble,
    source_context,
)


@pytest.mark.skipif(
    not shutil.which("git") or not shutil.which("tar"), reason="needs Git and tar"
)
def test_disjoint_qa_archive_and_code_binding(tmp_path: Path):
    repo = tmp_path / "repo with spaces"
    repo.mkdir()

    def git(*args: str) -> str:
        return subprocess.check_output(
            [
                "git",
                "-c",
                "user.name=Fixture",
                "-c",
                "user.email=fixture@example.invalid",
                "-c",
                "commit.gpgsign=false",
                "-c",
                "core.hooksPath=/dev/null",
                *args,
            ],
            cwd=repo,
            text=True,
            env={k: v for k, v in os.environ.items() if not k.startswith("GIT_")},
        ).strip()

    def add(name: str, data: str) -> None:
        path = repo / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(data)

    git("init", "-q")
    add("mani_skill/__init__.py", "base")
    for directory in VISION_PATHS + ASSET_PATHS:
        add(f"{directory}/__init__.py", "base")
        add(f"{directory}/old", "obsolete")
    git("add", ".")
    git("commit", "-qm", "base")
    base = git("rev-parse", "HEAD")
    for directory in VISION_PATHS + ASSET_PATHS:
        (repo / directory / "old").unlink()
        add(f"{directory}/__init__.py", "selected")
    add("mani_skill/__init__.py", "unrelated")
    git("add", ".")
    git("commit", "-qm", "components")
    component = git("rev-parse", "HEAD")
    add("mani_skill/vision/__init__.py", "dirty")
    add("mani_skill/asset_manager/__init__.py", "dirty")
    work = tmp_path / "qa tree"
    result = assemble(repo, work, base=base, vision=component)
    assert result == work and not (work / ".git").exists()
    assert (work / "mani_skill/__init__.py").read_text() == "base"
    for directory in VISION_PATHS + ASSET_PATHS:
        assert (work / directory / "__init__.py").read_text() == "selected"
        assert not (work / directory / "old").exists()
    index = work / INDEX
    context = source_context(work / "mani_skill", index)
    assert context["revisions"] == {
        "base": base,
        "vision": component,
        "assets": component,
    }
    assert str(tmp_path) not in index.read_text()
    assert (repo / "mani_skill/asset_manager/__init__.py").read_text() == "dirty"
    with pytest.raises(FileExistsError):
        assemble(repo, work, base=base)
    with pytest.raises(ValueError, match="outside"):
        assemble(repo, repo / "unsafe", base=base)
    with pytest.raises(subprocess.CalledProcessError):
        assemble(repo, tmp_path / "unknown", base="--help")
    assert not (tmp_path / "unknown").exists()

    inherited = assemble(repo, tmp_path / "coordinator", base=base)
    assert (inherited / "mani_skill/vision/old").exists()
    assert json.loads((inherited / INDEX).read_text())["revisions"]["vision"] == base
    (work / "mani_skill/vision/__init__.py").write_text("different")
    with pytest.raises(ValueError, match="changed package"):
        source_context(work / "mani_skill", index)
    assert source_context(work / "mani_skill", work / "missing")["revisions"] is None
