"""Check the archive assembly boundary with actual Git objects in a private repository."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from examples.vision import joint_archive as archive


def _git(root: Path, *args: str) -> str:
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


def test_replacement_is_opt_in_and_complete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "objects"
    root.mkdir()
    monkeypatch.setattr(archive, "ROOT", root)

    def commit(message: str) -> str:
        _git(root, "add", ".")
        _git(root, "commit", "-qm", message)
        return _git(root, "rev-parse", "HEAD")

    _git(root, "init", "-q")
    (root / "pyproject.toml").write_text("", "utf8")
    paths = archive.VISION_PATHS + archive.ASSET_PATHS
    for path in paths:
        directory = root / path
        directory.mkdir(parents=True)
        (directory / "old").write_text("integrated", "utf8")
    for name in ("mani_skill", "tests", "examples", "benchmarks"):
        (root / name / "keep").write_text("core", "utf8")
    core = commit("integrated")
    integrated = tmp_path / "integrated-without-assets"
    assert archive.assemble(integrated, assets=None) == {"core": core, "vision": core}
    assert (integrated / "mani_skill/vision/old").exists()
    assert not any((integrated / p).exists() for p in archive.ASSET_PATHS)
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


def test_default_archive_constructs_newton_source(tmp_path: Path) -> None:
    """Run the default CLI with only the integrated commit, even outside a Git checkout."""
    root = tmp_path / "integrated"
    root.mkdir()
    _git(root, "init", "-q")
    for subtree in ("mani_skill", "examples/vision"):
        shutil.copytree(
            archive.ROOT / subtree,
            root / subtree,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
    shutil.copy(archive.ROOT / "pyproject.toml", root)
    # Keep the test runnable inside a source export without Git metadata or docs.
    for subtree in (
        "tests/vision",
        "tests/asset_manager",
        "docs/vision",
        "benchmarks/vision",
    ):
        directory = root / subtree
        directory.mkdir(parents=True)
        (directory / "marker").touch()
    _git(root, "add", "-f", ".")
    _git(root, "commit", "-qm", "integrated")
    revision = _git(root, "rev-parse", "HEAD")
    (root / "mani_skill/vision/newton_source.py").write_text(
        "raise AssertionError", "utf8"
    )
    out = tmp_path / "export"
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "examples.vision.joint_archive",
            "--out",
            str(out),
        ],
        cwd=root,
        check=True,
    )
    assert json.loads((out / "VISION_SOURCES.json").read_bytes()) == dict.fromkeys(
        ("core", "assets", "vision"), revision
    )
    # A new interpreter prevents sys.modules from hiding a missing package or
    # substituting an editable checkout for the archived implementation.
    script = """
from pathlib import Path
from contextlib import closing
from mani_skill import asset_manager, envs
from mani_skill.vision import newton_source

for module in (envs, asset_manager, newton_source):
    assert Path(module.__file__).resolve().is_relative_to(Path.cwd())
with closing(envs.make("PickCube-v1", physics_backend="newton.mj_warp:cpu")) as env:
    source = newton_source.NewtonSource(env)
    assert source.scene.worlds == 1 and source.scene.visuals
    assert source.read().time == 0
"""
    subprocess.run([sys.executable, "-B", "-c", script], cwd=out, check=True)
