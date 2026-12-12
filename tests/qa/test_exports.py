"""Exercise probe replacement without accessing any real branch or worktree."""

import hashlib
from pathlib import Path

import pytest

from tools.qa.exports import PROBE, install_probe


@pytest.mark.parametrize("embedded", [None, b"older", b"current"])
def test_probe_digest(tmp_path: Path, embedded: bytes | None) -> None:
    """Retain the original digest even when the integration carries identical QA."""
    target = tmp_path / PROBE
    if embedded is not None:
        target.parent.mkdir(parents=True)
        target.write_bytes(embedded)

    digest = install_probe(tmp_path, b"current")
    assert digest == (
        None if embedded is None else hashlib.sha256(embedded).hexdigest()
    )
    assert target.read_bytes() == b"current"


@pytest.mark.parametrize("relative", [Path("tools"), PROBE.parent, PROBE])
def test_probe_rejects_symlinks(tmp_path: Path, relative: Path) -> None:
    """Never modify a file or a directory outside the disposable export."""
    outside = tmp_path / "outside"
    if relative == PROBE:
        outside.write_bytes(b"protected")
    else:
        outside.mkdir()
    dest = tmp_path / "export"
    link = dest / relative
    link.parent.mkdir(parents=True)
    link.symlink_to(outside, target_is_directory=outside.is_dir())

    with pytest.raises(ValueError, match="symlink"):
        install_probe(dest, b"current")
    assert link.is_symlink()
    if outside.is_file():
        assert outside.read_bytes() == b"protected"
    else:
        assert not list(outside.iterdir())
