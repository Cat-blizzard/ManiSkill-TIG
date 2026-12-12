"""Ensure a broken or contaminated wheel fails even if the package imports."""

from pathlib import Path
from zipfile import ZipFile

import pytest

from tools.qa.wheel import verify_contents


@pytest.mark.parametrize(
    "fault", [None, "missing", "unexpected", "differs", "duplicate"]
)
def test_wheel_inventory(tmp_path: Path, fault: str | None) -> None:
    """Exercise each integrity failure without requiring a build or network."""
    wheel = tmp_path / "sample.whl"
    mesh = "mani_skill/assets/test.glb"
    code = "mani_skill/__init__.py"
    tracked = {mesh, code}
    (tmp_path / mesh).parent.mkdir(parents=True)
    (tmp_path / mesh).write_bytes(b"mesh")
    (tmp_path / code).write_bytes(b"")
    with ZipFile(wheel, "w") as archive:
        archive.writestr("mani_skill-4.dist-info/METADATA", b"")
        archive.writestr(code, b"")
        if fault != "missing":
            archive.writestr(mesh, b"wrong" if fault == "differs" else b"mesh")
        if fault == "unexpected":
            archive.writestr("mani_skill/cache.dat", b"")
        if fault == "duplicate":
            with pytest.warns(UserWarning, match="Duplicate"):
                archive.writestr(mesh, b"mesh")
    if fault is None:
        verify_contents(wheel, tmp_path, tracked)
    else:
        with pytest.raises(ValueError, match=fault):
            verify_contents(wheel, tmp_path, tracked)
