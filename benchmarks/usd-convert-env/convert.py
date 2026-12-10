"""Convert the robots of the USD import's oracle 3 to USD with Newton's converters.

MS4's Panda URDF goes through urdf-usd-converter, ManiSkill 3's Ant and Humanoid MJCF
through mujoco-usd-converter, each into its own folder of
``tests/assets/usd/converted`` in the converters' default layout (an asset interface
layer with payloaded contents). Run it with this environment's interpreter, from
anywhere:

    benchmarks/usd-convert-env/.venv/bin/python benchmarks/usd-convert-env/convert.py
"""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "tests" / "assets" / "usd" / "converted"
MJCF_PACKAGE = "mujoco_usd_converter"
MJCF_VERSION = "0.11.0"
MODELS = {
    "panda": ("urdf_usd_converter", "mani_skill/assets/robots/panda/panda_v2.urdf"),
    "ant": ("mujoco_usd_converter", "tests/assets/mjcf/ms3/ant.xml"),
    "humanoid": ("mujoco_usd_converter", "tests/assets/mjcf/ms3/humanoid.xml"),
}


def prepare_mjcf_converter(root: Path) -> None:
    """Apply the source changes to a temporary copy of the locked converter."""
    spec = importlib.util.find_spec(MJCF_PACKAGE)
    if (
        spec is None
        or spec.origin is None
        or version("mujoco-usd-converter") != MJCF_VERSION
    ):
        raise RuntimeError(f"Install the locked mujoco-usd-converter {MJCF_VERSION}")
    shutil.copytree(Path(spec.origin).parent, root / MJCF_PACKAGE)
    patch = Path(__file__).with_name(f"mujoco-usd-converter-{MJCF_VERSION}.patch")
    subprocess.run(
        ["git", "apply", "-"],
        input=patch.read_bytes().replace(b"\r\n", b"\n"),
        cwd=root,
        check=True,
    )


def convert_mjcf(root: Path, source: Path, target: Path) -> None:
    subprocess.run(
        [
            sys.executable,
            "-m",
            MJCF_PACKAGE,
            str(source.resolve()),
            str(target.resolve()),
        ],
        cwd=root,
        check=True,
    )


def main() -> None:
    with TemporaryDirectory(prefix="ms4-usd-converters-") as temporary:
        root = Path(temporary)
        prepare_mjcf_converter(root)
        for name, (tool, source) in MODELS.items():
            convert(root, name, tool, source)


def convert(root: Path, name: str, tool: str, source: str) -> None:
    target = (OUT / name).resolve()
    if target.parent != OUT.resolve():
        raise ValueError(f"Output target escapes {OUT}: {target}")
    if target.exists():
        shutil.rmtree(target)
    if tool == MJCF_PACKAGE:
        convert_mjcf(root, REPO / source, target)
    else:
        subprocess.run(
            [sys.executable, "-m", tool, str(REPO / source), str(target)], check=True
        )
    # USD's text writer ends a layer with an empty line, which the repository's
    # end-of-file hook removes; remove it here, so a rerun gives the committed files.
    for path in sorted(target.rglob("*.usda")):
        data = path.read_bytes()
        if data.endswith(b"\n\n"):
            path.write_bytes(data.rstrip(b"\n") + b"\n")
    # The files are committed: nothing in them may name this machine's folders.
    for path in sorted(target.rglob("*")):
        if path.is_file() and str(REPO).encode() in path.read_bytes():
            raise SystemExit(f"{path} contains the path {REPO}")
    print(f"{name}: {source} -> {target.relative_to(REPO)}")


if __name__ == "__main__":
    main()
