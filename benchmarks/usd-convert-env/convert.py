"""Convert the robots of the USD import's oracle 3 to USD with Newton's converters.

MS4's Panda URDF goes through urdf-usd-converter, ManiSkill 3's Ant and Humanoid MJCF
through mujoco-usd-converter, each into its own folder of
``tests/assets/usd/converted`` in the converters' default layout (an asset interface
layer with payloaded contents). Run it with this environment's interpreter, from
anywhere:

    benchmarks/usd-convert-env/.venv/bin/python benchmarks/usd-convert-env/convert.py
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "tests" / "assets" / "usd" / "converted"
MODELS = {
    "panda": ("urdf_usd_converter", "mani_skill/assets/robots/panda/panda_v2.urdf"),
    "ant": ("mujoco_usd_converter", "tests/assets/mjcf/ms3/ant.xml"),
    "humanoid": ("mujoco_usd_converter", "tests/assets/mjcf/ms3/humanoid.xml"),
}


def main() -> None:
    tools = Path(sys.executable).parent
    for name, (tool, source) in MODELS.items():
        target = OUT / name
        shutil.rmtree(target, ignore_errors=True)
        subprocess.run([str(tools / tool), str(REPO / source), str(target)], check=True)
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
