"""Pin, parse and verify a local URDF, MJCF or USD without copying model bytes.

From the repository root, try

    python -m examples.assets.local_model tests/assets/mjcf/features.xml \
        --id lab/features@fixture --out /tmp/ms4-local
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mani_skill.asset_manager import (
    AssetManager,
    AssetRecorder,
    AssetRef,
    AssetRegistry,
    AssetSpec,
    verify_manifest,
)
from mani_skill.asset_manager._snapshot import write_atomic


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument(
        "--root", type=Path, help="include sibling resource directories"
    )
    parser.add_argument(
        "--id", type=AssetRef.parse, required=True, metavar="ID@VERSION"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    model = args.model.resolve()
    root = (args.root or model.parent).resolve()
    ref: AssetRef = args.id
    spec = AssetSpec(
        ref.id, ref.version, model.stem, "model", model.relative_to(root).as_posix()
    )
    manager = AssetManager(AssetRegistry([spec], local_root=root))
    pinned = manager.pin_local(ref)
    args.out.mkdir(parents=True, exist_ok=True)
    catalog = args.out / "catalog.json"
    manifest = args.out / "experiment.json"
    write_atomic(catalog, json.loads(AssetRegistry([pinned]).dumps()))
    reader = AssetManager(AssetRegistry.from_file(catalog, local_root=root))
    recorder = AssetRecorder(reader)
    recorder.parse(ref)
    recorder.save(manifest)
    verify_manifest(manifest, reader).require_match()
    print(f"Verified {ref} with {len(pinned.files)} files in {manifest}")


if __name__ == "__main__":
    main()
