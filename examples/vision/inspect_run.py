"""Pack verified PickCube recordings for standalone pixel inspection.

Use asset_run --verify in the joint archive first to check asset files. This
reader only needs NumPy. It checks the binding and frame links before packing
the original measured RGB, Z, world XYZ and instance IDs without quantization.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import zlib
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

Record = dict[str, Any]


def _checked(path: Path, expected: str) -> bytes:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"invalid recording digest for {path.name}")
    return raw


def pack_run(directory: Path) -> Record:
    """Validate recording links and deduplicate identical sensor buffers."""
    import io

    run: Record = json.loads((directory / "run.json").read_bytes())
    if run["schema"] != "ms4.vision.experiment/v1" or len(run["samples"]) != 7:
        raise ValueError("expected a seven-step asset_run recording")
    blobs: list[str] = []
    known: dict[bytes, int] = {}
    frames: list[Record] = []
    bindings: dict[int, Record] = {}
    for n, binding in enumerate(run["bindings"], start=1):
        config = json.loads(
            _checked(directory / f"binding-{n}.json", binding["binding_sha256"])
        )
        asset_hash = config["visuals"]["asset_manifest_sha256"]
        if binding["generation"] != n or asset_hash != binding["asset_manifest_sha256"]:
            raise ValueError("unexpected binding")
        bindings[n] = config["runtime"]
    runtime = bindings[1]
    width, height = 160, 120
    for i, stamp in enumerate(run["samples"]):
        raw = _checked(directory / f"frame-{i}.npz", stamp["frame_sha256"])
        with np.load(io.BytesIO(raw), allow_pickle=False) as sample:
            inner = json.loads(str(sample["stamp"].item()))
            if (
                inner["ordinal"] != i
                or inner["run"] != run["run"]
                or {**inner, "frame_sha256": stamp["frame_sha256"]} != stamp
                or inner["generation"] not in bindings
                or any(
                    inner[k] != v
                    for k, v in run["bindings"][inner["generation"] - 1].items()
                )
            ):
                raise ValueError("inconsistent run or frame metadata")
            row: Record = {
                "stamp": stamp,
                "labels": bindings[inner["generation"]]["vision"]["labels"],
            }
            for view in ("front", "wrist"):
                ids: list[int] = []
                rgb, z, labels, xyz = (
                    sample[f"{view}_{key}"]
                    for key in ("rgb", "depth", "segmentation", "pointcloud")
                )
                dims = (runtime["num_envs"], height, width)
                if not all(
                    a.shape == (*dims, c) and a.dtype == dt
                    for a, c, dt in (
                        (rgb, 3, np.uint8),
                        (z, 1, np.float32),
                        (labels, 1, np.int32),
                        (xyz, 3, np.float32),
                    )
                ):
                    raise ValueError("unexpected camera dimensions or dtype")
                if not np.isfinite(z).all() or not np.isfinite(xyz).all():
                    raise ValueError("non-finite geometry")
                if not set(np.unique(labels).tolist()) <= {0, *row["labels"].values()}:
                    raise ValueError("unknown segmentation label")
                for world in range(runtime["num_envs"]):
                    geometry: NDArray[np.float32] = np.concatenate(
                        (z[world], xyz[world]), axis=-1
                    )
                    data = (
                        geometry.astype("<f4", copy=False).tobytes()
                        + labels[world].astype("<i4", copy=False).tobytes()
                        + rgb[world].tobytes()
                    )
                    digest = hashlib.sha256(data).digest()
                    if digest not in known:
                        known[digest] = len(blobs)
                        blobs.append(
                            base64.b64encode(zlib.compress(data, 6)).decode("ascii")
                        )
                    ids.append(known[digest])
                row[view] = ids
            frames.append(row)
    return {
        "renderer": runtime["vision"]["renderer"],
        "backend": runtime["backend"]["physics_backend"],
        "frames": frames,
        "blobs": blobs,
        "worlds": runtime["num_envs"],
        "width": width,
        "height": height,
        "sources": run.get("source_revisions"),
    }


def export(recordings: list[Path], output: Path) -> None:
    """Write a self-contained file for a browser with DecompressionStream."""
    if not recordings:
        raise ValueError("provide a recording")
    template = Path(__file__).with_name("inspect_run.html").read_text("utf8")
    data = json.dumps(
        [pack_run(d) for d in recordings],
        ensure_ascii=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    with output.open("x", encoding="utf8") as stream:
        stream.write(template.replace("__RECORDINGS__", data.replace("<", r"\u003c")))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recordings", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    export(args.recordings, args.out)


if __name__ == "__main__":
    main()
