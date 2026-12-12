"""Check the independent visual v1 exchange and real optional VisionEnv."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from mani_skill.asset_manager import AssetRecorder, ManifestError, verify_run
from mani_skill.asset_manager._io import digest
from mani_skill.asset_manager._topology import match_parts
from mani_skill.asset_manager.visual import validate_visual


def decoded(size: list[int]) -> dict[str, Any]:
    return {"shape": size, "dtype": "<f4", "sha256": digest(size)}


def sample() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    source = {
        "asset": "kit@v1",
        "path": "leg.obj",
        "role": "visual_mesh",
        "tree_sha256": digest("tree"),
        "sha256": digest("file"),
    }
    manifest = {
        "manifest_sha256": digest("manifest"),
        "assets": [
            {
                "id": "kit",
                "version": "v1",
                "tree_sha256": source["tree_sha256"],
                "files": [{"path": "leg.obj", "sha256": source["sha256"]}],
            }
        ],
        "uses": [
            {
                "operation": "observed",
                "asset": "kit@v1",
                "builder_files": [
                    {"role": "visual_mesh", "path": "leg.obj"},
                    {"role": "collision_mesh", "path": "leg.obj"},
                ],
            }
        ],
    }
    mesh = {
        "vertices": decoded([3, 3]),
        "indices": decoded([3]),
        "normals": None,
        "uv": decoded([3, 2]),
        "texture": decoded([16, 16, 3]),
        "uv_transform": None,
    }
    key = hashlib.sha256(json.dumps(mesh, sort_keys=True).encode()).hexdigest()
    part = {
        "world": 0,
        "instance": "chair",
        "part": 0,
        "part_name": "leg",
        "link": None,
        "kind": "mesh",
        "mesh": key,
        "label": "chair",
        "segmentation_id": 7,
        "semantic_class": "furniture",
        "resource": source,
        "scale": [1.0, 1.0, 1.0],
        "base_color_srgb": [0.2, 0.3, 0.5],
        "texture_bound": True,
    }
    # Two legs share an instance, a file, a decoded mesh and a segmentation ID.
    # World 1 has a separate instance. Background is shared across replicas.
    parts = [
        part,
        dict(part, part=1),
        dict(part, world=1),
        dict(
            part,
            world=-1,
            instance="plane",
            label="plane",
            kind="plane",
            mesh=None,
            segmentation_id=8,
            texture_bound=False,
            resource=None,
            semantic_class=None,
        ),
    ]
    labels = {"chair": 7, "plane": 8}
    payload = {
        "schema": "ms4.vision.parts/v1",
        "labels": labels.copy(),
        "asset_manifest_sha256": manifest["manifest_sha256"],
        "meshes": {key: mesh},
        "parts": parts,
    }
    config = {
        "num_envs": 2,
        "vision": {"labels": labels, "appearance": {"textures": True}},
    }
    return payload, manifest, config


def test_part_scopes_and_procedural_coverage():
    data, manifest, config = sample()
    validate_visual(data, manifest, config)
    source = [{"asset": "kit@v1", "path": "leg.obj"}]
    topology: dict[str, Any] = {
        "worlds": 2,
        "parts": [
            {
                "instance": "chair",
                "link": None,
                "part": 0,
                "role": "visual",
                "worlds": "all",
                "record_type": "MeshVisualRecord",
                "sources": source,
            },
            {
                "instance": "chair",
                "link": None,
                "part": 1,
                "role": "visual",
                "worlds": [0],
                "record_type": "MeshVisualRecord",
                "sources": source,
            },
            {
                "instance": "plane",
                "link": None,
                "part": 0,
                "role": "visual",
                "worlds": "shared",
                "record_type": "PlaneVisualRecord",
                "sources": [],
            },
        ],
    }
    match_parts(topology, data)
    mislabeled = deepcopy(data)
    mislabeled["parts"][-1]["kind"] = "box"
    validate_visual(mislabeled, manifest, config)
    with pytest.raises(ManifestError, match="visual kind"):
        match_parts(topology, mislabeled)
    missing = deepcopy(data)
    missing["parts"].pop(2)
    with pytest.raises(ManifestError, match="world coverage"):
        match_parts(topology, missing)
    config["vision"]["appearance"]["textures"] = False
    for part in data["parts"]:
        part["texture_bound"] = False
    validate_visual(data, manifest, config)
    manifest["uses"][0]["builder_files"].pop(0)
    with pytest.raises(ManifestError, match="unverified visual resource"):
        validate_visual(data, manifest, config)


@pytest.mark.parametrize(
    "field",
    [
        "world",
        "part",
        "labels",
        "segmentation_id",
        "resource",
        "mesh",
        "texture_bound",
        "hash",
        "role",
        "tree_sha256",
        "schema",
        "asset_manifest_sha256",
        "decoded",
        "unexpected",
    ],
)
def test_visual_evidence_must_match(field: str):
    data, manifest, config = sample()
    item = data["parts"][0]
    if field in ("labels", "schema", "asset_manifest_sha256"):
        data[field] = "tampered"
    elif field == "part":
        item[field] = 1
    elif field == "world":
        item[field] = 2
    elif field == "decoded":
        next(iter(data["meshes"].values()))["uv"]["shape"] = [123, 2]
    elif field in ("role", "tree_sha256", "hash"):
        item["resource"][field if field != "hash" else "sha256"] = "collision_mesh"
    elif field == "texture_bound":
        item[field] = False
    elif field == "segmentation_id":
        item[field] = 8
    elif field == "resource":
        data["parts"][-1]["resource"] = deepcopy(item["resource"])
    else:
        item[field] = "missing"
    with pytest.raises(ManifestError):
        validate_visual(data, manifest, config)


@pytest.mark.slow
def test_optional_live_visual_checkpoint(tmp_path: Path):
    pytest.importorskip("newton")
    pytest.importorskip("mujoco_warp")
    provenance = pytest.importorskip("mani_skill.vision.provenance")
    vision = pytest.importorskip("mani_skill.vision.env")
    cameras = pytest.importorskip("mani_skill.vision.pick_cube").pick_cube_cameras(
        40, 30
    )
    appearance = pytest.importorskip("mani_skill.vision.scene").Appearance()
    from mani_skill.envs import make

    r = AssetRecorder(history=True)
    with r.environment(
        lambda: make("PickCube-v1", num_envs=2, physics_backend="newton.mj_warp:cpu"),
        "panda",
        "table",
    ) as s:
        view = s.bind(
            lambda raw: vision.VisionEnv(
                raw, cameras[:1], appearance=appearance, obs_mode="rgbd"
            ),
            owns_on_entry=True,
        )

        def export(
            manifest: dict[str, Any], roots: Mapping[str, Path]
        ) -> dict[str, Any]:
            assert len(roots) == 2
            return provenance.visual_manifest(
                view.visual_scene,
                appearance,
                assets=manifest,
                roots=roots,
                classes={"cube": "object"},
            )

        s.checkpoint(visual=export)
        s.reset(seed=3, env_idx=[1])
        assert view.binding_generation == 1
        s.reset(seed=9, reconfigure=True)
        s.checkpoint(visual=export)
        assert view.binding_generation == 2 and s.generation == 1
    with pytest.raises(RuntimeError, match="closed"):
        s.native.get_runtime_config()
    output = tmp_path / "view.json"
    r.save_run(output)
    verify_run(output).require_match()
    run = r.run_record()
    visuals = [
        e["details"]["visual"] for e in run["events"] if "visual" in e["details"]
    ]
    assert len(visuals) == 2 and visuals[0] == visuals[1]
    assert visuals[0]["asset_manifest_sha256"] == run["manifest_sha256"]
    parts = visuals[0]["parts"]
    fingers = [p for p in parts if "finger" in p["label"]]
    assert len(fingers) == 4 and len({f["resource"]["path"] for f in fingers}) == 1
    assert len({f["segmentation_id"] for f in fingers}) == 2
    assert all(f["semantic_class"] is None for f in fingers)
    assert any(
        p["label"] == "plane" and p["world"] == -1 and p["resource"] is None
        for p in parts
    )
    assert all(
        p["resource"] is None and p["semantic_class"] == "object"
        for p in parts
        if p["label"] == "cube"
    )
    assert any(
        p["texture_bound"] and p["resource"]["path"] == "table.glb" for p in parts
    )
    # Other later loads change the run's global manifest, never the earlier binding.
    r.read("so100", lambda reader: reader.read_bytes())
    r.save_run(output)
    verify_run(output).require_match()
    assert r.manifest()["manifest_sha256"] != run["manifest_sha256"]
    # Even a valid segmentation pair and unchanged file digest can identify
    # the wrong owner. Recompute the outer hash to exercise the semantic check.
    left, right = [p for p in fingers if p["world"] == 1]
    assert left["resource"] == right["resource"] and left["link"] != right["link"]
    for key in ("label", "segmentation_id"):
        left[key], right[key] = right[key], left[key]
    run.pop("run_sha256")
    run["run_sha256"] = digest(run)
    output.write_text(json.dumps(run))
    assert "visual label does not match native owner" in str(verify_run(output).errors)
    for key in ("label", "segmentation_id"):
        left[key], right[key] = right[key], left[key]

    fingers[0]["resource"]["role"] = "collision_mesh"
    run.pop("run_sha256")
    run["run_sha256"] = digest(run)
    output.write_text(json.dumps(run))
    assert "unverified visual resource" in str(verify_run(output).errors)


@pytest.mark.parametrize(
    "field", ["indices", "vertices", "normals", "uv", "uv_transform", "image_digest"]
)
def test_recomputed_mesh_key_still_checks_layout(field: str):
    """An intact decoded fingerprint does not make inconsistent attributes valid."""
    data, manifest, config = sample()
    old, mesh = data["meshes"].popitem()
    if field == "uv_transform":
        mesh[field] = [[1, 0, 0], [0, 1]]
    elif field == "image_digest":
        mesh["texture"]["sha256"] = "not-a-digest"
    else:
        mesh[field] = decoded(
            {"indices": [4], "vertices": [3, 2], "normals": [2, 3], "uv": [3, 3]}[field]
        )
    new = hashlib.sha256(json.dumps(mesh, sort_keys=True).encode()).hexdigest()
    data["meshes"][new] = mesh
    for part in data["parts"]:
        if part["mesh"] == old:
            part["mesh"] = new
    with pytest.raises(ManifestError, match="shape|layout|transform|texture"):
        validate_visual(data, manifest, config)
