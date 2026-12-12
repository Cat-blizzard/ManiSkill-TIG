"""Experiment integrity, provenance, relocation and actual loader evidence."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from mani_skill.asset_manager import (
    MANIFEST_SCHEMA,
    AssetCache,
    AssetFile,
    AssetManager,
    AssetRecorder,
    AssetRef,
    AssetRegistry,
    AssetSpec,
    IntegrityError,
    ManifestError,
    ResolvedAsset,
    VersionError,
    verify_manifest,
)

if TYPE_CHECKING:
    from .conftest import Origin


def laboratory(
    root: Path, *, version: str = "v2", license: str = "test terms"
) -> AssetManager:
    spec = AssetSpec(
        "arm",
        version,
        "Lab arm",
        "robot",
        "model.urdf",
        source="private collection",
        license=license,
        redistribution="local use",
        dependencies=(AssetRef("control", "abc"),),
    )
    calibration = AssetSpec(
        "control", "abc", "Control parameters", "data", "params.json"
    )
    return AssetManager(AssetRegistry([spec, calibration], local_root=root))


@pytest.fixture
def lab(tmp_path: Path) -> Path:
    root = tmp_path / "lab"
    root.mkdir()
    (root / "model.urdf").write_text(
        '<robot name="arm"><link name="base"><visual><geometry>'
        '<mesh filename="shell.obj"/></geometry></visual></link></robot>'
    )
    (root / "model.srdf").write_text('<robot name="arm"/>')
    (root / "shell.obj").write_text("mtllib shell.mtl\n")
    (root / "shell.mtl").write_text("map_Kd finish.png\n")
    (root / "finish.png").write_bytes(b"example texture")
    (root / "params.json").write_text("{}")
    return root


def capture(lab: Path, target: Path) -> AssetRecorder:
    recorder = AssetRecorder(laboratory(lab))
    content = recorder.load("arm", lambda asset: asset.path.read_bytes())
    assert content == (lab / "model.urdf").read_bytes()
    recorder.save(target)
    return recorder


def reseal(data: dict[str, Any], path: Path) -> None:
    data.pop("manifest_sha256", None)
    raw = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    data["manifest_sha256"] = hashlib.sha256(raw).hexdigest()
    path.write_text(json.dumps(data))


def test_success_only_deterministic_relocatable(tmp_path: Path, lab: Path):
    path = tmp_path / "experiment/assets.json"
    r = AssetRecorder(laboratory(lab))
    r.manager.resolve("arm")
    r.manager.inspect("arm")
    with pytest.raises(ManifestError, match="no successful"):
        r.save(path)
    assert not path.exists()
    r = capture(lab, path)
    original = path.read_bytes()
    assert str(tmp_path).encode() not in original
    doc = json.loads(original)
    assert doc["schema"] == MANIFEST_SCHEMA and doc["framework"]["version"]
    assert [a["id"] for a in doc["assets"]] == ["arm", "control"]
    arm = doc["assets"][0]
    assert arm["dependencies"] == ["control@abc"]
    assert arm["source"] == "private collection" and arm["license"] == "test terms"
    assert arm["redistribution"] == "local use"
    assert len(arm["files"]) == 5 and len(arm["references"]) == 4
    assert doc["uses"] == [
        {
            "asset": "arm@v2",
            "operation": "callback",
            "runtime": None,
            "builder_files": [],
            "source_sha256": {},
        }
    ]
    r.manifest()["assets"].clear()
    r.load("arm", lambda asset: asset.path.read_text())
    r.save(path)
    assert original == path.read_bytes()
    moved = tmp_path / "other"
    shutil.copytree(lab, moved)
    verify_manifest(path, laboratory(moved)).require_match()


@pytest.mark.parametrize(
    "resource",
    ["model.urdf", "model.srdf", "shell.obj", "shell.mtl", "finish.png", "params.json"],
)
def test_changed_and_missing_transitive_assets(
    tmp_path: Path, lab: Path, resource: str
):
    out = tmp_path / "manifest.json"
    capture(lab, out)
    file = lab / resource
    file.write_bytes(file.read_bytes() + b" ")
    report = verify_manifest(out, laboratory(lab))
    assert not report.ok and any(
        resource in msg and "SHA-256" in msg for msg in report.errors
    )
    with pytest.raises(ManifestError, match=resource):
        report.require_match()
    file.unlink()
    report = verify_manifest(out, laboratory(lab))
    assert not report.ok and resource in str(report.errors)


def test_version_and_provenance_policy(tmp_path: Path, lab: Path):
    out = tmp_path / "manifest.json"
    capture(lab, out)
    for manager, detail in [
        (laboratory(lab, version="v3"), "unavailable version"),
        (laboratory(lab, license="new terms"), "license changed"),
        (AssetManager(), "unknown asset"),
    ]:
        report = verify_manifest(out, manager)
        assert not report.ok and detail in str(report.errors)
    data = json.loads(out.read_text())
    data["framework"]["version"] = "other build"
    reseal(data, out)
    default = verify_manifest(out, laboratory(lab))
    assert default.ok and "framework version" in str(default.warnings)
    strict = verify_manifest(out, laboratory(lab), strict_framework=True)
    assert not strict.ok and "framework version" in str(strict.errors)


def test_failed_callback_and_mutation_are_not_recorded(tmp_path: Path, lab: Path):
    r = AssetRecorder(laboratory(lab))

    def fail(_: ResolvedAsset) -> None:
        raise RuntimeError("import failed")

    with pytest.raises(RuntimeError, match="import failed"):
        r.load("arm", fail)

    def change(_: ResolvedAsset) -> None:
        (lab / "finish.png").write_bytes(b"changed")

    with pytest.raises(IntegrityError, match="during load"):
        r.load("arm", change)
    with pytest.raises(ManifestError):
        r.save(tmp_path / "uncommitted.json")
    r.load("arm", lambda a: a.path.read_bytes())
    previous = r.manifest()
    (lab / "model.srdf").unlink()
    with pytest.raises(IntegrityError, match="within one experiment"):
        r.load("arm", lambda a: a.path.read_bytes())
    assert r.manifest() == previous


def test_conflicting_load_does_not_partially_commit_dependencies(lab: Path):
    manager = laboratory(lab)
    manager.registry.register(
        replace(
            manager.registry.get("arm"),
            version="v3",
            dependencies=(AssetRef("other", "1"),),
        )
    )
    manager.registry.register(AssetSpec("other", "1", "Other", "data", "params.json"))
    r = AssetRecorder(manager)
    r.load("arm@v2", lambda a: a.path.read_bytes())
    before = r.manifest()
    with pytest.raises(VersionError, match="already uses"):
        r.load("arm@v3", lambda a: a.path.read_bytes())
    assert r.manifest() == before


def test_recording_is_safe_for_concurrent_loads_and_atomic_writes(
    lab: Path, tmp_path: Path
):
    out = tmp_path / "manifest.json"
    r = capture(lab, out)

    def repeat(i: int) -> None:
        r.load("arm" if i % 2 else "control", lambda a: a.path.read_bytes())
        r.save(out)
        verify_manifest(out, r.manager).require_match()

    with ThreadPoolExecutor(5) as pool:
        list(pool.map(repeat, range(12)))
    assert len(r.manifest()["uses"]) == 2
    assert not list(tmp_path.glob(".assets-*"))


def test_failed_rename_preserves_previous_document(
    tmp_path: Path, lab: Path, monkeypatch: pytest.MonkeyPatch
):
    out = tmp_path / "manifest.json"
    r = capture(lab, out)
    original = out.read_bytes()

    def fail(*args: object) -> None:
        raise OSError("simulated write failure")

    monkeypatch.setattr(os, "replace", fail)
    r.load("control", lambda a: a.path.read_bytes())
    with pytest.raises(ManifestError, match="simulated"):
        r.save(out)
    assert out.read_bytes() == original
    assert not list(tmp_path.glob(".assets-*"))


def test_invalid_manifest_is_never_an_empty_success(tmp_path: Path, lab: Path):
    out = tmp_path / "manifest.json"
    recorder = capture(lab, out)
    out.write_text(out.read_text().replace("Lab arm", "changed"))
    assert "SHA-256 mismatch" in str(verify_manifest(out, recorder.manager).errors)
    mutations: tuple[Callable[[dict[str, Any]], object], ...] = (
        lambda d: d.update(uses=[]),
        lambda d: d.update(assets=None),
        lambda d: d["assets"].pop(),
        lambda d: d["assets"].append(d["assets"][0]),
        lambda d: d["uses"].append(d["uses"][0]),
        lambda d: d["assets"][0].update(files=[None]),
        lambda d: d["assets"][0].update(files=[]),
        lambda d: d["assets"][0]["files"].append(d["assets"][0]["files"][0]),
        lambda d: d["uses"][0].update(operation="fake"),
        lambda d: d["uses"][0].update(source_sha256={"urdf": "wrong"}),
        lambda d: d["uses"][0].update(
            builder_files=[{"path": "../x", "role": "visual_mesh"}]
        ),
        lambda d: d.update(schema="future"),
    )
    for mutate in mutations:
        data = recorder.manifest()
        mutate(data)
        reseal(data, out)
        assert not verify_manifest(out, recorder.manager).ok
    for text in ("[]", "null", "{", "{}", '{"k":"a","k":"b"}'):
        out.write_text(text)
        assert not verify_manifest(out, recorder.manager).ok
    out.unlink()
    assert not verify_manifest(out, recorder.manager).ok


def test_remote_verification_uses_trusted_registry_offline_only(
    origin: Origin, tmp_path: Path
):
    url = origin.route("/asset?key=private", b"pinned")
    spec = AssetSpec(
        "remote",
        "v1",
        "External",
        "data",
        "object.bin",
        origin="remote",
        source="https://user:password@example.invalid/project?token=hidden",
        files=(AssetFile("object.bin", hashlib.sha256(b"pinned").hexdigest(), (url,)),),
    )
    manager = AssetManager(
        AssetRegistry([spec]), cache=AssetCache(tmp_path / "cache", offline=False)
    )
    r = AssetRecorder(manager)
    r.load("remote", lambda a: a.path.read_bytes())
    out = tmp_path / "manifest.json"
    r.save(out)
    for label in ("password", "hidden", "private"):
        assert label not in out.read_text()
        assert (
            label
            not in (manager.cache.path(spec).parent.parent / "receipt.json").read_text()
        )
    verify_manifest(out, manager).require_match()
    manager.cache.evict(spec)
    assert not verify_manifest(out, manager).ok
    assert len(origin.requests) == 1


@pytest.mark.parametrize(
    "uid", ["panda", "so100", "xarm6_nogripper", "features.xml", "panda.usda"]
)
def test_parse_observes_real_builders(uid: str, tmp_path: Path):
    pytest.importorskip("warp")
    m = AssetManager()
    base = Path(__file__).parents[1] / "assets"
    if uid.endswith(".xml"):
        pytest.importorskip("mujoco")
        m.registry.register(
            AssetSpec(uid, "fixture", "MJCF", "model", uid), root=base / "mjcf"
        )
    if uid.endswith(".usda"):
        pytest.importorskip("pxr.Usd")
        m.registry.register(
            AssetSpec(uid, "fixture", "USD", "model", uid),
            root=base / "usd/converted/panda",
        )
    recorder = AssetRecorder(m)
    result = recorder.parse(uid)
    assert result.data["articulation_builders"]
    use = recorder.manifest()["uses"][0]
    if "." not in uid:
        assert set(use["source_sha256"]) == {"urdf", "srdf"}
        assert use["builder_files"]
    path = tmp_path / "manifest.json"
    recorder.save(path)
    verify_manifest(path, m).require_match()
    if "." not in uid:
        data = recorder.manifest()
        data["uses"][0]["source_sha256"]["urdf"] = "0" * 64
        reseal(data, path)
        assert "different XML bytes" in str(verify_manifest(path, m).errors)


@pytest.mark.slow
@pytest.mark.parametrize("backend", ["newton.steel", "newton.mj_warp"])
def test_real_pickcube_load_and_readback(tmp_path: Path, backend: str):
    pytest.importorskip("newton")
    pytest.importorskip("mujoco_warp")
    from mani_skill.envs import make

    recorder = AssetRecorder()
    env = recorder.build_environment(
        lambda: make("PickCube-v1", physics_backend=backend + ":cpu", obs_mode="none"),
        "panda",
        "table",
    )
    try:
        env.reset(seed=123)
        env.step(None)
        report = recorder.manifest()
        assert [a["id"] for a in report["assets"]] == ["panda", "table"]
        robot, table = report["uses"]
        assert (
            robot["source_sha256"]
            == env.get_runtime_config()["robot_description_sha256"]
        )
        assert len(robot["builder_files"]) == 19
        assert table["builder_files"] == [{"path": "table.glb", "role": "visual_mesh"}]
        assert robot["runtime"]["backend"] == backend
        assert robot["runtime"]["env_id"] == "PickCube-v1"
        with pytest.raises(IntegrityError, match="unaccounted files"):
            recorder.observe_environment(env, "panda")
        with pytest.raises(IntegrityError, match="unaccounted robot"):
            recorder.observe_environment(env, "table")
        assert recorder.manifest() == report
        recorder.observe_environment(env, "panda", "table")
        assert len(recorder.manifest()["uses"]) == 4
        out = tmp_path / "pickcube.json"
        recorder.save(out)
        verify_manifest(out).require_match()
    finally:
        env.close()


def test_unobserved_environment_is_closed_if_owned():
    r = AssetRecorder()

    class Broken:
        closed = False

        def get_runtime_config(self):
            raise RuntimeError("no readback")

        def close(self):
            self.closed = True

    env = Broken()
    with pytest.raises(RuntimeError, match="no readback"):
        r.build_environment(lambda: env, "table")
    assert env.closed
    with pytest.raises(ManifestError):
        r.manifest()
    with pytest.raises(ManifestError):
        r.build_environment(lambda: env)


@pytest.mark.slow
@pytest.mark.parametrize("backend", ["newton.mj_warp", "newton.steel"])
def test_recording_preserves_pickcube_steps_and_rebuilds(backend: str):
    """Compare paired CPU environments at reset, after control and after a scene rebuild."""
    pytest.importorskip("newton")
    pytest.importorskip("mujoco_warp")
    from contextlib import closing

    import numpy as np

    from mani_skill.envs import make

    def create():
        return make(
            "PickCube-v1",
            physics_backend=backend + ":cpu",
            num_envs=2,
            control_mode="pd_joint_delta_pos",
        )

    recorder = AssetRecorder()
    with (
        closing(create()) as expected,
        closing(recorder.build_environment(create, "panda", "table")) as actual,
    ):
        captured = recorder.manifest()
        action = np.full(actual.action_space.shape, 0.025, dtype=np.float32)
        for rebuild in (False, True):
            obs, _ = expected.reset(seed=137, reconfigure=rebuild)
            recorded, _ = actual.reset(seed=137, reconfigure=rebuild)
            np.testing.assert_allclose(recorded, obs, rtol=0, atol=2e-5)
            recorder.observe_environment(actual, "panda", "table")
            report = recorder.manifest()
            assert report["assets"] == captured["assets"]
            assert len(report["uses"]) == 4
            assert {u["runtime"]["backend"] for u in report["uses"]} == {backend}
            for value in (action, None, -action):
                control = expected.step(value)
                measured = actual.step(value)
                for reference, result in zip(control[:2], measured[:2], strict=True):
                    np.testing.assert_allclose(result, reference, rtol=0, atol=2e-5)
                for reference, result in zip(control[2:4], measured[2:4], strict=True):
                    np.testing.assert_array_equal(result, reference)
                assert (
                    actual.scene.physics_sim.sim_time
                    == expected.scene.physics_sim.sim_time
                )
                np.testing.assert_array_equal(
                    actual.elapsed_steps, expected.elapsed_steps
                )
