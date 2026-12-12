"""Use the public importers and explicit CPU solver probes. No default task edits."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from mani_skill.asset_manager import (
    AssetManager,
    AssetRegistry,
    AssetSpec,
    Reference,
    check_backend,
    parse_model,
    sha256_file,
)

FIXTURES = Path(__file__).parents[1] / "assets"
MJ = "newton.mj_warp"
STEEL = "newton.steel"


def local(path: Path) -> AssetManager:
    spec = AssetSpec("test", "fixture", "Test", "model", path.name)
    return AssetManager(AssetRegistry([spec], local_root=path.parent))


def test_backend_admission_without_side_effects(tmp_path: Path):
    aux = AssetSpec(
        "aux", "a", "surface", "material", "unavailable.bin", backends=(MJ,)
    )
    main = AssetSpec(
        "robot", "b", "body", "robot", "unavailable.urdf", dependencies=(aux.ref,)
    )
    m = AssetManager(AssetRegistry([main, aux], local_root=tmp_path))
    assert check_backend(m, "robot", "other").status == "unsupported"
    result = check_backend(m, "robot", STEEL)
    assert result.status == "excluded" and "aux@a" in result.detail
    assert check_backend(m, "aux", MJ).status == "unsupported"
    assert check_backend(m, "robot", MJ, agent=True).status == "unsupported"
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("uid", "links", "dof"),
    [("panda", 15, 9), ("so100", 9, 6), ("xarm6_nogripper", 9, 6)],
)
def test_robot_files_match_real_loaders(uid: str, links: int, dof: int):
    pytest.importorskip("warp")
    from mani_skill.agents.robots import SO100, Panda, XArm6NoGripper
    from mani_skill.envs.tasks.pick_cube import _TABLE_MODEL_FILE

    m = AssetManager()
    assert m.resolve("table") == Path(_TABLE_MODEL_FILE)
    klass = next(c for c in (Panda, SO100, XArm6NoGripper) if c.uid == uid)
    (graph,) = m.inspect(uid)
    with m.acquire(uid) as (asset,):
        assert klass.urdf_path is not None
        assert asset.path == Path(klass.urdf_path)
        model = parse_model(asset)
        assert model.source_sha256 == {
            "urdf": sha256_file(asset.path),
            "srdf": sha256_file(asset.path.with_suffix(".srdf")),
        }
        (builder,) = model.data["articulation_builders"]
        builder.validate()
        assert len(builder.link_builders) == links
        assert len(builder.movable_joint_names) == dof
        for link in builder.link_builders:
            for records, role in (
                (link.visual_records, "visual_mesh"),
                (link.collision_records, "collision_mesh"),
            ):
                for record in records:
                    name = getattr(record, "filename", None)
                    if name:
                        child = Path(name).relative_to(asset.root).as_posix()
                        assert (
                            Reference(graph.entrypoint, child, role) in graph.references
                        )


def test_urdf_explicit_srdf_and_package_parameter_match_loader(tmp_path: Path):
    pytest.importorskip("warp")
    model = tmp_path / "robot.urdf"
    model.write_text(
        '<robot name="r"><link name="base"><visual><geometry>'
        '<mesh filename="package://pkg/m.stl"/></geometry></visual></link></robot>'
    )
    target = tmp_path / "share/pkg/m.stl"
    target.parent.mkdir(parents=True)
    target.touch()
    (tmp_path / "robot.srdf").write_text("ignored")
    srdf = tmp_path / "custom.srdf"
    srdf.write_text('<robot name="r"/>')
    spec = replace(
        local(model).registry.get("test"), package_dir="share", srdf="custom.srdf"
    )
    m = AssetManager(AssetRegistry([spec], local_root=tmp_path))
    (graph,) = m.inspect("test")
    with m.acquire("test") as (asset,):
        parsed = parse_model(asset)
    (actor,) = parsed.data["actor_builders"]
    assert actor.visual_records[0].filename == str(target)
    assert parsed.source_sha256["srdf"] == sha256_file(srdf)
    assert Reference("robot.urdf", "share/pkg/m.stl", "visual_mesh") in graph.references


@pytest.mark.parametrize(
    "path",
    [
        "mjcf/features.xml",
        "mjcf/ms3/cartpole.xml",
        "usd/converted/panda/panda.usda",
        "usd/converted/ant/ant.usda",
        "usd/converted/humanoid/humanoid.usda",
    ],
)
def test_real_model_parse(path: str):
    pytest.importorskip("warp")
    pytest.importorskip("pxr.Usd" if path.endswith(".usda") else "mujoco")
    m = local(FIXTURES / path)
    with m.acquire("test") as (asset,):
        assert parse_model(asset).data["articulation_builders"]


@pytest.mark.slow
@pytest.mark.parametrize(
    ("uid", "backend", "solver"),
    [
        ("panda", MJ, "SolverMuJoCo"),
        ("panda", STEEL, "SolverSteel"),
        ("xarm6_nogripper", MJ, "SolverMuJoCo"),
        ("so100", STEEL, "SolverSteel"),
        ("table", MJ, "SolverMuJoCo"),
        ("table", STEEL, "SolverSteel"),
    ],
)
def test_real_backend_readback(uid: str, backend: str, solver: str):
    pytest.importorskip("newton")
    pytest.importorskip("mujoco_warp")
    m = AssetManager()
    result = check_backend(m, uid, backend)
    assert result.status == "compiled", result.detail
    assert result.solver == solver
    assert result.tree_sha256 == m.registry.get(uid).tree_sha256


@pytest.mark.slow
@pytest.mark.parametrize(
    ("uid", "backend"),
    [("panda", MJ), ("panda", STEEL), ("so100", MJ), ("xarm6_nogripper", MJ)],
)
def test_agent_check_runs_the_default_controller(uid: str, backend: str):
    pytest.importorskip("newton")
    pytest.importorskip("mujoco_warp")
    check = check_backend(AssetManager(), uid, backend, agent=True)
    assert check.status == "stepped", check.detail
    assert check.solver == ("SolverSteel" if backend == STEEL else "SolverMuJoCo")


@pytest.mark.slow
def test_converted_panda_compiles_on_steel():
    """Joint R2 requires the real solver with no implicit plugin margin."""
    pytest.importorskip("newton")
    pytest.importorskip("pxr.Usd")
    m = local(FIXTURES / "usd/converted/panda/panda.usda")
    (graph,) = m.inspect("test")
    result = check_backend(m, "test", STEEL)
    assert result.status == "compiled", result.detail
    assert result.solver == "SolverSteel"
    assert result.tree_sha256 == graph.tree_sha256


@pytest.mark.slow
@pytest.mark.parametrize(
    ("uid", "backend", "message"),
    [
        ("so100", MJ, "actfrcrange"),
        ("xarm6_nogripper", STEEL, "friction"),
        ("mjcf/features.xml", STEEL, "shape engine parameters"),
    ],
)
def test_probe_surfaces_current_backend_rejections(
    uid: str, backend: str, message: str
):
    """Baseline-specific diagnostics. Revisit if a backend gains support."""
    pytest.importorskip("newton")
    pytest.importorskip("mujoco_warp")
    m = AssetManager()
    if "/" in uid:
        m = local(FIXTURES / uid)
        uid = "test"
    result = check_backend(m, uid, backend)
    assert result.status == "failed"
    assert message in result.detail
    assert not result.solver


def test_package_directory_at_asset_root(tmp_path: Path):
    pytest.importorskip("warp")
    model = tmp_path / "models" / "sample.urdf"
    model.parent.mkdir()
    model.write_text(
        '<robot name="r"><link name="base"><visual><geometry>'
        '<mesh filename="package://pkg/m.stl"/></geometry></visual></link></robot>'
    )
    target = tmp_path / "pkg/m.stl"
    target.parent.mkdir()
    target.touch()
    spec = AssetSpec(
        "nested", "v1", "Nested", "robot", "models/sample.urdf", package_dir="."
    )
    m = AssetManager(AssetRegistry([spec], local_root=tmp_path))
    (graph,) = m.inspect("nested")
    assert graph.references == (
        Reference("models/sample.urdf", "pkg/m.stl", "visual_mesh"),
    )
    with m.acquire("nested") as (asset,):
        result = parse_model(asset)
    (actor,) = result.data["actor_builders"]
    assert actor.visual_records[0].filename == str(target)
