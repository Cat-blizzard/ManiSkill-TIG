"""Use the public importers and explicit CPU solver probes. No default task edits."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from mani_skill.asset_manager import (
    AssetManager,
    AssetRef,
    AssetRegistry,
    AssetSpec,
    IntegrityError,
    Reference,
    check_backend,
    integration,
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
    result = check_backend(m, "robot", STEEL, evidence=True)
    assert result.evidence is not None and result.evidence.stage == "admission"
    assert result.evidence.inspected_tree_sha256 is None
    assert result.evidence.parsed_collisions is None
    assert result.evidence.scene_compile == "not_called"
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
    result = check_backend(m, uid, backend, evidence=True)
    assert result.status == "compiled", result.detail
    assert result.solver == solver
    assert result.tree_sha256 == m.registry.get(uid).tree_sha256
    trace = result.evidence
    assert trace is not None and trace.stage == "complete"
    assert trace.reported_solver == solver and trace.model_device == "cpu"
    assert trace.scene_compile == "returned"
    assert trace.inspected_tree_sha256 == result.tree_sha256
    path = m.resolve(uid)
    assert trace.entrypoint_sha256 == sha256_file(path)
    if uid == "table":
        assert trace.parsed_collisions is None and trace.source_sha256 is None
    else:
        assert trace.parsed_collisions
        assert trace.source_sha256 == {
            "urdf": trace.entrypoint_sha256,
            "srdf": sha256_file(path.with_suffix(".srdf")),
        }


@pytest.mark.slow
@pytest.mark.parametrize(
    ("uid", "backend"),
    [("panda", MJ), ("panda", STEEL), ("so100", MJ), ("xarm6_nogripper", MJ)],
)
def test_agent_check_runs_the_default_controller(uid: str, backend: str):
    pytest.importorskip("newton")
    pytest.importorskip("mujoco_warp")
    check = check_backend(AssetManager(), uid, backend, agent=True, evidence=True)
    assert check.status == "stepped", check.detail
    trace = check.evidence
    assert trace is not None and trace.source_sha256
    assert trace.source_sha256["urdf"] == trace.entrypoint_sha256
    assert trace.parsed_collisions is None and trace.scene_compile == "unknown"
    assert trace.reported_solver == check.solver and trace.model_device == "cpu"
    assert check.solver == ("SolverSteel" if backend == STEEL else "SolverMuJoCo")


@pytest.mark.slow
def test_converted_panda_compiles_on_steel():
    """Joint R2 requires the real solver with no implicit plugin margin."""
    pytest.importorskip("newton")
    pytest.importorskip("pxr.Usd")
    m = local(FIXTURES / "usd/converted/panda/panda.usda")
    (graph,) = m.inspect("test")
    result = check_backend(m, "test", STEEL, evidence=True)
    assert result.status == "compiled", result.detail
    assert result.solver == "SolverSteel"
    assert result.tree_sha256 == graph.tree_sha256
    trace = result.evidence
    assert trace is not None and trace.inspected_tree_sha256 == graph.tree_sha256
    assert trace.entrypoint == graph.entrypoint
    assert trace.entrypoint_sha256 == sha256_file(m.resolve("test"))
    assert trace.source_sha256 is None  # USD has no parser-owned read receipts.
    assert trace.scene_compile == "returned" and trace.model_device == "cpu"
    rows = trace.parsed_collisions
    assert rows is not None and len(rows) == 17
    assert all(row["engine_params"] == {} for row in rows)
    keys = {(r["group"], r["builder"], r["link"], r["part"]) for r in rows}
    assert len(keys) == len(rows)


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
    result = check_backend(m, uid, backend, evidence=True)
    assert result.status == "failed"
    assert message in result.detail
    assert result.solver is None and result.tree_sha256 is None
    trace = result.evidence
    assert (
        trace is not None
        and trace.reported_solver is None
        and trace.model_device is None
    )
    assert trace.inspected_tree_sha256 == m.inspect(uid)[-1].tree_sha256
    assert trace.parsed_collisions
    if backend == MJ:
        assert trace.stage == "compile" and trace.scene_compile == "raised"
    else:
        assert trace.stage == "build" and trace.scene_compile == "not_called"
    if uid == "test":
        assert trace.source_sha256 is None
        # A static builder fails before the dynamic ball is submitted to Steel.
        # The loader had already parsed both. Never infer which shape was rejected.
        (ball,) = [r for r in trace.parsed_collisions if r["name"] == "ball_geom"]
        assert ball["group"] == "actor_builders" and ball["link"] is None
        assert ball["engine_params"]["mujoco:margin"] == 0.002
        assert ball["engine_params"]["mujoco:gap"] == 0.001
        assert ball["engine_params"]["mujoco:solref"] == [0.01, 1.0]
        assert ball["parameter_origin"] == "unknown"
    else:
        assert (
            trace.source_sha256
            and trace.source_sha256["urdf"] == trace.entrypoint_sha256
        )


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


@pytest.mark.parametrize(
    ("failure", "status"), [(ImportError, "unavailable"), (ValueError, "failed")]
)
def test_parser_failure_does_not_imply_backend_rejection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: type[Exception],
    status: str,
):
    pytest.importorskip("newton")
    model = tmp_path / "model.xml"
    model.write_text("<mujoco/>")
    m = local(model)

    def fail(*args: object, **kwargs: object) -> None:
        # A message is not evidence of a particular execution stage.
        raise failure("Steel cannot apply shape engine parameters")

    monkeypatch.setattr(integration, "parse_model", fail)
    result = check_backend(m, "test", STEEL, evidence=True)
    assert result.status == status and result.tree_sha256 is None
    trace = result.evidence
    assert trace is not None and trace.stage == "parse"
    assert trace.entrypoint_sha256 == sha256_file(model)
    assert trace.source_sha256 is None and trace.parsed_collisions is None
    assert trace.scene_compile == "not_called" and trace.reported_solver is None


def test_rejected_probe_rechecks_unpinned_dependencies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    pytest.importorskip("newton")
    model = tmp_path / "model.xml"
    model.write_text('<mujoco><include file="part.xml"/></mujoco>')
    part = tmp_path / "part.xml"
    part.write_text("<mujocoinclude/>")

    def change(*args: object, **kwargs: object) -> None:
        part.write_text("<mujocoinclude> </mujocoinclude>")
        raise ValueError("parse failed")

    monkeypatch.setattr(integration, "parse_model", change)
    with pytest.raises(IntegrityError, match="resources changed"):
        check_backend(local(model), "test", STEEL, evidence=True)


def test_collision_evidence_preserves_unknowns_and_detaches_values():
    class Opaque:
        def __repr__(self) -> str:
            raise AssertionError(
                "diagnostics may not invent a value by string conversion"
            )

    vector = [0.1, 0.2]
    params: dict[str, object] = {
        "zero": 0,
        "pair": vector,
        "opaque": Opaque(),
        "bad": float("inf"),
        "bad_pair": (1.0, float("nan")),
    }
    a = SimpleNamespace(name="same", engine_params=params)
    b = SimpleNamespace(name="same", engine_params={})
    c = SimpleNamespace(name="same")
    link = SimpleNamespace(collision_records=[a, b, c])
    parsed = integration.ParsedModel(
        AssetRef("example", "one"), {"actor_builders": [link]}, {}
    )
    rows = integration._collisions(parsed)
    vector.clear()
    assert rows and [row["part"] for row in rows] == [0, 1, 2]
    assert rows[0]["engine_params"] == {
        "zero": 0,
        "pair": [0.1, 0.2],
        "opaque": None,
        "bad": None,
        "bad_pair": None,
    }
    assert rows[1]["engine_params"] == {}
    assert rows[2]["engine_params"] is None
    assert all(row["parameter_origin"] == "unknown" for row in rows)
    json.dumps(rows, allow_nan=False)
    link.collision_records.clear()
    assert integration._collisions(parsed) == ()
    del link.collision_records
    assert integration._collisions(parsed) is None


@pytest.mark.slow
@pytest.mark.parametrize("stage", ["readback", "close"])
def test_compile_return_is_distinct_from_probe_success(
    monkeypatch: pytest.MonkeyPatch, stage: str
):
    pytest.importorskip("newton")
    from mani_skill.sim.newton.sim import NewtonSim

    original_close = NewtonSim.close
    closed: list[NewtonSim] = []

    def close(sim: NewtonSim) -> None:
        original_close(sim)
        closed.append(sim)
        if stage == "close":
            raise RuntimeError("close failed")

    monkeypatch.setattr(NewtonSim, "close", close)
    if stage == "readback":

        def wrong_solver(sim: NewtonSim) -> dict[str, dict[str, str]]:
            return {
                "compiled": {"model_device": "cpu", "solver_implementation": "Other"}
            }

        monkeypatch.setattr(NewtonSim, "get_runtime_config", wrong_solver)
    result = check_backend(AssetManager(), "table", STEEL, evidence=True)
    assert result.status == "failed" and result.solver is None
    assert len(closed) == 1
    trace = result.evidence
    assert trace is not None and trace.stage == stage
    assert trace.scene_compile == "returned"
    assert trace.reported_solver == ("Other" if stage == "readback" else "SolverSteel")
    assert trace.model_device == "cpu"
