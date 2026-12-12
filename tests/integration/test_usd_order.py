"""Exercise USD loading and solver admission with clean per-process schema registries."""

from __future__ import annotations

import importlib
import os
import subprocess
import sys
from pathlib import Path

import pytest

PANDA = Path(__file__).resolve().parents[1] / "assets/usd/converted/panda/panda.usda"


def _stage(path: Path, attrs: str) -> None:
    """Author a box with the optional Newton API, without registering its plugin."""
    path.write_text(
        f"""#usda 1.0
(
    defaultPrim = "World"
    metersPerUnit = 1
    upAxis = "Z"
)
def Xform "World"
{{
    def Cube "box" (
        prepend apiSchemas = ["PhysicsCollisionAPI", "NewtonCollisionAPI"]
    )
    {{
        double size = 0.1
        {attrs}
    }}
}}
""",
        encoding="utf-8",
    )


def _probe(order: str, folder: Path) -> None:
    """Check composed inputs, mapped parameters and actual Steel admission separately."""
    assert "newton" not in sys.modules
    if order == "newton-first":
        importlib.import_module("newton")
    usd = importlib.import_module("pxr.Usd")
    stage = usd.Stage.Open(str(PANDA))
    assert stage
    if order == "usd-first":
        assert "newton" not in sys.modules
        importlib.import_module("newton")

    from mani_skill.asset_manager import (
        AssetManager,
        AssetRegistry,
        AssetSpec,
        check_backend,
        parse_model,
    )

    def manager(path: Path) -> AssetManager:
        """Resolve only the model and its local dependencies."""
        spec = AssetSpec("fixture", "v1", "Test", "model", path.name)
        return AssetManager(AssetRegistry([spec], local_root=path.parent))

    model = manager(PANDA)
    with model.acquire("fixture") as (asset,):
        data = parse_model(asset).data
        records = [
            record
            for art in data["articulation_builders"]
            for link in art.link_builders
            for record in link.collision_records
        ]
        assert len(records) == 17
        assert all("mujoco:margin" not in r.engine_params for r in records)
    result = check_backend(model, "fixture", "newton.steel")
    assert result.status == "compiled", result.detail
    assert result.solver == "SolverSteel"

    for case, authored, expected in (
        ("absent", "", None),
        ("zero", "float newton:contactMargin = 0", 0.0),
        ("nonzero", "float newton:contactMargin = 0.003", 0.003),
        ("alternate", "double mjc:margin = 0.004", 0.004),
        ("animated", "float newton:contactMargin.timeSamples = {1: 0.03}", None),
        ("blocked", "float newton:contactMargin = None", None),
        ("sentinel", "float newton:contactMargin = -inf", None),
    ):
        path = folder / f"{case}.usda"
        _stage(path, authored)
        model = manager(path)
        with model.acquire("fixture") as (asset,):
            (box,) = parse_model(asset).data["static_actor_builders"]
            (collision,) = box.collision_records
            params = collision.engine_params
        if expected is None:
            assert "mujoco:margin" not in params, (case, params)
        else:
            assert params["mujoco:margin"] == pytest.approx(expected), case
        if case in ("zero", "nonzero"):
            result = check_backend(model, "fixture", "newton.steel")
            assert result.status == "failed" and result.solver is None, result
            assert "mujoco:margin" in result.detail, result


@pytest.mark.slow
@pytest.mark.parametrize("order", ["usd-first", "newton-first"])
def test_optional_schema_order(order: str, tmp_path: Path) -> None:
    """Prevent pytest import order from accidentally fixing a global schema registry."""
    pytest.importorskip("pxr.Usd")
    pytest.importorskip("newton")
    script = Path(__file__).resolve()
    subprocess.run(
        [sys.executable, str(script), order, str(tmp_path)],
        cwd=script.parents[2],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        check=True,
    )


if __name__ == "__main__":
    _probe(sys.argv[1], Path(sys.argv[2]))
