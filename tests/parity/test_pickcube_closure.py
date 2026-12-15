"""Regression checks for the isolated, version-pinned closure diagnostic."""

from importlib.metadata import version
from pathlib import Path

import numpy as np
import pytest
import warp as wp

from benchmarks import pickcube_closure as closure


def test_closure_fixture_is_pinned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert closure._inputs()[-1].shape == (9, 8)
    copy = tmp_path / "changed.json"
    copy.write_text(closure.FILE.read_text().replace('"qpos": [', '"qpos": [1,'))
    monkeypatch.setattr(closure, "FILE", copy)
    with pytest.raises(ValueError, match="unexpected closure input"):
        closure._inputs()


def test_stop_only_intervention_preserves_initial_solve() -> None:
    if any(version(k) != v for k, v in closure.VERSIONS.items()):
        pytest.skip("Closure intervention depends on the pinned Warp kernel ABI")
    original = vars(wp)["launch"]
    result = closure.measure()
    assert vars(wp)["launch"] is original
    cases = result["cases"]
    native = cases["native"]
    assert native == cases["sham"]
    assert len({v["input_sha256"] for v in cases.values()}) == 1
    assert cases["caps"]["iteration_limits"] == [120, 40]
    assert native["iteration_limits"] == [30, 10]
    first = native["decisions"][0]
    other = cases["exclude_table"]["decisions"][0]
    assert first["backend_scale"] == first["applied_scale"] == other["backend_scale"]
    assert other["applied_scale"] > 1000 * first["applied_scale"]
    for key in ("alpha", "tolerance", "full_trace", "table_trace"):
        assert first[key] == other[key]
    for key in ("model_improvement", "gradient", "improvement"):
        np.testing.assert_allclose(
            first[key] / first["applied_scale"],
            other[key] / other["applied_scale"],
            rtol=2e-6,
        )
    for case in cases.values():
        assert np.isfinite(case["residual_n"]) and case["residual_n"] >= 0
        error = (
            case["cube_kg"] * np.array(case["acceleration_m_s2"])
            - case["smooth_n"]
            - case["constraint_n"]
        )
        assert np.linalg.norm(error) == pytest.approx(case["residual_n"])
