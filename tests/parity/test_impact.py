"""Pin the first unsupported and first loaded ticks independently of PPO."""

from pathlib import Path

import pytest
import warp as wp

from benchmarks.layers.impact import consistent
from benchmarks.scenes.impact import Integrator, free_gap, impact


@pytest.mark.parametrize("integrator", ["implicitfast", "discrete"])
@pytest.mark.parametrize("refresh", [False, True])
@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu_sim)]
)
def test_table_impact(integrator: Integrator, refresh: bool, device: str) -> None:
    if device != "cpu" and not wp.is_cuda_available():
        pytest.skip("requires CUDA")
    result = impact(integrator, refresh, device)
    assert consistent(result)
    assert result.runtime["compiled"]["integrator"] == integrator
    assert result.runtime["collision_refresh_hz"] == (240 if refresh else 60)
    assert result.mass_kg == pytest.approx(0.064)
    assert len(result.direct) == 4
    for i, tick in enumerate(result.direct[:2], 1):
        assert abs(tick.support_impulse_ns) < 1e-6
        assert tick.gap_m == pytest.approx(free_gap(i, 1 / 240), abs=1e-5)
    assert result.direct[0].gap_m > 0 > result.direct[1].gap_m
    assert result.direct[2].support_impulse_ns > 1e-6
    assert result.force_z_n > 0
    assert result.gap_m > free_gap(4, 1 / 240)


def test_impact_report_keeps_numerical_measurements(tmp_path: Path) -> None:
    import json

    from benchmarks.report import main

    report = tmp_path / "cpu.md"
    assert main(["--only", "impact", "--out", str(report)]) == 0
    data = json.loads(report.with_suffix(".json").read_text())
    assert data["suite"] == "quick"
    assert len(data["checks"]) == 4
    assert all(c["status"] == "pass" for c in data["checks"])
    results = data["measurements"]["First impact on a kinematic table"]
    assert len(results) == 4
    for result in results.values():
        assert len(result["direct"]) == 4
        assert result["runtime"]["compiled"]["capacity_check"]
