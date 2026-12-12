"""Independent input and impulse checks for SolverSteel and SolverMuJoCo."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from benchmarks.solver_probe import SOLVERS, _contact_hashes, _verify_inputs, trace


@pytest.mark.parametrize("case", ["impact", "pinch"])
def test_probes_use_identical_inputs_and_consistent_force_directions(case: str) -> None:
    info: list[dict[str, Any]] = []
    for name in SOLVERS:
        row, data = trace(case, name, load=0.0)
        info.append(row)
        if name != "steel":
            assert row["compiled"]["tolerance"] == pytest.approx(1e-6)
            assert row["compiled"]["warmstart_enabled"]
            assert row["peak_export_error_n"] < 1.0e-5
            np.testing.assert_allclose(
                data["vertical_residual_n"], data["solver_residual_n"], atol=1.0e-5
            )
            assert (
                row["peak_balance_tick"]
                == int(np.argmax(abs(data["vertical_residual_n"]))) + 1
            )
            assert len(data["solver_niter"]) == len(data["command"])
        if case == "impact":
            assert 1 <= row["first_load_tick"] <= 4
            t = row["first_load_tick"] - 1
            # First load resists downward motion. Check impulse rather
            # than assuming a common soft or speculative contact law.
            assert data["force_on_cube"][t, 0, 2] > 0
            assert abs(data["vertical_residual_n"][t]) / 240 < 1e-6
        else:
            assert 0 < row["first_pinch_tick"] < 120
            assert row["first_drop_40mm_tick"] is None
            assert np.min(row["pad_force_n"]) > 0.0
            assert abs(row["down_500ms_mm"]) < 5
    for key in ("initial_sha", "model_sha", "commands_sha", "initial_contacts_sha"):
        assert len({row[key] for row in info}) == 1


@pytest.mark.parametrize("name", ["implicitfast", "discrete"])
def test_probe_rejects_silent_clamp_and_reads_effective_criteria(name: str) -> None:
    with pytest.raises(ValueError, match="MuJoCo Warp compiled"):
        trace("impact", name, solver_tolerance=1e-9)
    result, _ = trace("impact", name, solver_tolerance=1e-5, line_search_iterations=60)
    assert result["compiled"]["tolerance"] == pytest.approx(1e-5)
    assert result["compiled"]["ls_iterations"] == 60


def test_steel_rejects_mujoco_stopping_criteria():
    with pytest.raises(ValueError, match="MuJoCo solver options"):
        trace("impact", "steel", solver_tolerance=1e-9)


def test_contact_hash_diagnoses_only_whole_row_permutations():
    pair = np.array([11, 21, 11], dtype=np.int32)
    point = np.array(
        [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]], dtype=np.float32
    )
    raw, canonical = _contact_hashes([pair, point])
    order = [0, 2, 1]
    moved, reordered = _contact_hashes([pair[order], point[order]])
    assert raw != moved and canonical == reordered
    assert _contact_hashes([pair, point[order]])[1] != canonical
    assert _contact_hashes([pair[:2], point[:2]])[1] != canonical
    assert _contact_hashes([pair[:0], point[:0]])[1] != canonical


def test_contact_order_readback_and_witness_storage():
    info, trace_data = trace("impact", "discrete", ordered_contacts=True)
    assert info["deterministic_contacts"]
    fields = [
        v for k, v in trace_data.items() if k.startswith("initial_rigid_contact_")
    ]
    assert len(fields) == 5
    assert all(len(field) == trace_data["candidate_count"][0] for field in fields)
    assert _contact_hashes(fields) == (
        info["initial_contacts_sha"],
        info["initial_contact_multiset_sha"],
    )


def test_reordered_contacts_are_rejected_even_with_identical_geometry(
    tmp_path: Path,
) -> None:
    before = dict(
        initial_sha="s",
        model_sha="m",
        commands_sha="c",
        initial_contacts_sha="q",
        initial_contact_multiset_sha="f",
    )
    after = {**before, "initial_contacts_sha": "reordered"}
    values = {
        "initial_rigid_contact_shape0": np.array([5, 0]),
        "unverified": np.ones(2),
    }
    with pytest.raises(RuntimeError, match="sorting contacts"):
        _verify_inputs(before, after, values, tmp_path, "case")
    with np.load(tmp_path / "case-rejected.npz") as evidence:
        assert evidence.files == ["initial_rigid_contact_shape0"]
        np.testing.assert_array_equal(evidence[evidence.files[0]], [5, 0])
    after["initial_contact_multiset_sha"] = "changed"
    with pytest.raises(RuntimeError, match="geometry"):
        _verify_inputs(before, after, values, tmp_path, "other")
