"""Independent input and impulse checks for SolverSteel and SolverMuJoCo."""

import numpy as np
import pytest

from benchmarks.solver_probe import SOLVERS, trace


@pytest.mark.parametrize("case", ["impact", "pinch"])
def test_probes_use_identical_inputs_and_consistent_force_directions(case):
    info = []
    for name in SOLVERS:
        row, data = trace(case, name, load=0.0)
        info.append(row)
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
