# The MJCF import checks of benchmarks/layers/mjcf_import.py on models of MuJoCo
# Menagerie, downloaded at a pinned commit (benchmarks/common/menagerie.py). Deselected
# unless pytest runs with --menagerie (see tests/conftest.py); not part of CI.

from collections import Counter
from functools import cache

import pytest

from benchmarks.layers import mjcf_import
from benchmarks.tolerances import IMPORT_MODEL, IMPORT_RECORDS

pytestmark = pytest.mark.menagerie

MODELS = {model.name: model for model in mjcf_import.MENAGERIE_MODELS}

EXPECTED: dict[str, dict[str, dict[str, int]]] = {
    "menagerie panda": {
        "MS4": {"mimic-solver": 2},
        "add_mjcf": {"default-gap": 23, "welded-parent-filter": 13},
    },
    "menagerie ur5e": {"MS4": {}, "add_mjcf": {"default-gap": 9}},
}
"""Known difference -> number of differences it explains, per model and importer."""


@cache
def _result(name: str) -> mjcf_import.ModelResult:
    return mjcf_import.check_model(MODELS[name], "menagerie")


def test_every_menagerie_model_is_pinned() -> None:
    assert set(EXPECTED) == set(MODELS)


@pytest.mark.parametrize("name", sorted(MODELS))
def test_menagerie_records_and_kinematics_match_mujoco(name: str) -> None:
    result = _result(name)
    assert result.oracle1 <= IMPORT_RECORDS["pose"].value
    assert result.fk["MS4"] <= IMPORT_MODEL["pose"].value


@pytest.mark.parametrize("name", sorted(MODELS))
def test_menagerie_differences_are_pinned_known_differences(name: str) -> None:
    result = _result(name)
    for importer, expected in EXPECTED[name].items():
        found = [d for d in result.differences if d.importer == importer]
        unexplained = [f"{d.element} {d.quantity}" for d in found if d.known is None]
        assert not unexplained, f"{importer}: {unexplained}"
        assert Counter(d.known.key for d in found if d.known) == expected, importer


@pytest.mark.parametrize("name", sorted(MODELS))
def test_menagerie_ms4_trajectories_match_mujoco(name: str) -> None:
    trajectories = [t for t in _result(name).trajectories if t.importer == "MS4"]
    assert len(trajectories) == 2
    for trajectory in trajectories:
        assert trajectory.adjusted <= trajectory.tolerance, trajectory
