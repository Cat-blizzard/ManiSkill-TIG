# Oracles 1 to 3 of the MJCF import: the records, Newton's forward kinematics, and the
# MjModels SolverMuJoCo builds from MS4's and from Newton's own importer against the
# MjModel MuJoCo compiles, on every import model. Which known differences occur, and
# how often, is pinned here.

from collections import Counter
from functools import cache
from typing import Any

import numpy as np
import pytest

from benchmarks.layers import mjcf_import
from benchmarks.tolerances import IMPORT_MODEL, IMPORT_RECORDS

MODELS = {model.name: model for model in mjcf_import.MODELS}
FEATURES = MODELS["features"]

EXPECTED: dict[str, dict[str, dict[str, int]]] = {
    "features": {
        "MS4": {"effort-drive": 1, "parent-filter": 2, "welded-to-world": 2},
        "add_mjcf": {
            "default-gap": 14,
            "merged-joints": 2,
            "parent-filter": 2,
            "welded-to-world": 1,
        },
    },
    "newton tabletop": {"MS4": {}, "add_mjcf": {"default-gap": 23}},
    "newton nv_ant": {"MS4": {"effort-drive": 8}, "add_mjcf": {"default-gap": 14}},
    "newton nv_humanoid": {
        "MS4": {"effort-drive": 21, "free-joint-settings": 1},
        "add_mjcf": {"default-gap": 20, "free-joint-settings": 1},
    },
    "newton exclude": {
        "MS4": {"cross-entity-exclude": 4},
        "add_mjcf": {"default-gap": 5},
    },
    "newton exclude hyphen": {
        "MS4": {"cross-entity-exclude": 4},
        "add_mjcf": {"default-gap": 5},
    },
    "ms3 ant": {"MS4": {"effort-drive": 8}, "add_mjcf": {"default-gap": 14}},
    "ms3 cartpole": {"MS4": {"effort-drive": 1}, "add_mjcf": {"default-gap": 5}},
    "ms3 hopper": {
        "MS4": {"effort-drive": 4},
        "add_mjcf": {"default-gap": 8, "welded-parent-filter": 1},
    },
    "ms3 humanoid": {
        "MS4": {"effort-drive": 21},
        "add_mjcf": {
            "default-gap": 20,
            "merged-joints": 2,
            "welded-parent-filter": 5,
        },
    },
    "newton constraints": {
        "MS4": {"effort-drive": 2, "skipped-structural": 1},
        "add_mjcf": {
            "box-fromto": 66,
            "default-gap": 12,
            "parent-filter": 1,
            "position-gear": 1,
        },
    },
}


@cache
def _result(name: str) -> mjcf_import.ModelResult:
    return mjcf_import.check_model(MODELS[name])


def test_every_import_model_is_pinned() -> None:
    assert set(EXPECTED) == set(MODELS)


@pytest.mark.parametrize("name", sorted(MODELS))
def test_records_and_newton_kinematics_match_mujoco(name: str) -> None:
    result = _result(name)
    assert result.oracle1 <= IMPORT_RECORDS["pose"].value
    assert result.fk["MS4"] <= IMPORT_MODEL["pose"].value


@pytest.mark.parametrize("name", sorted(MODELS))
def test_every_parameter_difference_is_a_pinned_known_difference(name: str) -> None:
    result = _result(name)
    for importer, expected in EXPECTED[name].items():
        found = [d for d in result.differences if d.importer == importer]
        unexplained = [f"{d.element} {d.quantity}" for d in found if d.known is None]
        assert not unexplained, f"{importer}: {unexplained}"
        assert Counter(d.known.key for d in found if d.known) == expected, importer


@pytest.mark.parametrize("name", sorted(MODELS))
def test_ms4_trajectories_match_mujoco_once_the_adjustments_are_applied(
    name: str,
) -> None:
    model = MODELS[name]
    trajectories = [t for t in _result(name).trajectories if t.importer == "MS4"]
    assert len(trajectories) == (2 if model.trajectories else 0)
    for trajectory in trajectories:
        assert trajectory.adjusted <= trajectory.tolerance, trajectory


def test_the_parameter_comparison_finds_a_changed_parameter() -> None:
    m0 = mjcf_import.compile_original(FEATURES)
    converted, sim, _ = mjcf_import.ms4_converted(FEATURES, m0)
    m = converted.model
    elbow = converted.joints[int(m0.joint("elbow").id)]
    m.dof_damping[int(m.jnt_dofadr[elbow])] *= 1.01
    m.body_mass[converted.bodies[int(m0.body("hip").id)][-1]] *= 1.01
    m.geom_friction[converted.geoms[int(m0.geom("bob").id)]][0] *= 1.01
    differences = mjcf_import.compare_parameters(FEATURES.name, m0, converted)
    sim.close()

    assert {(d.element, d.quantity) for d in differences if d.known is None} == {
        ("joint elbow", "damping"),
        ("body hip", "mass"),
        ("geom bob", "friction"),
    }


@pytest.mark.parametrize("name", ["features", "newton nv_ant", "newton exclude"])
def test_mujoco_pairs_are_the_pairs_mujoco_detects(name: str) -> None:
    mujoco: Any = mjcf_import._mujoco()  # pyright: ignore[reportPrivateUsage]
    m0 = mjcf_import.compile_original(MODELS[name])
    # With a huge margin every pair that passes the filters is a contact, except
    # plane-plane pairs, which MuJoCo never collides, and distant box-box pairs, which
    # its box-box test does not report even within the margin.
    spec = mujoco.MjSpec.from_file(str(MODELS[name].path()))
    for sensor in list(spec.sensors):
        spec.delete(sensor)
    for geom in spec.geoms:
        geom.margin = 100.0
    spec.memory = 1 << 28
    m = spec.compile()
    data = mujoco.MjData(m)
    mujoco.mj_forward(m, data)
    skipped = {int(mujoco.mjtGeom.mjGEOM_PLANE), int(mujoco.mjtGeom.mjGEOM_BOX)}

    def kept(pair: frozenset[int]) -> bool:
        types = {int(m0.geom_type[g]) for g in pair}
        return not (len(types) == 1 and types <= skipped)

    detected = {
        pair
        for pair in (
            frozenset((int(c.geom1), int(c.geom2))) for c in data.contact[: data.ncon]
        )
        if kept(pair)
    }
    assert detected == {p for p in mjcf_import.mujoco_pairs(m0) if kept(p)}


def test_parent_filtering_excludes_the_pairs_newton_filters() -> None:
    m0 = mjcf_import.compile_original(FEATURES)
    filtered = mjcf_import.parent_filtered(FEATURES.path(), m0)

    pairs = {
        frozenset(
            (filtered.body(int(s) >> 16).name, filtered.body(int(s) & 0xFFFF).name)
        )
        for s in filtered.exclude_signature
    }
    assert pairs == {
        frozenset(("base", "hip")),
        frozenset(("base", "upper")),
        frozenset(("base", "sled")),
    }


def test_who_is_right_names_the_importer_that_matches_mujoco() -> None:
    def difference(importer: str, element: str) -> mjcf_import.Difference:
        return mjcf_import.Difference(importer, "m", element, "q", "0", "1", 1.0, 0.0)

    rows = mjcf_import.who_is_right(
        [
            difference("MS4", "a"),
            difference("add_mjcf", "b"),
            difference("MS4", "c"),
            difference("add_mjcf", "c"),
        ]
    )
    assert rows == [
        ("m", "a", "q", "add_mjcf"),
        ("m", "b", "q", "MS4"),
        ("m", "c", "q", "neither"),
    ]


def test_trajectory_checks_every_mapped_element_at_every_frame() -> None:
    source = np.zeros((2, 2, 3)), np.zeros((2, 2))
    target = source[0].copy(), source[1].copy()
    mapping = mjcf_import._Run(None, [], [0, -1], [0, -1])
    target[0][:, 1] = np.nan  # an explicitly unmapped body
    target[1][:, 1] = np.nan  # an explicitly unmapped joint
    assert mjcf_import._deviation(source, target, mapping) == 0.0
    target[1][1, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite joint position at step 1"):
        mjcf_import._deviation(source, target, mapping)
    target[0][1, 0] = np.inf
    with pytest.raises(ValueError, match="non-finite body position at step 1"):
        mjcf_import._deviation(source, target, mapping)
