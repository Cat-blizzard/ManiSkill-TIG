# Oracle 2 of the USD import and its consistency check: MS4's import of the Newton
# package's USD files against Newton's own add_usd, and against the poses the files
# give their bodies. Which known differences occur on each file, and how often, is
# pinned here.

from collections import Counter
from functools import cache

import numpy as np
import pytest

from benchmarks.layers import usd_import
from benchmarks.tolerances import IMPORT_MODEL, USD_IMPORT

FILES = {file.name: file for file in usd_import.NEWTON_FILES}

EXPECTED: dict[str, dict[str, int]] = {
    "cartpole": {},
    "ant": {"physx-soft-limit": 8, "unlimited-effort": 8},
    "humanoid": {"physx-soft-limit": 32, "unlimited-effort": 16},
    "pendulum_revolute_vs_d6": {"d6-axes-without-limits": 5, "unlimited-effort": 2},
    "revolute_articulation": {"unlimited-effort": 1},
    "four_link_chain_articulation": {},
    "simple_articulation_with_mesh": {},
    "cube_cylinder": {"mesh-simplification": 1},
    "cartpole_mjc": {"mjc-actuator": 2, "mjc-default-gap": 5, "world-link": 1},
    "humanoid_mjc": {"merged-axis-order": 8, "mjc-actuator": 42, "mjc-default-gap": 20},
    "boxes_hinged": {"add-usd-orphan-joint": 1},
    "test_geom_box": {"actor-inertia": 1},
    "test_geom_capsule": {"actor-inertia": 1},
}

# Counts (bodies, joints, coordinates, collision shapes) that differ, and why: the
# world link of cartpole_mjc, the D6 axes add_usd locks and the file add_usd rejects.
STRUCTURE: dict[str, set[str]] = {
    "cartpole_mjc": {"bodies", "joints"},
    "pendulum_revolute_vs_d6": {"coordinates"},
    "boxes_hinged": {"bodies", "joints", "coordinates", "collision shapes"},
}

# Files whose own joint frames do not meet at rest, so that no importer can place
# their bodies where the file does.
INCONSISTENT_FILES = {"four_link_chain_articulation", "humanoid"}


@cache
def _result(name: str) -> usd_import.FileResult:
    return usd_import.check_file(FILES[name])


def test_every_file_is_pinned() -> None:
    assert set(EXPECTED) == set(FILES)


@pytest.mark.parametrize("name", sorted(FILES))
def test_every_difference_is_a_pinned_known_difference(name: str) -> None:
    result = _result(name)
    unexplained = [
        f"{d.element} {d.quantity}" for d in result.differences if not d.known
    ]
    assert not unexplained
    assert Counter(d.known.key for d in result.differences if d.known) == EXPECTED[name]


@pytest.mark.parametrize("name", sorted(FILES))
def test_structure_matches_add_usd(name: str) -> None:
    structure = _result(name).structure
    different = {key for key, (ours, theirs) in structure.items() if ours != theirs}
    assert different == STRUCTURE.get(name, set())


@pytest.mark.parametrize("name", sorted(FILES))
def test_bodies_are_where_the_file_puts_them(name: str) -> None:
    result = _result(name)
    tolerance = USD_IMPORT["consistency"].value
    if name in INCONSISTENT_FILES:
        assert result.file_mismatch > tolerance
    else:
        assert result.file_mismatch <= tolerance
        assert result.consistency <= tolerance, result.consistency_body


@pytest.mark.parametrize("name", sorted(FILES))
def test_forward_kinematics_with_one_axis_of_each_joint_moving(name: str) -> None:
    result = _result(name)
    tolerance = IMPORT_MODEL["pose"].value
    assert result.fk_one_per_joint <= tolerance
    # Only the order of merged joints' axes differs when they all move.
    if name != "humanoid_mjc":
        assert result.fk <= tolerance


def test_the_parameter_comparison_finds_a_changed_parameter() -> None:
    path = FILES["cartpole"].path()
    built = usd_import.build_ms4(path)
    other = usd_import.build_add_usd(path)
    ms4 = built.model
    ms4_q, other_q = usd_import.reference_q(ms4), usd_import.reference_q(other)
    matched = usd_import.match("cartpole", ms4, ms4_q, other, other_q, [])
    body, chain = next(iter(matched.bodies.items()))
    _, ours, _ = next(iter(matched.dofs.values()))
    ours_shape = next(iter(matched.shapes.values()))
    for array, index, scale in (
        (ms4.body_mass, chain[-1], 1.01),
        (ms4.joint_armature, ours.dof, 1.01),
        (ms4.shape_material_mu, ours_shape, 1.01),
    ):
        values = array.numpy()
        values[index] = values[index] * scale + 1e-3
        array.assign(values)
    differences: list[usd_import.Difference] = []
    usd_import.compare_parameters(
        "cartpole", ms4, ms4_q, other, other_q, matched, differences
    )
    built.sim.close()

    assert {(d.element.split(" ")[0], d.quantity) for d in differences} == {
        ("body", "mass"),
        ("joint", "armature"),
        ("shape", "friction"),
    }
    assert f"body {other.body_label[body]}" in {d.element for d in differences}
    assert all(d.known is None and np.isfinite(d.error) for d in differences)
