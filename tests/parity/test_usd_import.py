# Oracles 2 and 3 of the USD import and its consistency check: MS4's import of the
# Newton package's USD files against Newton's own add_usd, and against the poses the
# files give their bodies; and robots converted to USD against their URDF or MJCF.
# Which known differences occur on each file, and how often, is pinned here.

from collections import Counter
from functools import cache
from typing import Any

import numpy as np
import pytest

from benchmarks.layers import usd_import
from benchmarks.tolerances import IMPORT_MODEL, USD_IMPORT

FILES = {file.name: file for file in usd_import.NEWTON_FILES}

EXPECTED: dict[str, dict[str, int]] = {
    "cartpole": {"unbound-friction": 4},
    "ant": {
        "physx-limit-damping-only": 8,
        "unbound-friction": 13,
        "unlimited-effort": 8,
    },
    "humanoid": {
        "unbound-friction": 19,
        "unlimited-effort": 16,
    },
    "pendulum_revolute_vs_d6": {"d6-axes-without-limits": 5, "unlimited-effort": 2},
    "revolute_articulation": {"unbound-friction": 1, "unlimited-effort": 1},
    "four_link_chain_articulation": {"unbound-friction": 3},
    "simple_articulation_with_mesh": {"unbound-friction": 2},
    "cube_cylinder": {"mesh-simplification": 1},
    "cartpole_mjc": {"mjc-actuator": 2, "mjc-default-gap": 5, "world-link": 1},
    "humanoid_mjc": {"merged-axis-order": 8, "mjc-actuator": 42, "mjc-default-gap": 20},
    "boxes_hinged": {"add-usd-orphan-joint": 1},
    "test_geom_box": {"unbound-friction": 1},
    "test_geom_capsule": {"unbound-friction": 1},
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
    original: list[usd_import.Difference] = []
    usd_import.compare_parameters(
        "cartpole", ms4, ms4_q, other, other_q, matched, original
    )
    unchanged = {(d.element, d.quantity, d.ms4, d.add_usd) for d in original}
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

    differences = [
        d
        for d in differences
        if (d.element, d.quantity, d.ms4, d.add_usd) not in unchanged
    ]
    assert {(d.element.split(" ")[0], d.quantity) for d in differences} == {
        ("body", "mass"),
        ("joint", "armature"),
        ("shape", "friction"),
    }
    assert f"body {other.body_label[body]}" in {d.element for d in differences}
    assert all(d.known is None and np.isfinite(d.error) for d in differences)


CROSS = {model.name: model for model in usd_import.CROSS_FORMAT}

CROSS_EXPECTED: dict[str, dict[str, int]] = {
    "panda": {
        "converter-empty-links": 9,
        "converter-names": 1,
        "converter-srdf": 65,
        "converter-urdf-effort": 9,
    },
    "ant": {"converter-names": 1},
    "humanoid": {
        "converter-float-orient": 56,
        "converter-names": 6,
        "converter-weld-filter": 5,
    },
}


@cache
def _cross(name: str) -> usd_import.CrossResult:
    return usd_import.check_cross_format(CROSS[name])


def test_every_converted_robot_is_pinned() -> None:
    assert set(CROSS_EXPECTED) == set(CROSS)


@pytest.mark.parametrize("name", sorted(CROSS))
def test_every_converted_robot_difference_is_a_pinned_known_difference(
    name: str,
) -> None:
    result = _cross(name)
    unexplained = [
        f"{d.element} {d.quantity}" for d in result.differences if not d.known
    ]
    assert not unexplained
    keys = Counter(d.known.key for d in result.differences if d.known)
    assert keys == CROSS_EXPECTED[name]


@pytest.mark.parametrize("name", sorted(CROSS))
def test_converted_robots_move_as_their_source(name: str) -> None:
    result = _cross(name)
    assert len(result.trajectories) == (2 if CROSS[name].contact else 1)
    for trajectory in result.trajectories:
        if name == "humanoid":
            # The converter's rounded orientations (converter-float-orient) move the
            # humanoid's bodies by up to 5e-5, which its trajectories amplify; with
            # A's frames B follows A.
            assert trajectory.deviation > trajectory.tolerance
            assert trajectory.adjusted <= trajectory.tolerance
        else:
            assert trajectory.deviation <= trajectory.tolerance


def test_srdf_pairs_are_the_panda_srdf() -> None:
    pairs = usd_import.srdf_pairs(usd_import.REPO / CROSS["panda"].source)
    # 38 disable_collisions entries, two of them repeated.
    assert len(pairs) == 36
    assert frozenset(("panda_link0", "panda_link1")) in pairs


def test_geom_orientations_compare_up_to_the_shapes_symmetry() -> None:
    rotation = usd_import._rotation()  # pyright: ignore[reportPrivateUsage]
    a = rotation.from_euler("xyz", [0.3, -0.2, 0.5]).as_matrix()

    def turned(axis: str, angle: float) -> Any:
        return a @ rotation.from_euler(axis, angle).as_matrix()

    symmetric = usd_import._symmetric_orientation  # pyright: ignore[reportPrivateUsage]
    capsule, box, plane = usd_import.MJ_CAPSULE, usd_import.MJ_BOX, usd_import.MJ_PLANE
    assert symmetric(capsule, a, turned("x", np.pi)) < 1e-12
    assert symmetric(capsule, a, turned("z", 1.0)) < 1e-12
    assert symmetric(capsule, a, turned("x", 0.1)) > 0.05
    assert symmetric(box, a, turned("y", np.pi)) < 1e-12
    assert symmetric(box, a, turned("z", np.pi / 2)) > 0.5
    assert symmetric(plane, a, turned("z", 0.7)) < 1e-12
    assert symmetric(plane, a, turned("x", 0.1)) > 0.05
