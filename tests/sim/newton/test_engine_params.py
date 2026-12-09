# Verifies that the mujoco: engine parameters of collision and joint records reach the
# MuJoCo model, that a parameter left out keeps Newton's own value, and that unknown keys
# and malformed values are rejected while other namespaces are ignored.

from typing import Any

import numpy as np
import pytest

from mani_skill.envs.scene import ManiSkillScene
from mani_skill.sim.core.builders.articulation import ArticulationBuilder
from mani_skill.sim.core.builders.records import (
    BoxCollisionRecord,
    FixedJointRecord,
    JointAxisRecord,
    MultiAxisJointRecord,
    RevoluteJointRecord,
)
from mani_skill.sim.newton.builders.actor import SOLREF_MODE_RAW
from mani_skill.sim.newton.sim import NewtonSim

# key: (value, mjw_model field, value of that field as a flat array)
SHAPE_PARAMS: dict[str, tuple[Any, str, list[float]]] = {
    "mujoco:condim": (1, "geom_condim", [1]),
    "mujoco:solref": ((0.05, 0.8), "geom_solref", [0.05, 0.8]),
    "mujoco:solimp": (
        (0.8, 0.9, 0.002, 0.4, 3.0),
        "geom_solimp",
        [0.8, 0.9, 0.002, 0.4, 3.0],
    ),
    "mujoco:margin": (0.01, "geom_margin", [0.01]),
    "mujoco:gap": (0.005, "geom_gap", [0.005]),
}
FRICTION_PARAMS = {
    "mujoco:friction_torsional": (0.02, 1),
    "mujoco:friction_rolling": (0.003, 2),
}
"""Key: (value, column of geom_friction)."""


def _solver(sim: NewtonSim) -> Any:
    return sim._solver  # pyright: ignore[reportPrivateUsage]


def _flat(sim: NewtonSim, field: str) -> np.ndarray:
    return np.asarray(
        getattr(_solver(sim).mjw_model, field).numpy(), dtype=np.float64
    ).reshape(-1)


def _box_sim(engine_params: dict[str, object]) -> NewtonSim:
    sim = NewtonSim()
    scene = ManiSkillScene(physics_sim=sim, render_sim=sim)
    builder = scene.create_actor_builder()
    builder.collision_records.append(
        BoxCollisionRecord(half_size=(0.1, 0.1, 0.1), engine_params=engine_params)
    )
    builder.build("box")
    sim.compile_physical_scene()
    return sim


def test_solref_mode_raw_is_newtons_value() -> None:
    from newton._src.solvers.mujoco import constants

    assert SOLREF_MODE_RAW == constants.SOLREF_MODE_RAW


@pytest.mark.parametrize("key", list(SHAPE_PARAMS))
def test_shape_parameters_reach_mujoco(key: str) -> None:
    value, field, expected = SHAPE_PARAMS[key]
    default = _flat(_box_sim({}), field)
    passed = _flat(_box_sim({key: value}), field)
    assert not np.allclose(default, expected, rtol=1e-6, atol=0.0)
    np.testing.assert_allclose(passed, expected, rtol=1e-6)


@pytest.mark.parametrize("key", list(FRICTION_PARAMS))
def test_friction_parameters_reach_mujoco(key: str) -> None:
    value, column = FRICTION_PARAMS[key]
    default = _flat(_box_sim({}), "geom_friction")
    passed = _flat(_box_sim({key: value}), "geom_friction")
    assert default[column] != pytest.approx(value)
    assert passed[column] == pytest.approx(value, rel=1e-6)
    others = [index for index in range(3) if index != column]
    np.testing.assert_array_equal(passed[others], default[others])


def _hinge_sim(joint: Any) -> NewtonSim:
    sim = NewtonSim()
    scene = ManiSkillScene(physics_sim=sim, render_sim=sim)
    builder = scene.create_articulation_builder()
    base = builder.create_link_builder()
    base.set_name("base").set_mass_and_inertia(1.0, inertia=(0.1, 0.1, 0.1))
    link = builder.create_link_builder(base)
    link.set_name("arm").set_mass_and_inertia(1.0, inertia=(0.1, 0.1, 0.1))
    link.set_joint_properties(joint)
    builder.build("arm", fix_root_link=True)
    sim.compile_physical_scene()
    return sim


SOLREFLIMIT = (0.05, 0.9)
SOLIMPLIMIT = (0.8, 0.9, 0.002, 0.4, 3.0)


def test_joint_limit_parameters_reach_mujoco() -> None:
    plain = _hinge_sim(RevoluteJointRecord(name="hinge", limits=(-1.0, 1.0)))
    passed = _hinge_sim(
        RevoluteJointRecord(
            name="hinge",
            limits=(-1.0, 1.0),
            engine_params={
                "mujoco:solreflimit": SOLREFLIMIT,
                "mujoco:solimplimit": SOLIMPLIMIT,
            },
        )
    )
    assert not np.allclose(_flat(plain, "jnt_solref"), SOLREFLIMIT)
    assert not np.allclose(_flat(plain, "jnt_solimp"), SOLIMPLIMIT)
    np.testing.assert_allclose(_flat(passed, "jnt_solref"), SOLREFLIMIT, rtol=1e-6)
    np.testing.assert_allclose(_flat(passed, "jnt_solimp"), SOLIMPLIMIT, rtol=1e-6)


def test_joint_limit_margin_reaches_mujoco() -> None:
    plain = _hinge_sim(RevoluteJointRecord(name="hinge", limits=(-1.0, 1.0)))
    passed = _hinge_sim(
        RevoluteJointRecord(
            name="hinge",
            limits=(-1.0, 1.0),
            engine_params={"mujoco:limit_margin": 0.05},
        )
    )
    assert not np.allclose(_flat(plain, "jnt_margin"), 0.05)
    np.testing.assert_allclose(_flat(passed, "jnt_margin"), 0.05, rtol=1e-6)
    with pytest.raises(ValueError, match="non-negative"):
        _hinge_sim(
            RevoluteJointRecord(
                name="hinge",
                limits=(-1.0, 1.0),
                engine_params={"mujoco:limit_margin": -0.05},
            )
        )


def test_multi_axis_joint_parameters_are_per_axis() -> None:
    def joint(params: dict[str, object]) -> MultiAxisJointRecord:
        return MultiAxisJointRecord(
            name="d6",
            axes=(
                JointAxisRecord(
                    name="x", kind="revolute", axis=(1.0, 0.0, 0.0), limits=(-1.0, 1.0)
                ),
                JointAxisRecord(
                    name="y",
                    kind="revolute",
                    axis=(0.0, 1.0, 0.0),
                    limits=(-1.0, 1.0),
                    engine_params=params,
                ),
            ),
        )

    plain = _flat(_hinge_sim(joint({})), "jnt_solref").reshape(2, 2)
    passed = _flat(_hinge_sim(joint({"mujoco:solreflimit": SOLREFLIMIT})), "jnt_solref")
    passed = passed.reshape(2, 2)
    np.testing.assert_array_equal(passed[0], plain[0])
    np.testing.assert_allclose(passed[1], SOLREFLIMIT, rtol=1e-6)


@pytest.mark.parametrize(
    "params",
    [
        {"mujoco:unknown": 1.0},
        {"mujoco:condim": 2},
        {"mujoco:solref": (0.02, 1.0, 0.0)},
        {"mujoco:margin": -0.1},
    ],
    ids=["unknown", "condim", "solref_size", "negative_margin"],
)
def test_malformed_shape_parameters_are_rejected(params: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        _box_sim(params)


def test_unknown_joint_parameter_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown MuJoCo parameter"):
        _hinge_sim(
            RevoluteJointRecord(
                name="hinge",
                limits=(-1.0, 1.0),
                engine_params={"mujoco:solref": (0.02, 1.0)},
            )
        )


def test_other_namespaces_are_ignored() -> None:
    default = _flat(_box_sim({}), "geom_solref")
    other = _flat(_box_sim({"physx:contact_offset": 0.02}), "geom_solref")
    np.testing.assert_array_equal(other, default)


def test_joint_without_degree_of_freedom_rejects_engine_parameters() -> None:
    builder = ArticulationBuilder()
    root = builder.create_link_builder()
    root.set_name("root")
    child = builder.create_link_builder(root)
    child.set_name("child").set_joint_properties(
        FixedJointRecord(name="weld", engine_params={"mujoco:solreflimit": SOLREFLIMIT})
    )
    with pytest.raises(ValueError, match="no degree of freedom but has engine"):
        builder.validate()
