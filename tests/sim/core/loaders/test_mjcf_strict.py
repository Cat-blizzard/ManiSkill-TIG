# Checks how the MJCF loader treats elements it does not import: those that change the
# mechanism raise in strict mode and are skipped with a warning otherwise; those that do
# not are skipped with one warning each; sensors are dropped before compiling.

import logging
from pathlib import Path

import pytest

from mani_skill.sim.core.builders.records import FixedJointRecord
from mani_skill.sim.core.loaders.mjcf import MJCFLoader

ARM = """
<body name="arm" pos="0 0 1">
  <joint name="hinge" axis="0 1 0" range="-1 1"/>
  <geom name="arm_geom" type="capsule" fromto="0 0 0 0 0 -0.3" size="0.02"/>
  <site name="tip" pos="0 0 -0.3"/>
  <body name="hand" pos="0 0 -0.3">
    {hand_joint}
    <geom name="hand_geom" type="sphere" size="0.03"/>
    <site name="palm"/>
  </body>
</body>
"""


def _write(tmp_path: Path, body: str, extra: str = "", world: str = "") -> str:
    path = tmp_path / "model.xml"
    path.write_text(f"<mujoco><worldbody>{world}{body}</worldbody>{extra}</mujoco>")
    return str(path)


WRIST = ARM.format(hand_joint='<joint name="wrist" axis="1 0 0"/>')
SECOND_ARM = WRIST.replace('name="', 'name="b_')
HFIELD = '<asset><hfield name="h" nrow="3" ncol="3" size="1 1 0.1 0.1"/></asset>'

STRUCTURAL: dict[str, tuple[str, ...]] = {
    "ball_joint": (ARM.format(hand_joint='<joint name="wrist" type="ball"/>'), ""),
    "connect": (
        ARM.format(hand_joint='<joint name="wrist" axis="1 0 0"/>'),
        '<equality><connect body1="hand" body2="world" anchor="0 0 0"/></equality>',
    ),
    "limited_tendon": (
        ARM.format(hand_joint='<joint name="wrist" axis="1 0 0"/>'),
        '<tendon><fixed name="t" limited="true" range="-0.1 0.1">'
        '<joint joint="hinge" coef="1"/><joint joint="wrist" coef="1"/></fixed></tendon>',
    ),
    "quadratic_coupling": (
        ARM.format(hand_joint='<joint name="wrist" axis="1 0 0"/>'),
        '<equality><joint joint1="wrist" joint2="hinge" polycoef="0 1 0.5 0 0"/></equality>',
    ),
    "weld": (WRIST, '<equality><weld body1="hand"/></equality>'),
    "coupling_between_articulations": (
        WRIST + SECOND_ARM,
        '<equality><joint joint1="b_hinge" joint2="hinge"/></equality>',
    ),
    "flex": (
        WRIST,
        '<deformable><flex name="f" dim="1" body="arm hand" vertex="0 0 0 0 0 0" '
        'element="0 1"/></deformable>',
    ),
    "mocap_with_children": (
        WRIST,
        "",
        '<body name="m" mocap="true" pos="1 0 0"><geom type="box" size="0.1 0.1 0.1"/>'
        '<body name="m_child" pos="0 0 0.3"><geom type="sphere" size="0.05"/></body>'
        "</body>",
    ),
    "height_field": (WRIST, HFIELD, '<geom type="hfield" hfield="h"/>'),
}
"""Body, elements after the worldbody, and worldbody elements before the body."""


@pytest.mark.parametrize("case", list(STRUCTURAL))
def test_structural_elements_raise_in_strict_mode(tmp_path: Path, case: str) -> None:
    with pytest.raises(ValueError, match="strict=False"):
        MJCFLoader().parse(_write(tmp_path, *STRUCTURAL[case]))


@pytest.mark.parametrize("case", list(STRUCTURAL))
def test_structural_elements_are_skipped_when_not_strict(
    tmp_path: Path, case: str, caplog: pytest.LogCaptureFixture
) -> None:
    loader = MJCFLoader()
    loader.strict = False
    with caplog.at_level(logging.WARNING):
        parsed = loader.parse(_write(tmp_path, *STRUCTURAL[case]))
    assert caplog.text.count("skipped because strict is False") == 1
    builder = parsed["articulation_builders"][0]
    assert builder.movable_joint_names[0] == "hinge"
    if case == "ball_joint":
        hand = builder.link_builders[-1]
        assert isinstance(hand.joint_record, FixedJointRecord)
    if case == "quadratic_coupling":
        assert builder.mimic_joint_records == []


def test_height_fields_name_the_geom_type(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="height field"):
        MJCFLoader().parse(_write(tmp_path, *STRUCTURAL["height_field"]))


def _actuators(*actuators: str) -> str:
    return f"<actuator>{''.join(actuators)}</actuator>"


COSMETIC: dict[str, tuple[str, str, str]] = {
    # Elements whose warning has one key for the file appear twice.
    "cameras": (
        "",
        '<camera name="c1" pos="0 0 2"/><camera name="c2" pos="0 1 2"/>',
        "cameras are not imported",
    ),
    "lights": (
        "",
        '<light name="l1" pos="0 0 3"/><light name="l2" pos="0 1 3"/>',
        "lights are not imported",
    ),
    "textures": (
        '<asset><texture name="t1" type="2d" builtin="checker" width="8" height="8" '
        'rgb1="1 1 1" rgb2="0 0 0"/><texture name="t2" type="2d" builtin="flat" '
        'width="8" height="8" rgb1="1 0 0"/><material name="m" texture="t1"/></asset>',
        '<geom name="floor" type="plane" size="1 1 0.1" material="m"/>',
        "textures are not imported",
    ),
    "contact_pairs": (
        '<contact><pair geom1="arm_geom" geom2="hand_geom"/>'
        '<pair geom1="hand_geom" geom2="arm_geom" condim="1"/></contact>',
        "",
        "contact pairs are not imported",
    ),
    "skins": (
        '<deformable><skin name="s" vertex="0 0 0 0.1 0 0 0 0.1 0" face="0 1 2">'
        '<bone body="hand" bindpos="0 0 0" bindquat="1 0 0 0" vertid="0 1 2" '
        'vertweight="1 1 1"/></skin></deformable>',
        "",
        "skins are not imported",
    ),
    "exclusion_between_entities": (
        '<contact><exclude body1="arm" body2="ball"/>'
        '<exclude body1="hand" body2="ball"/></contact>',
        '<body name="ball" pos="1 0 1"><freejoint/><geom type="sphere" size="0.05"/>'
        "</body>",
        "<exclude> pairs between different articulations or actors are not imported",
    ),
    # Elements whose warning has one key per element appear once.
    "actuated_tendon": (
        '<tendon><fixed name="t"><joint joint="hinge" coef="1"/></fixed></tendon>'
        + _actuators('<motor tendon="t"/>'),
        "",
        "tendon 't' is not imported; actuators on it are skipped",
    ),
    "partial_gravity_compensation": (
        "",
        '<body name="lift" pos="1 0 1" gravcomp="0.5"><joint type="slide"/>'
        '<geom type="sphere" size="0.05"/></body>',
        "body 'lift' has partial gravity compensation 0.5; it is not imported",
    ),
    "actor_gravity_compensation": (
        "",
        '<body name="float" pos="1 0 1" gravcomp="1"><freejoint/>'
        '<geom type="sphere" size="0.05"/></body>',
        "body 'float' has gravity compensation 1.0, which actors do not have",
    ),
    "site_actuator": (
        _actuators('<motor name="push" site="tip" gear="0 0 1 0 0 0"/>'),
        "",
        "actuator 'push' does not drive one hinge or slide joint",
    ),
    "activation_dynamics": (
        _actuators(
            '<general name="filtered" joint="hinge" dyntype="filter" dynprm="0.1"/>'
        ),
        "",
        "actuator 'filtered' has activation dynamics or a non-fixed gain",
    ),
    "unusual_bias": (
        _actuators(
            '<general name="odd" joint="hinge" biastype="affine" biasprm="1 -2 -3"/>'
        ),
        "",
        "actuator 'odd' is not a position, velocity or motor actuator",
    ),
    "asymmetric_force_range": (
        _actuators(
            '<motor name="lopsided" joint="hinge" forcelimited="true" forcerange="-1 2"/>'
        ),
        "",
        "actuator 'lopsided' has an asymmetric force range",
    ),
    "several_actuators": (
        _actuators('<motor name="first" joint="hinge"/>', '<motor joint="hinge"/>'),
        "",
        "joint 'hinge' has several actuators; the first one gives its drive",
    ),
    "inactive_equality": (
        '<equality><joint name="off" joint1="wrist" joint2="hinge" active="false"/>'
        "</equality>",
        "",
        "equality 'off' is inactive at the start; not imported",
    ),
    "equality_solver": (
        '<equality><joint name="stiff" joint1="wrist" joint2="hinge" '
        'solref="0.01 1"/></equality>',
        "",
        "equality 'stiff' sets solref",
    ),
}
"""Elements after the worldbody, worldbody elements before the arm, and the warning."""


@pytest.mark.parametrize("case", list(COSMETIC))
def test_cosmetic_elements_warn_once(
    tmp_path: Path, case: str, caplog: pytest.LogCaptureFixture
) -> None:
    extra, world, message = COSMETIC[case]
    with caplog.at_level(logging.WARNING):
        parsed = MJCFLoader().parse(_write(tmp_path, WRIST, extra, world))
    assert caplog.text.count(message) == 1
    assert "strict" not in caplog.text
    joints = [b.movable_joint_names for b in parsed["articulation_builders"]]
    assert ["hinge", "wrist"] in joints


def test_free_joint_settings_warn_once(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    free = (
        # <freejoint/> takes no defaults; <joint type="free"/> does.
        '<body name="{0}" pos="{1} 0 1"><joint type="free"/>'
        '<geom type="sphere" size="0.1"/></body>'
    )
    path = _write(
        tmp_path,
        free.format("a", 0) + free.format("b", 1),
        extra='<default><joint stiffness="5" damping="1"/></default>',
    )
    with caplog.at_level(logging.WARNING):
        MJCFLoader().parse(path)
    assert caplog.text.count("which MS4 does not import for free joints") == 1
    assert "stiffness, damping" in caplog.text


def test_sensors_are_removed_before_compiling(tmp_path: Path) -> None:
    # The sensor names a site that does not exist, which MuJoCo would reject.
    body = ARM.format(hand_joint='<joint name="wrist" axis="1 0 0"/>')
    extra = '<sensor><touch site="missing"/><jointpos joint="hinge"/></sensor>'
    parsed = MJCFLoader().parse(_write(tmp_path, body, extra))
    assert parsed["articulation_builders"][0].movable_joint_names == ["hinge", "wrist"]


def test_fixed_joints_of_maniskill3_files_get_a_clear_error(tmp_path: Path) -> None:
    body = ARM.format(hand_joint='<joint name="wrist" type="fixed"/>')
    with pytest.raises(ValueError, match='type="fixed"'):
        MJCFLoader().parse(_write(tmp_path, body))


def test_load_file_as_articulation_builder_needs_one_articulation(
    tmp_path: Path,
) -> None:
    second = ARM.format(hand_joint="")
    for old in ("arm", "hinge", "hand", "tip", "palm"):
        second = second.replace(f'name="{old}', f'name="{old}2')
    body = ARM.format(hand_joint="") + second
    with pytest.raises(ValueError, match="holds 2 articulations"):
        MJCFLoader().load_file_as_articulation_builder(_write(tmp_path, body))
