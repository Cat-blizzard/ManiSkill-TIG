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


STRUCTURAL = {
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
}


@pytest.mark.parametrize("case", list(STRUCTURAL))
def test_structural_elements_raise_in_strict_mode(tmp_path: Path, case: str) -> None:
    body, extra = STRUCTURAL[case]
    with pytest.raises(ValueError, match="strict=False"):
        MJCFLoader().parse(_write(tmp_path, body, extra))


@pytest.mark.parametrize("case", list(STRUCTURAL))
def test_structural_elements_are_skipped_when_not_strict(
    tmp_path: Path, case: str, caplog: pytest.LogCaptureFixture
) -> None:
    body, extra = STRUCTURAL[case]
    loader = MJCFLoader()
    loader.strict = False
    with caplog.at_level(logging.WARNING):
        parsed = loader.parse(_write(tmp_path, body, extra))
    assert "skipped because strict is False" in caplog.text
    (builder,) = parsed["articulation_builders"]
    assert builder.movable_joint_names[0] == "hinge"
    if case == "ball_joint":
        hand = builder.link_builders[-1]
        assert isinstance(hand.joint_record, FixedJointRecord)
    if case == "quadratic_coupling":
        assert builder.mimic_joint_records == []


def test_height_fields_raise_in_strict_mode(tmp_path: Path) -> None:
    path = tmp_path / "model.xml"
    path.write_text(
        '<mujoco><asset><hfield name="h" nrow="3" ncol="3" size="1 1 0.1 0.1"/></asset>'
        '<worldbody><geom type="hfield" hfield="h"/></worldbody></mujoco>'
    )
    with pytest.raises(ValueError, match="height field"):
        MJCFLoader().parse(str(path))


def test_cosmetic_elements_warn_once(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    world = (
        '<camera name="c1" pos="0 0 2"/><camera name="c2" pos="0 1 2"/>'
        '<light name="l" pos="0 0 3"/>'
    )
    body = ARM.format(hand_joint='<joint name="wrist" axis="1 0 0"/>')
    with caplog.at_level(logging.WARNING):
        MJCFLoader().parse(_write(tmp_path, body, world=world))
    assert caplog.text.count("cameras are not imported") == 1
    assert caplog.text.count("lights are not imported") == 1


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
