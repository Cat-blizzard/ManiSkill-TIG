# The strict rules of the USD import (design section 3): every element that changes the
# mechanism raises under strict=True and is warned about and skipped with strict=False;
# elements that only lose detail are warned about once.

import logging
import re
import subprocess
import sys
import textwrap
from collections.abc import Callable
from pathlib import Path

import pytest
from pxr import Sdf, UsdGeom
from usd_stages import BOOL, DOUBLE, TOKEN, StageWriter, axis_angle

from mani_skill.sim.core.builders.articulation import ArticulationBuilder
from mani_skill.sim.core.builders.records import FixedJointRecord
from mani_skill.sim.core.loaders.usd import USD_INSTALL_HINT, ParsedUSDData, USDLoader

SKIPPED = "skipped because strict is False"


def _parse(path: str, strict: bool) -> ParsedUSDData:
    loader = USDLoader()
    loader.strict = strict
    return loader.parse(path)


def _arm(w: StageWriter, *, root_kinematic: bool = False) -> None:
    """A base fixed to the world (or kinematic) and an arm on a hinge."""
    w.body("/World/base", articulation_root=True, kinematic=root_kinematic)
    w.cube("/World/base/box", 0.2)
    if not root_kinematic:
        w.joint("Fixed", "/World/anchor", None, "/World/base")
    w.body("/World/arm", translate=(0.0, 0.0, 0.5))
    w.cube("/World/arm/box", 0.1)
    w.joint("Revolute", "/World/elbow", "/World/base", "/World/arm", axis="Y",
            pos0=(0.0, 0.0, 0.5))  # fmt: skip


def _second_arm(w: StageWriter, kind: str = "Revolute", **joint: object) -> None:
    w.body("/World/hand", translate=(0.0, 0.0, 1.0))
    w.cube("/World/hand/box", 0.1)
    w.joint(kind, "/World/wrist", "/World/arm", "/World/hand", pos0=(0.0, 0.0, 0.5),
            **joint)  # type: ignore[arg-type]  # fmt: skip


def missing_layer(w: StageWriter) -> None:
    w.stage.GetRootLayer().subLayerPaths.append("missing.usda")
    _arm(w)


def remote_layer(w: StageWriter) -> None:
    _arm(w)
    w.xform("/World/remote").GetReferences().AddReference("omniverse://localhost/a.usd")


def tendon_schema(w: StageWriter) -> None:
    _arm(w)
    w.api(w.stage.GetPrimAtPath("/World/elbow"), "PhysxTendonAxisRootAPI:t")


def connect_constraint(w: StageWriter) -> None:
    _arm(w)
    w.api(w.stage.GetPrimAtPath("/World/arm"), "MjcEqualityConnectAPI")


def limited_tendon(w: StageWriter) -> None:
    _arm(w)
    tendon = w.stage.DefinePrim("/World/tendon", "MjcTendon")
    w.attr(tendon, "mjc:limited", "true", TOKEN)


def sheared_body(w: StageWriter) -> None:
    w.xform("/World/stretched", scale=(1.0, 2.0, 1.0))
    w.body("/World/stretched/box", orient=axis_angle((0, 0, 1), 45.0))
    w.cube("/World/stretched/box/shape", 0.1)


def moving_plane(w: StageWriter) -> None:
    w.body("/World/slab")
    w.cube("/World/slab/box", 0.1)
    w.plane("/World/slab/plane", 1.0, 1.0)


def no_collider_or_mass(w: StageWriter) -> None:
    w.body("/World/ghost")


def spherical_joint(w: StageWriter) -> None:
    _arm(w)
    _second_arm(w, "Spherical")


def distance_joint(w: StageWriter) -> None:
    _arm(w)
    _second_arm(w, "Distance")


def excluded_joint(w: StageWriter) -> None:
    _arm(w)
    _second_arm(w, axis="X")
    w.attr(w.stage.GetPrimAtPath("/World/wrist"), "physics:excludeFromArticulation",
           True, BOOL)  # fmt: skip


def joint_between_static_bodies(w: StageWriter) -> None:
    _arm(w)
    w.body("/World/wall", enabled=False)
    w.cube("/World/wall/box", 0.1)
    w.joint("Fixed", "/World/bolt", None, "/World/wall")


def joint_to_itself(w: StageWriter) -> None:
    _arm(w)
    w.joint("Revolute", "/World/twist", "/World/arm", "/World/arm", axis="Z")


def four_bar(w: StageWriter) -> None:
    _arm(w)
    _second_arm(w, axis="Y")
    w.joint("Revolute", "/World/closing", "/World/base", "/World/hand", axis="Y",
            pos0=(0.0, 0.0, 1.0))  # fmt: skip


def mixed_pair(w: StageWriter) -> None:
    _arm(w)
    w.joint("Fixed", "/World/weld", "/World/base", "/World/arm", pos0=(0.0, 0.0, 0.5))


def locked_joint(w: StageWriter) -> None:
    _arm(w)
    _second_arm(w, axis="X", lower=10.0, upper=-10.0)


def reversed_d6(w: StageWriter) -> None:
    _arm(w)
    w.body("/World/hand", translate=(0.0, 0.0, 1.0))
    w.cube("/World/hand/box", 0.1)
    joint = w.joint(
        "", "/World/wrist", "/World/hand", "/World/arm", pos1=(0.0, 0.0, 0.5)
    )
    for dof in ("transX", "transY", "transZ", "rotZ"):
        w.limit(joint, dof, 1.0, -1.0)


def nonlinear_mimic(w: StageWriter) -> None:
    _arm(w)
    _second_arm(w, axis="Y")
    wrist = w.stage.GetPrimAtPath("/World/wrist")
    w.api(wrist, "NewtonMimicAPI")
    w.rel(wrist, "newton:mimicJoint", "/World/elbow")
    w.attr(wrist, "mjc:coef2", 0.5, DOUBLE)


def mimic_of_multi_axis(w: StageWriter) -> None:
    _arm(w)
    _second_arm(w, "")
    wrist = w.stage.GetPrimAtPath("/World/wrist")
    for dof in ("transX", "transY", "transZ", "rotZ"):
        w.limit(wrist, dof, 1.0, -1.0)
    elbow = w.stage.GetPrimAtPath("/World/elbow")
    w.api(elbow, "NewtonMimicAPI")
    w.rel(elbow, "newton:mimicJoint", "/World/wrist")


def two_world_joints(w: StageWriter) -> None:
    _arm(w)
    w.joint("Fixed", "/World/prop", None, "/World/arm", pos0=(0.0, 0.0, 0.5))


def kinematic_root_on_world(w: StageWriter) -> None:
    _arm(w, root_kinematic=True)
    w.joint("Fixed", "/World/anchor", None, "/World/base")


def two_kinematic_bodies(w: StageWriter) -> None:
    _arm(w, root_kinematic=True)
    w.body("/World/hand", translate=(0.0, 0.0, 1.0), kinematic=True)
    w.cube("/World/hand/box", 0.1)
    w.joint("Revolute", "/World/wrist", "/World/arm", "/World/hand", axis="Y",
            pos0=(0.0, 0.0, 0.5))  # fmt: skip


STRUCTURAL: list[tuple[Callable[[StageWriter], None], str]] = [
    (missing_layer, r"refers to missing layers \['missing.usda'\]"),
    (remote_layer, r"refers to remote layers \['omniverse:/+localhost/a.usd'\]"),
    (tendon_schema, r"has the tendon PhysxTendonAxisRootAPI:t"),
    (connect_constraint, r"has a connect constraint"),
    (limited_tendon, r"tendon /World/tendon has limits or passive forces"),
    (sheared_body, r"rigid body /World/stretched/box has a sheared"),
    (moving_plane, r"plane collider /World/slab/plane belongs to a moving body"),
    (no_collider_or_mass, r"rigid body /World/ghost has neither colliders nor a mass"),
    (spherical_joint, r"spherical joint /World/wrist is not supported"),
    (distance_joint, r"joint /World/wrist is a distance joint"),
    (excluded_joint, r"joint /World/wrist is excluded from articulations"),
    (joint_between_static_bodies, r"joint /World/bolt connects no moving body"),
    (joint_to_itself, r"joint /World/twist connects a body to itself"),
    (four_bar, r"closes a kinematic loop"),
    (mixed_pair, r"join the same bodies as /World/elbow"),
    (locked_joint, r"joint /World/wrist has a lower limit above its upper limit"),
    (reversed_d6, r"reversed multi-axis joints are not supported"),
    (nonlinear_mimic, r"joint /World/wrist follows another joint with a nonlinear"),
    (mimic_of_multi_axis, r"follows /World/wrist, which is not a single-axis joint"),
    (two_world_joints, r"joint /World/prop attaches /World/arm to the world although"),
    (kinematic_root_on_world, r"kinematic body /World/base to the world"),
    (two_kinematic_bodies, r"only the root of an articulation can be kinematic"),
]


@pytest.mark.parametrize(
    ("make", "message"), STRUCTURAL, ids=[make.__name__ for make, _ in STRUCTURAL]
)
def test_structural_elements(
    make: Callable[[StageWriter], None],
    message: str,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    w = StageWriter(tmp_path / "stage.usda")
    make(w)
    path = w.save()
    with pytest.raises(ValueError, match=message):
        _parse(path, strict=True)
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        _parse(path, strict=False)
    warnings = [r.getMessage() for r in caplog.records if SKIPPED in r.getMessage()]
    assert any(re.search(message, text) for text in warnings), caplog.text


def _articulation(parsed: ParsedUSDData) -> ArticulationBuilder:
    (builder,) = parsed["articulation_builders"]
    return builder


def test_skipped_elements_leave_the_rest(tmp_path: Path) -> None:
    """What strict=False keeps of a few of the structural cases."""
    names: dict[str, list[str]] = {}
    for make in (spherical_joint, distance_joint, four_bar, mixed_pair, locked_joint):
        w = StageWriter(tmp_path / f"{make.__name__}.usda")
        make(w)
        builder = _articulation(_parse(w.save(), strict=False))
        names[make.__name__] = builder.movable_joint_names
        if make in (spherical_joint, locked_joint):
            hand = next(
                link for link in builder.link_builders if link.link_name == "hand"
            )
            assert isinstance(hand.joint_record, FixedJointRecord)
    assert names == {
        "spherical_joint": ["elbow"],
        "distance_joint": ["elbow"],
        # The joints are added breadth first from the root, in file order; the one
        # that would close the loop last is dropped.
        "four_bar": ["elbow", "closing"],
        "mixed_pair": ["elbow"],
        "locked_joint": ["elbow"],
    }


def test_details_are_warned_about_once(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    w = StageWriter(tmp_path / "details.usda")
    _arm(w)
    for index in range(2):
        UsdGeom.Camera.Define(w.stage, f"/World/camera{index}")
        w.stage.DefinePrim(f"/World/light{index}", "SphereLight")
        w.stage.DefinePrim(f"/World/key{index}", "MjcKeyframe")
        w.stage.DefinePrim(f"/World/tendon{index}", "MjcTendon")
        w.api(w.xform(f"/World/particles{index}"), "PhysxParticleSetAPI")
    texture = w.stage.DefinePrim("/World/Looks/texture", "Shader")
    w.attr(
        texture,
        "inputs:file",
        Sdf.AssetPath("missing_texture.png"),
        Sdf.ValueTypeNames.Asset,
    )
    with caplog.at_level(logging.WARNING):
        parsed = _parse(w.save(), strict=True)
    assert _articulation(parsed).movable_joint_names == ["elbow"]
    for message in (
        "USD cameras are not imported",
        "USD lights are not imported",
        "MjcKeyframe prims are not imported",
        "soft bodies and particles (PhysxParticleSetAPI) are not imported",
    ):
        assert caplog.text.count(message) == 1, message
    for index in range(2):
        assert caplog.text.count(f"tendon /World/tendon{index} is not imported") == 1
    assert "missing_texture.png" not in caplog.text


def test_reading_usd_needs_usd_core(tmp_path: Path) -> None:
    """Without usd-core, MS4 imports and the loader says how to install it."""
    script = textwrap.dedent(
        f"""
        import sys
        sys.modules["pxr"] = None
        import mani_skill.envs.scene
        from mani_skill.sim.core.loaders.usd import USDLoader
        try:
            USDLoader().parse({str(tmp_path / "any.usda")!r})
        except ImportError as error:
            print("ImportError:", error)
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=600
    )
    assert result.returncode == 0, result.stderr
    assert f"ImportError: {USD_INSTALL_HINT}" in result.stdout
