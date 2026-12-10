"""Regression tests run in the locked converter environment."""

import importlib
import math
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, ClassVar

from convert import convert_mjcf, prepare_mjcf_converter

# The conversion environment binds these APIs dynamically in native extensions.
mujoco = importlib.import_module("mujoco")
Gf = importlib.import_module("pxr.Gf")
Usd = importlib.import_module("pxr.Usd")
UsdGeom = importlib.import_module("pxr.UsdGeom")
UsdPhysics = importlib.import_module("pxr.UsdPhysics")

WELDED_BODIES = """
<mujoco model="{name}">
  <option gravity="0 0 0"><flag filterparent="{filterparent}"/></option>
  <worldbody>
    <body name="upper">
      <joint axis="0 1 0"/>
      <geom name="upper_shape" type="sphere" size=".07"/>
      <body name="lower" pos=".3 0 0">
        <joint axis="0 1 0"/>
        <geom type="sphere" size=".05"/>
        <body>
          <geom name="hand_shape" pos="-.3 0 0" type="sphere" size=".07"/>
        </body>
        <body>
          <geom name="pad_shape" pos="-.3 0 0" type="sphere" size=".07"/>
        </body>
      </body>
    </body>
    <body name="other">
      <freejoint/>
      <geom name="other_shape" type="sphere" size=".06"/>
    </body>
  </worldbody>
</mujoco>
"""


class WriterTests(unittest.TestCase):
    root: ClassVar[Path]

    @classmethod
    def setUpClass(cls) -> None:
        cls.root = Path(cls.enterClassContext(TemporaryDirectory()))
        prepare_mjcf_converter(cls.root)

    def export(self, name: str, xml: str) -> Any:
        source = self.root / f"{name}.xml"
        source.write_text(xml, encoding="utf-8")
        target = self.root / name
        convert_mjcf(self.root, source, target)
        return Usd.Stage.Open(str(target / f"{name}.usda"))

    def test_small_body_orientation_survives_standard_usd_evaluation(self) -> None:
        stage = self.export(
            "tilt",
            """<mujoco model="tilt">
              <compiler angle="radian"/>
              <worldbody>
                <body name="tilted" euler="0 .004 0">
                  <freejoint/><geom type="box" size=".1 .1 .1"/>
                </body>
              </worldbody>
            </mujoco>""",
        )
        body = UsdGeom.Xformable(stage.GetPrimAtPath("/tilt/Geometry/tilted"))
        orient = next(
            op
            for op in body.GetOrderedXformOps()
            if op.GetOpType() == UsdGeom.XformOp.TypeOrient
        )
        self.assertEqual(orient.GetPrecision(), UsdGeom.XformOp.PrecisionDouble)
        self.assertAlmostEqual(
            math.radians(body.GetLocalTransformation().ExtractRotation().GetAngle()),
            0.004,
            delta=1e-10,
        )

    def test_composes_existing_ops_and_keeps_stack_reset(self) -> None:
        # Import the test subject from the isolated patched package.
        sys.path.insert(0, str(self.root))
        try:
            set_transform = importlib.import_module(
                "mujoco_usd_converter._impl.utils"
            ).set_transform
        finally:
            sys.path.pop(0)
        stage = Usd.Stage.CreateInMemory()
        source = UsdGeom.Xform.Define(stage, "/source")
        half_angle = 0.001 / 2
        source.AddTranslateOp(UsdGeom.XformOp.PrecisionFloat).Set(Gf.Vec3f(0))
        source.AddOrientOp(UsdGeom.XformOp.PrecisionFloat).Set(
            Gf.Quatf(math.cos(half_angle), 0, math.sin(half_angle), 0)
        )
        source.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(2, 3, 4))
        source.SetResetXformStack(True)
        target = UsdGeom.Xform.Define(stage, "/referenced")
        target.GetPrim().GetReferences().AddInternalReference(source.GetPath())
        spec = mujoco.MjSpec.from_string(
            """<mujoco>
              <compiler angle="radian"/>
              <worldbody><body euler="0 .0001 0"/></worldbody>
            </mujoco>"""
        )
        set_transform(target, spec.bodies[1], spec)
        self.assertTrue(target.GetResetXformStack())
        transform = Gf.Transform(target.GetLocalTransformation())
        self.assertEqual(transform.GetScale(), Gf.Vec3d(2, 3, 4))
        self.assertAlmostEqual(
            math.radians(transform.GetRotation().GetAngle()), 0.0011, delta=1e-10
        )

    def test_parent_filter_uses_weld_groups_and_honors_the_source_flag(self) -> None:
        for flag in ("enable", "disable"):
            with self.subTest(filterparent=flag):
                name = f"weld_{flag}"
                xml = WELDED_BODIES.format(name=name, filterparent=flag)
                model = mujoco.MjModel.from_xml_string(xml)
                data = mujoco.MjData(model)
                mujoco.mj_forward(model, data)
                geom_pairs = {
                    frozenset(
                        str(
                            mujoco.mj_id2name(
                                model, mujoco.mjtObj.mjOBJ_GEOM, int(geom)
                            )
                        )
                        for geom in pair
                    )
                    for pair in data.contact.geom
                }
                self.assertIn(frozenset(("upper_shape", "other_shape")), geom_pairs)
                stage = self.export(name, xml)
                bodies_by_shape = {
                    str(prim.GetName()): str(prim.GetParent().GetPath())
                    for prim in stage.Traverse()
                    if prim.GetName().endswith("_shape")
                }
                filters = {
                    frozenset((str(prim.GetPath()), str(target)))
                    for prim in stage.Traverse()
                    if prim.HasAPI(UsdPhysics.FilteredPairsAPI)
                    for target in UsdPhysics.FilteredPairsAPI(prim)
                    .GetFilteredPairsRel()
                    .GetTargets()
                }
                for names in (
                    ("upper_shape", "hand_shape"),
                    ("hand_shape", "pad_shape"),
                ):
                    usd_pair = frozenset(bodies_by_shape[name] for name in names)
                    self.assertEqual(
                        usd_pair in filters, frozenset(names) not in geom_pairs
                    )
                unrelated = frozenset(
                    bodies_by_shape[name] for name in ("upper_shape", "other_shape")
                )
                self.assertNotIn(unrelated, filters)


if __name__ == "__main__":
    unittest.main()
