"""Synthetic tabletop boxes, cylinders and X5 poses, with no policy or simulator."""
from dataclasses import replace
import unittest

import numpy as np

from rua_harness.motion.grasp_geometry import PAD_LENGTH_M, TABLE_MARGIN_M
from rua_harness.motion.ik import POS_TOL
from rua_harness.motion.pinch_contact import pinch_contact, pinch_heights
from rua_harness.motion.pose import rotation_of
from rua_harness.motion.rig import ROBODOJO
from rua_harness.robot.results import Thing


class PinchContactTests(unittest.TestCase):
    def setUp(self):
        self.rig = ROBODOJO.on_table(.64)

    def part(self, length=.065, width=.032, height=.046, **changes):
        z = self.rig.table_z
        thing = Thing(15, "unrelated label", True, (.11, -.13, z + height / 2), z + height,
                      (length, width, height), grip_yaw=0., err_mm=2., on_z=z)
        return replace(thing, **changes)

    def check(self, thing, z, *, pitch=90., yaw=0., roll=0., dx=0., dy=0.):
        pad = (thing.center[0] + dx, thing.center[1] + dy, self.rig.table_z + z)
        return pinch_contact(self.rig, thing, pad, rotation_of(pitch, yaw, roll))

    def test_low_solid_uses_shared_pad_area_instead_of_rim_depth(self):
        item = self.part(length=.119, height=.026, grip_yaw=39.)
        heights = pinch_heights(self.rig, item)
        self.assertTrue(heights)
        for z in heights:
            for yaw in (39., -141.):
                c = self.check(item, z - self.rig.table_z, yaw=yaw)
                self.assertTrue(c.ok, c)
                self.assertGreaterEqual(c.clearance, TABLE_MARGIN_M + POS_TOL + item.err_mm / 1000)
                self.assertGreaterEqual(c.overlap, PAD_LENGTH_M / 2)
                self.assertGreater(c.score, 0.)
                self.assertLessEqual(c.score, 1.)

    def test_no_safe_height_for_very_thin_solid_or_unreliable_height(self):
        self.assertEqual(pinch_heights(self.rig, self.part(height=.011)), ())
        item = self.part(height=.022)
        self.assertTrue(pinch_heights(self.rig, item))
        self.assertEqual(pinch_heights(self.rig, replace(item, err_mm=6)), ())
        self.assertEqual(self.check(item, .012).reason, "table")
        self.assertEqual(self.check(item, .029).reason, "contact")

    def test_opening_and_centred_closure(self):
        self.assertEqual(self.check(self.part(width=.007), .025).reason, "opening")
        self.assertEqual(self.check(self.part(length=.088, width=.083), .025).reason, "opening")
        self.assertEqual(self.check(self.part(), .025, dx=.02).reason, "opening")
        self.assertEqual(self.check(self.part(), .025, dy=.05).reason, "contact")
        self.assertEqual(self.check(self.part(), .025, yaw=45).reason, "alignment")
        self.assertTrue(self.check(self.part(), .025, yaw=90).ok)
        self.assertEqual(self.check(self.part(length=.115), .025, yaw=90).reason, "opening")

    def test_tilted_and_side_approaches_keep_common_bilateral_contact(self):
        short = self.part(length=.055, width=.034, height=.038)
        self.assertTrue(self.check(short, .024, pitch=55).ok)
        rolled = self.check(short, .024, pitch=55, roll=6.)
        self.assertGreater(rolled.clearance, TABLE_MARGIN_M)
        self.assertEqual(rolled.reason, "contact")
        self.assertLess(rolled.overlap, PAD_LENGTH_M / 2)
        tall = self.part(length=.052, height=.103)
        self.assertTrue(self.check(tall, .055, pitch=0).ok)
        self.assertEqual(self.check(tall, .027, pitch=0).reason, "table")
        self.assertEqual(self.check(tall, .05).reason, "shoulder")
        self.assertEqual(self.check(tall, .09, pitch=-15.).reason, "orientation")

    def test_round_support_requires_contact_on_the_diameter(self):
        item = self.part(.042, .042, .053, round=True, grip_yaw=None)
        self.assertTrue(self.check(item, .031, yaw=57).ok)
        self.assertTrue(self.check(item, .031, pitch=60).ok)
        self.assertEqual(self.check(item, .031, dy=.014).reason, "contact")
        self.assertFalse(self.check(self.part(.12, .06, .05, round=True), .03).ok)

    def test_precision_and_malformed_inputs_fail_closed(self):
        for field in [dict(found=False), dict(err_mm=None), dict(err_mm=np.nan), dict(err_mm=9.),
                      dict(grip_yaw=None), dict(grip_yaw=np.inf), dict(top=np.nan), dict(size=None),
                      dict(on_z=.76), dict(on="held by left"), dict(center_xyz=None)]:
            with self.subTest(field=field):
                obj = self.part(**field)
                self.assertEqual(pinch_heights(self.rig, obj), ())
                self.assertEqual(pinch_contact(self.rig, obj, (.11, -.13, .67), np.eye(3)).reason,
                                 "measurement")
        for rotation in [np.eye(4), np.diag((1, -1, 1)), np.zeros((3, 3)), np.full((3, 3), np.nan)]:
            self.assertEqual(pinch_contact(self.rig, self.part(), (.11, -.13, .67), rotation).reason, "pose")

    def test_height_translates_with_measured_table(self):
        a = pinch_heights(self.rig, self.part())
        self.rig = self.rig.on_table(self.rig.table_z + .1)
        b = pinch_heights(self.rig, self.part(label="another part"))
        np.testing.assert_allclose(np.array(a) + .1, b)
