"""Synthetic tabletop measurements and X5 kinematics only."""
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from rua_harness.motion.chain import arm_chain
from rua_harness.motion.grasp_geometry import TABLE_MARGIN_M, grasp_metrics
from rua_harness.motion.pinch import fits_pinch, plan_pinch
from rua_harness.motion.pose import rotation_of
from rua_harness.motion.rig import ROBODOJO
from rua_harness.robot.results import Thing


class TestPinch(unittest.TestCase):
    def setUp(self):
        rig = ROBODOJO
        self.z = rig.table_z
        self.item = Thing(2, "part", True, (-.23, -.13, self.z + .025), self.z + .05,
                          (.071, .045, .05), grip_yaw=15., on_z=self.z,
                          seq=3, step=4, views=["head", "left_wrist"], err_mm=2.)
        arms = {a: SimpleNamespace(joints=np.array([0., 1.5, 1.5, -1.5, 0., 0.])) for a in rig.arms}
        driver = SimpleNamespace(chains={a: arm_chain(a, rig) for a in arms}, now=SimpleNamespace(arms=arms))
        self.host = SimpleNamespace(rig=rig, driver=driver, snap=SimpleNamespace(seq=3, step=4))
        self.goal = (-.14, -.06, self.z + .03)

    def test_straight_transfer_finite_gap_and_release(self):
        q = self.host.driver.now.arms["left"].joints.copy()
        plan = plan_pinch(self.host, "left", self.item, self.goal)
        np.testing.assert_array_equal(q, self.host.driver.now.arms["left"].joints)
        self.assertEqual(plan.pre[:2], plan.grasp[:2])
        self.assertEqual(plan.lift[:2], plan.grasp[:2])
        self.assertEqual(plan.place[:2], self.goal[:2])
        self.assertEqual(plan.above[:2], self.goal[:2])
        self.assertAlmostEqual(plan.place[2] - plan.grasp[2], .03 + .0065)
        self.assertEqual(plan.angles[1] % 180, 15)
        gap, depth, _ = grasp_metrics(ROBODOJO, [plan.grasp], [rotation_of(*plan.angles)], self.item.top)
        self.assertGreater(gap[0], TABLE_MARGIN_M)
        self.assertGreater(depth[0], .01)

    def test_standalone_pick_checks_lift_without_a_place(self):
        plan = plan_pinch(self.host, "left", self.item, None)
        self.assertIsNone(plan.place)
        self.assertIsNone(plan.above)
        self.assertGreater(plan.lift[2], plan.pre[2])
        with patch("rua_harness.motion.pinch._reachable", return_value=False), self.assertRaises(ValueError):
            plan_pinch(self.host, "left", self.item, None)

    def test_opening_includes_error_and_orientation(self):
        self.assertTrue(fits_pinch(ROBODOJO, self.item))
        for change in [dict(size=(.085,.081,.05)), dict(grip_yaw=None), dict(err_mm=12),
                       dict(err_mm=None), dict(size=(.1,.04,.02)), dict(grip_yaw=np.nan),
                       dict(size=(.1,.04,.05), round=True)]:
            with self.subTest(change=change):
                self.assertFalse(fits_pinch(ROBODOJO, replace(self.item, **change)))

    def test_reject_ambiguous_single_view_or_elevated(self):
        with patch("rua_harness.motion.pinch._reachable") as check:
            for change in [dict(seq=1), dict(step=5), dict(warning="hidden"), dict(views=["head"]),
                           dict(on="held by right"), dict(on_z=self.z + .02), dict(top=self.z + .09)]:
                with self.subTest(change=change), self.assertRaises(ValueError):
                    plan_pinch(self.host, "left", replace(self.item, **change), self.goal)
            check.assert_not_called()

    def test_round_orientation_search_and_unreachable(self):
        item = replace(self.item, round=True, grip_yaw=None)
        with patch("rua_harness.motion.pinch._reachable", side_effect=[False, True]) as check:
            plan_pinch(self.host, "left", item, self.goal)
            self.assertEqual(check.call_count, 2)
        with self.assertRaises(ValueError):
            plan_pinch(self.host, "left", item, (2., 0., self.z))

    def test_arm_conflict(self):
        self.host.driver.chains["right"] = self.host.driver.chains["left"]
        with self.assertRaisesRegex(ValueError, "Separate"):
            plan_pinch(self.host, "left", self.item, self.goal)
