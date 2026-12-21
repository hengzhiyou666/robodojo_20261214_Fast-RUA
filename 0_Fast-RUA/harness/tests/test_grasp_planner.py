"""Object identity, strategy selection and observation gates without a simulator."""
from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from rua_harness.motion.rig import ROBODOJO
from rua_harness.robot.results import Thing
from rua_harness.xpl.grasp_planner import GraspPlanner
from rua_harness.xpl.rim_vision import initial


class GraspPlannerTests(TestCase):
    def setUp(self):
        self.host = SimpleNamespace(rig=ROBODOJO, driver=Mock(), snap=SimpleNamespace(seq=2, step=5), dispatch=Mock())
        self.planner = GraspPlanner(self.host)
        self.item = Thing(1, "part", True, (-.2, .1, .79), .815, (.07, .05, .05),
                          grip_yaw=30., seq=2, step=5, views=["head", "left_wrist"], err_mm=1.)
        self.wide = replace(self.item, size=(.14, .14, .05), round=True, grip_yaw=None)

    def prepare(self, item, mode="auto", goal=None):
        return self.planner.prepare("left", item, initial(self.host, item), goal, mode=mode, view_index=1)

    def test_auto_respects_round_span_and_mode(self):
        self.assertEqual(self.planner.route(self.item, "auto"), "pinch")
        self.assertEqual(self.planner.route(self.wide, "auto"), "rim")
        self.assertEqual(self.planner.route(replace(self.wide, size=(.14, .06, .05)), "auto"), "rim")
        self.assertEqual(self.planner.route(self.item, "rim"), "rim")
        with self.assertRaises(ValueError):
            self.planner.route(self.item, "close")

    def test_ambiguous_or_missing_source_never_used(self):
        for invalid in (replace(self.item, on="Thing#8"), replace(self.item, size=(.14, 0., .02)),
                        replace(self.item, found=False), replace(self.item, size=(.03, float("nan"), .04))):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.planner.locate(invalid)
        self.host.dispatch.return_value = replace(self.item, center_xyz=(0., 0., .79))
        with self.assertRaisesRegex(ValueError, "identity"):
            self.planner.locate(replace(self.item, seq=1))

    def test_auto_switch_after_remeasurement_and_no_center_fallback(self):
        view = (SimpleNamespace(name="left_wrist"), None, {})
        self.host.dispatch.return_value = self.wide
        rim = initial(self.host, self.wide)
        with (patch("rua_harness.xpl.grasp_planner.observe", return_value=view),
              patch("rua_harness.xpl.grasp_planner.refine", return_value=(rim, None)) as fit,
              patch("rua_harness.xpl.grasp_planner.plan_pinch") as pinch,
              patch("rua_harness.xpl.grasp_planner.plan") as wall):
            result = self.prepare(self.item)
            fit.assert_called_once_with(self.host, rim, "left", view_index=1)
            self.assertEqual(result.mode, "rim")
            self.assertIs(result.path, wall.return_value)
            fit.side_effect = ValueError("No circular rim")
            with self.assertRaisesRegex(ValueError, "No circular rim"):
                self.prepare(self.wide)
            pinch.assert_not_called()

    def test_too_wide_for_explicit_pinch_rejected(self):
        view = (SimpleNamespace(name="left_wrist"), None, {})
        self.host.dispatch.return_value = self.wide
        with (patch("rua_harness.xpl.grasp_planner.observe", return_value=view),
              self.assertRaisesRegex(ValueError, "No reliable exterior pinch")):
            self.prepare(self.wide, mode="pinch")

    def test_source_destination_overlap_prevents_inspection(self):
        with patch("rua_harness.xpl.grasp_planner.observe") as view, self.assertRaisesRegex(ValueError, "overlap"):
            self.prepare(self.item, goal=self.item.center)
        view.assert_not_called()
