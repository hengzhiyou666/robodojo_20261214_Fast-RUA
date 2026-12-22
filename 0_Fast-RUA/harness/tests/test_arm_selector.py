"""Selection from synthetic observations using the real X5 chain, with no simulator."""
from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from rua_harness.kernel.host import CallFailed
from rua_harness.motion.chain import arm_chain
from rua_harness.motion.driver import Driver
from rua_harness.motion.rig import ROBODOJO
from rua_harness.robot.results import Thing
from rua_harness.runtime.task_constraints import TaskConstraints
from rua_harness.state import ArmReading, Snapshot
from rua_harness.vision.cameras import cameras_for
from rua_harness.xpl.arm_selector import ArmSelector
from rua_harness.xpl.grasp_state import GraspStateManager


def measured(x, y=-.10, ident=10):
    z = ROBODOJO.table_z
    return Thing(ident, "item", True, (x, y, z + .04), z + .08, (.12, .12, .08),
                 seq=6, step=3, views=["head"], warning="partial outline")


class TestArmSelector(TestCase):
    def setUp(self):
        q = np.zeros(6)
        arms = {a: ArmReading(q.copy(), arm_chain(a).flange(q), 1.) for a in ROBODOJO.arms}
        snap = Snapshot(6, arms, {}, "", step=3)
        driver = Driver(None, snap)
        self.hands = {
            a: SimpleNamespace(at=tuple(driver.grasp_pose(a)[:3, 3]), gripper=1., goal=1., holding=False)
            for a in arms
        }
        self.host = SimpleNamespace(
            rig=ROBODOJO, driver=driver, snap=snap, cameras_now=lambda names: cameras_for(snap),
            _state=lambda: SimpleNamespace(arms=self.hands), log=Mock(), dispatch=Mock())
        self.state = GraspStateManager()
        manager = SimpleNamespace(carries=self.state.carries, state=self.state)
        self.select = ArmSelector(SimpleNamespace(host=self.host, manipulation=manager)).select

    def tearDown(self):
        self.host.dispatch.assert_not_called()
        self.assertEqual(self.host.driver.actions, 0)

    def test_same_side_for_inspection_and_transfer(self):
        for arm, x in (("left", -.20), ("right", .20)):
            with self.subTest(arm=arm):
                self.assertEqual(self.select(measured(x), inspect=True), arm)
                self.assertEqual(self.select(measured(x), measured(0., .01, 22)), arm)
                event = self.host.log.call_args.args[0]
                self.assertEqual(event["kind"], "arm_selected")
                self.assertEqual(event["arm"], arm)
                self.assertEqual(event["unverified_views"], 0)

    def test_destination_breaks_tie_for_centered_source(self):
        for arm, x in (("left", -.19), ("right", .19)):
            with self.subTest(arm=arm):
                self.assertEqual(self.select(measured(0.), measured(x, -.04, 19)), arm)

    def test_never_reuse_carry_or_uncertain_hand(self):
        self.state.carries["right"] = object()
        self.assertEqual(self.select(measured(.10)), "left")
        for attr, value in (("holding", None), ("holding", True), ("gripper", 0.),
                            ("goal", float("nan")), ("goal", 0.)):
            with self.subTest(attr=attr, value=value):
                with patch.object(self.hands["left"], attr, value):
                    with self.assertRaises(CallFailed) as e:
                        self.select(measured(-.17))
                    self.assertEqual(e.exception.kind, "NotExecuted")

    def test_missing_and_stale_geometry_rejected_without_remeasurement(self):
        src = measured(.15)
        for bad in (replace(src, seq=4), replace(src, step=2), replace(src, found=False),
                    replace(src, top=float("nan")), replace(src, on="held by left")):
            with self.assertRaises(CallFailed):
                self.select(bad)
            with self.assertRaises(CallFailed):
                self.select(src, bad)

    def test_impossible_source_or_support_rejected(self):
        with self.assertRaises(CallFailed):
            self.select(measured(4.))
        with self.assertRaises(CallFailed):
            self.select(measured(.1), measured(-4., ident=15))

    def test_inspection_remains_available_after_failed_grasp_retries(self):
        source, support = measured(.15), measured(-.02, ident=22)
        key = self.state.attempt("pick_and_place", "right", source, support, "rim")
        for _ in range(2):
            self.state.failed("pick_and_place", "right", key, ValueError("No clear path"))
        before = self.state.snapshot()
        self.assertEqual(self.select(source, support), "left")
        event = self.host.log.call_args.args[0]
        self.assertEqual(event["candidates"]["right"]["excluded"], "retry_limit")
        self.assertEqual(self.select(source, inspect=True), "right")
        self.assertEqual(self.state.snapshot(), before)

    def test_failed_transfer_prefers_other_free_arm_and_preserves_intent(self):
        source, support = measured(.12), measured(-.02, ident=22)
        self.assertEqual(self.select(source, support), "right")
        key = self.state.attempt("pick_object", "right", source, support, "rim")
        self.state.failed("pick_object", "right", key, ValueError("No clear approach and carry"))
        self.state.succeeded("right", "side_view")
        shifted = measured(.13)
        self.assertEqual(self.select(shifted, support), "left")
        self.assertEqual(self.select(shifted, inspect=True), "right")
        self.assertEqual(self.select(shifted, measured(.04, ident=23)), "right")
        with self.assertRaisesRegex(CallFailed, "destination_id"):
            self.select(shifted)
        with self.assertRaisesRegex(CallFailed, "destination_id"):
            self.state.attempt("rim_pick", "left", replace(source, id=101), None, "rim")
        self.assertEqual(self.select(measured(.22, ident=12)), "right")
        self.hands["left"].holding = True
        self.assertEqual(self.select(source, support), "right")
        success = self.state.attempt("pick_and_place", "right", source, support, "rim")
        self.state.succeeded("right", "pick_and_place", key=success)
        self.assertEqual(self.select(source), "right")

    def test_inspection_errors_and_hold_objectives_do_not_force_a_transfer(self):
        source, support = measured(.12), measured(-.02, ident=22)
        key = self.state.attempt("pick_object", "right", source, support, "rim")
        self.state.failed("pick_object", "right", key, ValueError("Uncertain measurement"))
        self.assertEqual(self.select(source), "right")
        self.state.constraints = TaskConstraints(keep_holding=True)
        self.state.failed("pick_object", "right", key, ValueError("Unreachable path"))
        self.assertEqual(self.select(source), "right")

    def test_invalid_joint_feedback_rejected(self):
        self.host.snap.arms["left"].joints[1] = np.nan
        with self.assertRaisesRegex(CallFailed, "positions"):
            self.select(measured(.1))

    def test_joint_limit_excludes_nearer_arm(self):
        chain = self.host.driver.chains["right"]
        self.host.snap.arms["right"].joints[5] = chain.high[5] + .1
        self.assertEqual(self.select(measured(.12)), "left")
        event = self.host.log.call_args.args[0]
        self.assertEqual(event["candidates"]["right"]["excluded"], "joint_limit")

    def test_current_collision_rejected_before_ik(self):
        with (patch("rua_harness.xpl.arm_selector.arm_gap", return_value=.01),
              patch("rua_harness.xpl.arm_selector.ik.refine") as solve,
              self.assertRaisesRegex(CallFailed, "Separate")):
            self.select(measured(-.12))
        solve.assert_not_called()

    def test_missed_preview_changes_rank_but_does_not_block_new_measurement(self):
        with patch("rua_harness.xpl.arm_selector._preview",
                   side_effect=lambda chain, q, *_: q if chain.name == "left" else None):
            self.assertEqual(self.select(measured(.12)), "left")
            self.hands["left"].holding = True
            self.assertEqual(self.select(measured(.12)), "right")
            self.assertEqual(self.host.log.call_args.args[0]["unverified_views"], 1)
