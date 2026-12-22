"""Synthetic feedback exercises the RPC primitives, independently of contact dynamics."""
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from rua_harness.kernel.host import CallFailed
from rua_harness.motion import ik
from rua_harness.motion.chain import arm_chain
from rua_harness.motion.rig import ROBODOJO
from rua_harness.motion.pose import rotation_of
from rua_harness.motion.rim import Plan
from rua_harness.robot.results import Thing
from rua_harness.xpl.grasp_state import Carry
from rua_harness.xpl.manipulation import Manipulation
from rua_harness.xpl.managed_proxy import Robot
from rua_harness.xpl.rim_vision import Rim
from rua_harness.xpl.source_support import SourceSupport


class Host:
    def __init__(self):
        self.rig = ROBODOJO
        self.snap = SimpleNamespace(step=0, seq=1)
        self.driver = self
        self.hand = np.eye(4)
        self.calls, self.events = [], []
        self.log = self.events.append
        self.hold, self.block, self.drop = True, False, False

    def squeezing(self, arm):
        return False

    def holding(self, arm):
        return self.hold

    def grasp_pose(self, arm):
        return self.hand

    def dispatch(self, name, args, kw):
        self.calls.append((name, args, kw))
        if name == 'goto' and not kw.get('dry_run'):
            self.hand[:3, 3] = args[1]
            if kw.get("pitch") is not None:
                self.hand[:3, :3] = rotation_of(kw["pitch"], kw["yaw"], kw["roll"])
            return SimpleNamespace(at=args[1], blocked=self.block, dropped=self.drop)
        if name == 'gripper':
            self.hand[0, 3] += .002
            if args[1] == "open":
                return SimpleNamespace(width_m=.089, holding=False, opening=1.)
            return SimpleNamespace(width_m=.006, holding=self.hold, opening=.1)


class ManipulationTests(unittest.TestCase):
    def setUp(self):
        self.host = Host()
        self.m = Manipulation(self.host)
        self.robot = Robot(self.m.dispatch)
        self.item = Thing(7, "vessel", True, (-.2, -.1, .81), .86, (.16, .16, .095), seq=1)
        self.goal = (.15, -.05, .80)
        # This fixture stubs pickup geometry and has no joint readings.
        # PlacementPreflightTests below exercise the real X5 chains.
        check = patch("rua_harness.xpl.manipulation.placement_reachable", return_value=True)
        self.preflight = check.start()
        self.addCleanup(check.stop)
        for name, value in [
            ("refine", (Rim(-.2, -.1, .08, .86), None)),
            ("plan", Plan((-.25, -.1, .93), (-.25, -.1, .83), (-.25, -.1, .95), (70., 0., 90.))),
        ]:
            p = patch("rua_harness.xpl.grasp_planner." + name, return_value=value)
            p.start()
            self.addCleanup(p.stop)

    def test_achieved_hand_below_table_prevents_closure(self):
        actual = np.eye(4)
        actual[2, 3] = ROBODOJO.table_z
        with patch.object(self.host, "grasp_pose", return_value=actual):
            with self.assertRaises(CallFailed):
                self.robot.rim_pick("left", self.item)
        self.assertFalse(any(name == "gripper" for name, *_ in self.host.calls))
        self.assertNotIn("left", self.m.carries)

    def test_production_score_uses_the_fresh_mask(self):
        from types import SimpleNamespace
        scene = SimpleNamespace(target=SimpleNamespace(xyz_m=np.ones((100, 3)),
                                plane_median_abs_m=.002, plane_p90_abs_m=.003),
                                background=np.ones((250, 3)))
        candidate = Plan((-.25, -.1, .93), (-.25, -.1, .83), (-.25, -.1, .95), (70., 0., 90.))
        def score_one(*args, score):
            score([candidate.grasp])
            return candidate
        marker = object()
        with (patch.dict("os.environ", RUA_GRASPGENX_ROOT="offline"),
              patch("rua_harness.xpl.grasp_planner.refine", return_value=(Rim(-.2, -.1, .08, .86), marker)),
              patch("rua_harness.xpl.grasp_planner.wrist_scene", return_value=scene) as provider,
              patch("rua_harness.xpl.grasp_planner.plan", side_effect=score_one),
              patch("rua_harness.vision.rim_score.generate", side_effect=RuntimeError("offline")) as generate):
            self.robot.rim_pick("left", self.item)
        provider.assert_called_once_with(self.host, marker)
        generate.assert_called_once_with(scene.target.xyz_m, scene.background, timeout=40)
        self.assertEqual(self.host.events[0]["status"], "unavailable")

    def test_pick_observe_then_place(self):
        report = self.robot.rim_pick("left", self.item, self.goal)
        self.assertEqual(report["status"], "lifted_unverified")
        self.assertAlmostEqual(report["estimated_depth_m"], .03)
        self.assertEqual([c[1][1] for c in self.host.calls if c[0] == "gripper"], ["close"])
        self.robot.goto("left", self.goal, dry_run=True)
        self.m.tools.measured[self.item.id] = self.item
        result = self.robot.place("left")
        self.assertEqual(self.m.last_release["source"], self.item.id)
        self.assertIsNone(self.m.last_release["target"])
        self.assertAlmostEqual(self.m.last_release["xy"][0], self.goal[0] + .002)
        self.assertNotIn(self.item.id, self.m.tools.measured)
        self.assertAlmostEqual(result["pad"][0], self.goal[0] - .048)
        self.assertAlmostEqual(result["pad"][2], self.goal[2] + .83 - ROBODOJO.table_z + .0065)
        self.assertEqual(result["status"], "released_unverified")
        self.assertNotIn("left", self.m.carries)
        for name, _, kw in self.host.calls:
            if name == "goto" and not kw.get("dry_run"):
                self.assertEqual((kw["pitch"], kw["yaw"], kw["roll"]), (70., 0., 90.))
                self.assertTrue(kw["gentle"])
                self.assertTrue(kw["check_hand_clearance"])
                self.assertEqual(kw["path"], "line")

    def test_uncertain_contact_never_starts_carry(self):
        self.host.hold = False
        self.assertEqual(self.robot.rim_pick("right", self.item)["status"], "unconfirmed_contact")
        with self.assertRaises(CallFailed):
            self.robot.place("right", self.goal)
        self.assertEqual(len([c for c in self.host.calls if c[0] == "goto"]), 2)

    def test_direct_motion_is_refused_without_losing_offset(self):
        self.robot.rim_pick("left", self.item, self.goal)
        old = self.m.context_state()["carries"][0]
        self.assertEqual(old["source"], 7)
        count = len(self.host.calls)
        for call in [lambda: self.robot.goto("left", self.goal, grip="open"),
                     lambda: self.robot.gripper("left", "open"),
                     lambda: self.robot.gripper("left", "close"),
                     lambda: self.robot.home(), lambda: self.robot.home("all"),
                     lambda: self.robot.home(None), lambda: self.robot.home("left")]:
            with self.assertRaisesRegex(CallFailed, "robot.place"):
                call()
            self.assertEqual(self.m.context_state()["carries"][0], old)
            self.assertEqual(len(self.host.calls), count)
        self.robot.goto("left", self.goal, dry_run=True)
        self.robot.home("right")
        self.robot.look()
        self.robot.state()
        self.assertEqual(self.robot.place("left")["status"], "released_unverified")
        self.assertEqual(self.m.context_state()["carries"], [])
        self.robot.home("left")

    def test_release_here_requires_explicit_confirmation(self):
        self.robot.rim_pick("left", self.item)
        with self.assertRaises(CallFailed):
            self.robot.release_here("left")
        self.assertIn("left", self.m.carries)
        with patch("rua_harness.xpl.manipulation.clear_after_release") as clear:
            self.robot.release_here("left", confirm=True)
        clear.assert_not_called()
        self.assertNotIn("left", self.m.carries)

    def test_partial_release_guards_against_reuse_and_can_recover(self):
        self.robot.rim_pick("left", self.item, self.goal)
        dispatch = self.host.dispatch
        def jam(name, args, kwargs):
            if name == "gripper":
                raise CallFailed("Blocked", "stuck")
            return dispatch(name, args, kwargs)
        with patch.object(self.host, "dispatch", side_effect=jam), self.assertRaises(CallFailed):
            self.robot.place("left")
        self.assertTrue(self.m.carries["left"].opening)
        self.assertIsNone(self.m.last_release)
        self.host.hold = False
        with self.assertRaises(CallFailed):
            self.robot.place("left")
        with self.assertRaises(CallFailed):
            self.robot.home("left")
        self.robot.release_here("left", confirm=True)
        self.assertNotIn("left", self.m.carries)

    def test_interrupted_lift_retains_state_and_drop_clears_it(self):
        dispatch = self.host.dispatch
        def blocked_lift(name, args, kw):
            if name == "goto" and args[1][2] == .95:
                raise CallFailed("Blocked", "lift interrupted")
            return dispatch(name, args, kw)
        with patch.object(self.host, "dispatch", side_effect=blocked_lift), self.assertRaises(CallFailed):
            self.robot.pick_and_place("left", self.item, self.goal)
        self.assertEqual(self.m.carries["left"].status, "interrupted")
        self.host.drop = True
        with self.assertRaises(CallFailed):
            self.robot.place("left")
        self.assertNotIn("left", self.m.carries)
        self.assertFalse(any(n == "gripper" and a[1] == "open" for n,a,_ in self.host.calls))

    def test_wait_can_detect_loss(self):
        self.robot.rim_pick("left", self.item, self.goal)
        self.host.hold = False
        self.robot.wait(2)
        self.assertNotIn("left", self.m.carries)
        with self.assertRaises(CallFailed):
            self.robot.place("left")

    def test_combined_tool_uses_remeasured_height_and_compensates(self):
        dest = Thing(9, "support", True, (.15, -.05, .79), .815, (.16, .16, .05), seq=1)
        with patch("rua_harness.xpl.manipulation.measure_support", return_value=(.15, -.05, .865)) as measure:
            result = self.robot.pick_and_place("left", self.item, dest)
        measure.assert_called_once_with(self.host, dest, inspect_arm="left", view_index=0)
        self.assertEqual(result["status"], "released_unverified")
        self.assertEqual(result["target"], 9)
        self.assertAlmostEqual(result["pad"][0], .15 - .048)
        self.assertAlmostEqual(result["pad"][2], .865 + .83 - ROBODOJO.table_z + .0065)
        self.preflight.assert_called_once()
        checked = self.preflight.call_args.args[2]
        executed = [args[1] for op, args, _ in self.host.calls if op == "goto"][3:]
        np.testing.assert_allclose(checked, executed)
        np.testing.assert_allclose(checked[-2], result["pad"])
        self.assertEqual([args[1] for op,args,_ in self.host.calls if op == "gripper"], ["close","open"])
        self.assertFalse(self.m.carries)

    def test_no_clearance_on_interrupted_retreat_or_other_carry(self):
        dest = Thing(9, "support", True, (.15, -.05, .79), .815, (.16, .16, .05), seq=1)
        with (patch("rua_harness.xpl.manipulation.measure_support", return_value=self.goal),
              patch("rua_harness.xpl.manipulation.clear_after_release") as clear):
            self.robot.rim_pick("left", self.item, dest)
            self.robot.rim_pick("right", self.item, dest)
            self.robot.place("right")
            self.assertIn("left", self.m.carries)
            self.assertIsNone(self.m.carries["left"].goal)
            dispatch = self.host.dispatch

            def block_retreat(name, args, kwargs):
                if name == "goto" and "left" not in self.m.carries:
                    raise CallFailed("Blocked", "retreat blocked")
                return dispatch(name, args, kwargs)

            with patch.object(self.host, "dispatch", side_effect=block_retreat), self.assertRaises(CallFailed):
                self.robot.place("left", dest)
        clear.assert_not_called()
        self.assertNotIn("left", self.m.carries)
        self.assertEqual(self.m.last_release["target"], 9)

    def test_unconfirmed_contact_never_auto_places(self):
        self.host.hold = None
        report = self.robot.pick_and_place("left", self.item, self.goal)
        self.assertEqual(report["status"], "unconfirmed_contact")
        self.assertEqual(self.m.carries["left"].status, "uncertain")
        self.assertEqual([a[1] for n,a,_ in self.host.calls if n=="gripper"], ["close"])
        with self.assertRaises(CallFailed):
            self.robot.place("left")

    def test_explicit_alternate_view_is_kept_for_the_next_grasp(self):
        with patch("rua_harness.xpl.manipulation.observe", return_value=(None, None, {})) as observe:
            self.m.dispatch("side_view", ("right", self.item), {"alternate": True})
            self.assertEqual(observe.call_args.kwargs["view_index"], 1)
        self.assertEqual(self.m.state.view_index("right"), 1)
        self.assertEqual(self.m.state.view_index("left"), 0)
        self.robot.rim_pick("right", self.item, self.goal)
        self.assertEqual(self.m.state.view_index("right"), 0)

    def test_retry_rotates_view_and_blocks_third_unchanged_pick(self):
        with patch("rua_harness.xpl.grasp_planner.refine", side_effect=ValueError("Views disagree")) as refine:
            for _ in range(2):
                with self.assertRaises(CallFailed):
                    self.robot.rim_pick("right", self.item, self.goal)
            with self.assertRaisesRegex(CallFailed, "Repeated"):
                self.robot.pick_and_place("right", self.item, self.goal)
            self.assertEqual([c.kwargs["view_index"] for c in refine.call_args_list], [0,1])
            self.assertEqual(self.m.context_state()["failures"][0]["count"], 2)
        self.assertFalse(self.host.calls)
        with patch("rua_harness.xpl.manipulation.observe", return_value=(None,None,{})):
            self.robot.side_view("right", self.item)
        self.assertEqual(self.m.context_state()["failures"], [])
        self.assertEqual(self.m.state.view_index("right"), 2)
        self.robot.rim_pick("right", self.item, self.goal)
        self.assertEqual(self.m.state.view_index("right"), 0)

    def test_failed_transfer_cannot_be_retried_as_an_unplanned_lift(self):
        with (patch.object(self.m.planner, "prepare", side_effect=ValueError("No clear approach and carry.")),
              self.assertRaisesRegex(CallFailed, "No clear approach")):
            self.robot.pick_object("left", self.item, self.goal)
        with self.assertRaisesRegex(CallFailed, "destination_id"):
            self.robot.rim_pick("right", self.item)
        with self.assertRaisesRegex(CallFailed, "destination_id"):
            self.robot.pick_object("left", self.item, grasp_mode="pinch")
        self.assertEqual(self.host.calls, [])
        self.assertFalse(self.m.carries)
        self.robot.rim_pick("right", self.item, self.goal)
        self.assertEqual(self.m.carries["right"].goal, self.goal)
        self.assertFalse(self.m.state.unreachable)

    def test_auto_pinch_remeasures_and_uses_same_compensated_transfer(self):
        item = Thing(8, "part", True, (-.2, -.1, .79), .815, (.07, .04, .05), seq=1,
                     step=0, views=["head", "left_wrist"], grip_yaw=30., err_mm=2.)
        candidate = Plan((-.2, -.1, .855), (-.2, -.1, .795), (-.2, -.1, .95), (90., 30., 0.))
        dispatch = self.host.dispatch

        def measured(name, args, kwargs):
            if name == "measure":
                self.assertEqual(kwargs["cams"], ["head", "left_wrist"])
                return item
            return dispatch(name, args, kwargs)

        with (patch("rua_harness.xpl.grasp_planner.observe",
                    return_value=(SimpleNamespace(name="left_wrist"), None, {})),
              patch.object(self.host, "dispatch", side_effect=measured),
              patch("rua_harness.xpl.grasp_planner.plan_pinch", return_value=candidate) as planner):
            report = self.robot.pick_and_place("left", item, self.goal)
        planner.assert_called_once_with(self.host, "left", item, self.goal)
        self.assertEqual(report["grasp_mode"], "pinch")
        self.assertAlmostEqual(report["pad"][0], self.goal[0] + .002)
        self.assertEqual(report["status"], "released_unverified")

    def test_no_release_on_orientation_drift(self):
        self.robot.rim_pick("left", self.item, self.goal)
        dispatch = self.host.dispatch
        def drift(name, args, kwargs):
            value = dispatch(name, args, kwargs)
            if name == "goto":
                self.host.hand[:3, :3] = rotation_of(89., 45., 0.)
            return value
        with patch.object(self.host, "dispatch", side_effect=drift), self.assertRaisesRegex(CallFailed, "orientation"):
            self.robot.place("left")
        self.assertEqual(self.m.carries["left"].status, "interrupted")
        self.assertFalse(any(n == "gripper" and a[1] == "open" for n, a, _ in self.host.calls))

    def test_deferred_support_measurement_requires_reliable_data(self):
        self.robot.rim_pick("left", self.item)
        dest = Thing(9, "support", True, (.15, -.05, .79), .815, (.16, .16, .05), seq=1)
        before = len(self.host.calls)
        with patch("rua_harness.xpl.manipulation.measure_support",
                   side_effect=ValueError("Uncertain support height")) as measure, self.assertRaises(CallFailed):
            self.robot.place("left", dest)
        measure.assert_called_once_with(self.host, dest, inspect_arm=None, view_index=0)
        self.assertEqual(len(self.host.calls), before)
        self.assertIn("left", self.m.carries)
        self.robot.place("left", self.goal)

    def test_invalid_combinations_never_move(self):
        with self.assertRaises(CallFailed):
            self.robot.pick_and_place("right", self.item, self.goal, grasp_mode="unsupported")
        with self.assertRaises(CallFailed):
            self.robot.pick_and_place("right", self.item, None)
        self.assertFalse(self.host.calls)

    def test_second_hand_cannot_reuse_height_after_shared_support_changes(self):
        self.robot.rim_pick("left", self.item, self.goal)
        self.robot.rim_pick("right", self.item, self.goal)
        offset = self.m.carries["left"].offset
        self.robot.place("right")
        self.assertIsNone(self.m.carries["left"].goal)
        self.assertEqual(self.m.carries["left"].offset, offset)
        with self.assertRaisesRegex(CallFailed, "Supply a support"):
            self.robot.place("left")

    def test_disallowed_goal(self):
        for goal in (self.item, [0, 0, 0], [0, np.nan, 1]):
            with self.assertRaises(CallFailed):
                self.robot.rim_pick("right", self.item, goal)
        self.assertEqual(self.host.calls, [])

    def test_stop_before_close(self):
        self.host.block = True
        with self.assertRaises(CallFailed):
            self.robot.rim_pick("right", self.item)
        self.assertFalse(any(name == "gripper" for name, *_ in self.host.calls))

    def test_pick_object_uses_automatic_wall_and_keeps_goal(self):
        report = self.robot.pick_object("left", self.item, self.goal)
        self.assertEqual(report["grasp_mode"], "rim")
        self.assertEqual(report["status"], "lifted_unverified")
        self.assertEqual(self.m.carries["left"].goal, self.goal)
        self.assertEqual(self.robot.place("left")["status"], "released_unverified")

    def test_source_support_survives_pick_without_cloud_but_stays_out_of_context(self):
        z = self.host.rig.table_z + .01
        layer = Thing(8, "base", True, (-.2, -.1, z - .005), z, (.17, .17, .01), seq=1)
        item = replace(self.item, on="Thing#8", on_z=z)
        support = SourceSupport(self.host.rig.on_table(z), (layer,))
        with patch("rua_harness.xpl.grasp_planner.verify_support", return_value=(item, support)):
            self.robot.rim_pick("left", self.item, self.goal)
        self.assertIsNone(self.m.carries["left"].payload)
        self.assertNotIn("support", self.m.context_state()["carries"][0])
        self.robot.place("left")
        self.assertIs(self.preflight.call_args.kwargs["support"], support)

    def test_pick_object_standalone_pinch_and_deferred_place(self):
        item = Thing(8, "part", True, (-.2, -.1, .79), .815, (.07, .04, .05), seq=1,
                     step=0, views=["head", "left_wrist"], grip_yaw=30., err_mm=2.)
        candidate = Plan((-.2, -.1, .855), (-.2, -.1, .795), (-.2, -.1, .95), (90., 30., 0.))
        dispatch = self.host.dispatch
        with (patch("rua_harness.xpl.grasp_planner.observe",
                    return_value=(SimpleNamespace(name="left_wrist"), None, {})),
              patch.object(self.host, "dispatch", side_effect=lambda name, args, kw:
                           item if name == "measure" else dispatch(name, args, kw)),
              patch("rua_harness.xpl.grasp_planner.plan_pinch", return_value=candidate) as planner):
            report = self.m.dispatch("pick_object", ("left", item), {"grasp_mode": "auto"})
        planner.assert_called_once_with(self.host, "left", item, None)
        self.assertEqual(report["grasp_mode"], "pinch")
        self.assertIsNone(self.m.carries["left"].goal)
        self.assertEqual(self.robot.place("left", self.goal)["status"], "released_unverified")

    def test_pick_object_lost_during_lift(self):
        dispatch = self.host.dispatch
        def slipped(name, args, kw):
            if name == "goto" and args[1][2] == .95:
                self.host.hold = False
            return dispatch(name, args, kw)
        with patch.object(self.host, "dispatch", side_effect=slipped), self.assertRaisesRegex(CallFailed, "load"):
            self.robot.pick_object("left", self.item)
        self.assertFalse(self.m.carries)
        self.assertFalse(any(n == "gripper" and a[1] == "open" for n, a, _ in self.host.calls))

    def test_rim_cannot_close_at_fitted_center(self):
        centre = Plan((-.2, -.1, .93), (-.2, -.1, .83), (-.2, -.1, .95), (70., 0., 90.))
        with (patch("rua_harness.xpl.grasp_planner.plan", return_value=centre),
              self.assertRaisesRegex(CallFailed, "inside the fitted opening")):
            self.robot.pick_object("left", self.item)
        self.assertFalse(any(n == "gripper" for n, *_ in self.host.calls))


class PlacementPreflightTests(unittest.TestCase):
    """Loaded wrist near the left edge, with no motion bridge or perception service."""

    def setUp(self):
        host = self.host = Host()
        host.chains = {a: arm_chain(a) for a in host.rig.arms}
        left = np.array([.31828, 1.57870, 1.30284, -1.11291, -.03774, 1.36901])
        right = np.array([0., 1.5, 1.5, -1.5, 0., 0.])
        host.now = SimpleNamespace(arms={"left": SimpleNamespace(joints=left),
                                         "right": SimpleNamespace(joints=right)})
        host.hand = host.chains["left"].grasp_pose(left)
        self.m = Manipulation(host)
        self.robot = Robot(self.m.dispatch)
        self.near = (-.10, -.145, .833)
        self.carry = Carry((.029, -.051, .034), self.near, .879, .057,
                           (79.35, 30., 90.), 7, None)
        self.m.carries["left"] = self.carry

    def test_deferred_far_goal_rejected_before_rise_then_near_goal_succeeds(self):
        self.carry.goal = None
        before = self.m.state.snapshot()["carries"]
        with self.assertRaisesRegex(CallFailed, "placement and retreat path") as error:
            self.robot.place("left", (.236, -.228, .833))
        self.assertEqual(error.exception.kind, "NotExecuted")
        self.assertEqual(self.host.calls, [])
        self.assertEqual(self.m.state.snapshot()["carries"], before)
        self.assertIsNone(self.m.last_release)
        result = self.robot.place("left", self.near)
        self.assertEqual(result["status"], "released_unverified")
        self.assertEqual([op for op, *_ in self.host.calls],
                         ["goto", "goto", "goto", "gripper", "goto", "look"])
        np.testing.assert_allclose(result["pad"], (-.071, -.196, .8735))

    def test_retreat_blocked_by_source_support_prevents_entire_placement(self):
        # No depth cloud is needed to check a previously measured pickup surface.
        support = Mock()
        support.clear.side_effect = [True, True, True, False]
        self.carry.support = support
        with self.assertRaisesRegex(CallFailed, "retreat path"):
            self.robot.place("left")
        samples = [call.args[1] for call in support.clear.call_args_list]
        self.assertEqual(len(samples), 4)
        np.testing.assert_array_equal(samples[0][0], self.host.now.arms["left"].joints)
        for first, second in zip(samples, samples[1:]):
            np.testing.assert_array_equal(first[-1], second[0])
        self.assertEqual(self.host.calls, [])
        self.assertIs(self.m.carries["left"], self.carry)
        self.assertFalse(self.carry.opening)
        self.assertIsNone(self.m.last_release)

    def test_lower_support_checks_only_transfer_descent_and_retreat(self):
        self.carry.goal = (*self.near[:2], self.host.rig.table_z)
        with patch.object(ik, "line_path", wraps=ik.line_path) as lines:
            self.robot.place("left")
        self.assertEqual(lines.call_count, 3)
        checked = [call.args[3][:3, 3] for call in lines.call_args_list]
        executed = [args[1] for op, args, _ in self.host.calls if op == "goto"]
        np.testing.assert_allclose(checked, executed)

    def test_wrist_drift_or_invalid_other_arm_feedback_prevents_motion(self):
        self.host.hand[:3, :3] = rotation_of(90., 45., 0.)
        with self.assertRaisesRegex(CallFailed, "orientation"):
            self.robot.place("left")
        self.host.hand[:3, :3] = rotation_of(*self.carry.angles)
        self.host.now.arms["right"].joints[1] = np.nan
        with self.assertRaisesRegex(CallFailed, "arm positions"):
            self.robot.place("left")
        self.assertEqual(self.host.calls, [])
        self.assertIs(self.m.carries["left"], self.carry)
