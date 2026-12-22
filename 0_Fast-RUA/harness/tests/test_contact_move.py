"""Synthetic tabletop geometry with real X5 planning and ideal joint feedback."""
from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from rua_harness.kernel.host import CallFailed, Stop
from rua_harness.motion.chain import arm_chain
from rua_harness.motion.rig import ROBODOJO
from rua_harness.robot.host import RobotHost
from rua_harness.robot.results import Mask, Thing
from rua_harness.state import ArmReading, Snapshot
from rua_harness.xpl.contact_move import contact_move
from rua_harness.xpl.manipulation import Manipulation
from rua_harness.xpl.object_tools import ObjectTools


def _reading(arm, q):
    q = np.array(q, float)
    return ArmReading(q, arm_chain(arm).flange(q), 1.)


class ContactMoveTests(TestCase):
    def setUp(self):
        z = ROBODOJO.table_z
        masks = {cam: Mask(i, cam, "part", .95, np.eye(6, dtype=bool), (0, 0, 5, 5), (2.5, 2.5), 6, seq=3)
                 for i, cam in enumerate(("head", "left_wrist"))}
        self.item = Thing(2, "part", True, (-.23, -.13, z + .025), z + .05,
                          (.071, .045, .05), grip_yaw=0., on_z=z, seq=3, step=4,
                          views=["head", "left_wrist"], masks=masks, err_mm=2.)
        arms = {a: _reading(a, [0., 1.5, 1.5, -1.5, 0., 0.]) for a in ROBODOJO.arms}
        snap = Snapshot(3, arms, {}, "", step=4, step_limit=1000)
        self.host = RobotHost(SimpleNamespace(over=False), snap)
        self.host.act = self.advance
        self.objects = [self.item]
        self.host.scene = SimpleNamespace(things=lambda: self.objects)
        self.manipulation = Manipulation(self.host)
        self.dispatch = Mock(wraps=self.manipulation.dispatch)
        self.api = ObjectTools(SimpleNamespace(host=self.host, manipulation=self.manipulation,
                                               dispatch=self.dispatch))
        self.commands = []
        self.args = dict(target_id=2, arm="left", mode="push", direction="x+", distance_m=.020)

    def advance(self, command):
        self.commands.append(command)
        old = self.host.snap
        arms = {a: _reading(a, command[a + "_arm_joint_state"]) for a in ROBODOJO.arms}
        self.host.snap = replace(old, arms=arms, seq=old.seq + 1, step=old.step + 1)
        return self.host.snap

    def run_move(self, **options):
        return contact_move(self.api, **{**self.args, **options})

    def test_push_uses_short_checked_strokes_and_leaves_target_unverified(self):
        result = self.run_move()
        self.assertEqual(result["status"], "motion_complete", result)
        self.assertTrue(result["withdrawn"])
        self.assertEqual(result["effect"], "unverified")
        self.assertAlmostEqual(result["hand_travel_from_surface_m"], .020, delta=.001)
        calls = [call.args for call in self.dispatch.call_args_list if call.args[0] == "goto"]
        self.assertTrue(calls)
        stroke = []
        for trial, actual in zip(calls[::2], calls[1::2], strict=True):
            self.assertEqual(trial[1], actual[1])
            self.assertEqual(trial[2], dict(actual[2], dry_run=True))
            self.assertTrue(actual[2]["gentle"] and actual[2]["check_hand_clearance"])
            self.assertEqual(actual[2]["path"], "line")
            if actual[2]["contact"]:
                stroke.append(actual[1][1])
        delta = np.diff(stroke, axis=0)
        self.assertGreater(len(delta), 1)
        self.assertTrue(np.all((delta[:, 0] > 0) & (delta[:, 0] <= .005001)))
        np.testing.assert_allclose(delta[:, 1:], 0.)
        self.assertTrue(self.commands)
        for command in self.commands:
            for arm in ROBODOJO.arms:
                self.assertEqual(command[arm + "_ee_joint_state"], [1.])

    def test_press_returns_actual_hand_feedback(self):
        result = self.run_move(mode="press", direction="down", distance_m=.008)
        self.assertTrue(result["withdrawn"])
        self.assertAlmostEqual(result["hand_travel_from_surface_m"], .008, delta=.001)
        self.assertGreater(result["hand_at_m"][2], result["stroke_at_m"][2])

    def test_tap_returns_actual_hand_feedback(self):
        result = self.run_move(mode="tap", direction="down", distance_m=.004)
        self.assertEqual(result["status"], "motion_complete", result)
        self.assertAlmostEqual(result["hand_travel_from_surface_m"], .004, delta=.001)

    def test_press_on_named_support_verifies_layer_and_push_does_not_move_it(self):
        layer = replace(self.item, id=3, size=(.11, .09, .05),
                        masks={cam: replace(mask, pixels=~mask.pixels) for cam, mask in self.item.masks.items()})
        self.objects[0] = replace(self.item, top=layer.top + .02, on_z=layer.top, on="Thing#3",
                                  center_xyz=(*self.item.center[:2], layer.top + .01), size=(.03, .02, .02))
        with self.assertRaises(CallFailed):
            self.run_move(mode="press", direction="down", distance_m=.005)
        self.objects.append(layer)
        self.host.scene.measure = Mock(return_value=layer)
        with self.assertRaises(CallFailed):
            self.run_move()
        self.assertFalse(self.commands)
        result = self.run_move(mode="press", direction="down", distance_m=.005)
        self.host.scene.measure.assert_called_once_with(layer, cams=["head", "left_wrist"])
        self.assertTrue(result["withdrawn"], result)
        self.assertGreater(result["stroke_at_m"][2] - ROBODOJO.tip_reach + ROBODOJO.grasp_reach, layer.top)

    def test_push_uses_central_face_of_diagonal_long_object(self):
        self.objects[0] = replace(self.item, size=(.14, .03, .05), grip_yaw=45.)
        result = self.run_move(direction="y-", distance_m=.013)
        center = self.item.center[1]
        surface = result["stroke_at_m"][1] + .013 - ROBODOJO.gripper.open_gap_m / 2 - .004
        self.assertLess(surface - center, .04)
        self.assertGreater(surface - center, .02)

    def test_invalid_options_fail_before_any_dispatch(self):
        cases = [dict(direction="down"), dict(direction="z+"), dict(mode="press"), dict(mode="other"),
                 dict(arm="auto"), dict(target_id=True), dict(mode="tap", direction="down", distance_m=.005),
                 dict(mode="press", direction="down", distance_m=.009)]
        cases += [dict(distance_m=d) for d in (None, True, 0., -.004, .031, np.nan, np.inf, ".02", 10**400)]
        for change in cases:
            with self.subTest(change=change), self.assertRaises(CallFailed):
                self.run_move(**change)
        self.dispatch.assert_not_called()

    def test_no_motion_with_ambiguous_or_stale_target(self):
        for change in (dict(warning="occluded"), dict(err_mm=np.nan), dict(err_mm=5), dict(views=["head"]),
                       dict(on_z=self.item.on_z + .015), dict(grip_yaw=None), dict(step=3), dict(seq=1),
                       dict(masks={}), dict(masks={k: replace(v, seq=1) for k, v in self.item.masks.items()})):
            self.objects[0] = replace(self.item, **change)
            with self.subTest(change=change), patch.object(self.api, "_object", return_value=self.objects[0]), \
                    self.assertRaises(CallFailed):
                self.run_move()
        self.assertFalse(self.commands)

    def test_both_arms_must_be_empty(self):
        for arm in ROBODOJO.arms:
            with self.subTest(arm=arm), patch.dict(self.manipulation.carries, {arm: object()}), \
                    self.assertRaises(CallFailed):
                self.run_move()
            with patch.dict(self.host.driver.grip_goal, {arm: 0.}), self.assertRaises(CallFailed):
                self.run_move()
        with patch.dict(self.host.driver.grip_goal, {"left": .82}), self.assertRaises(CallFailed):
            self.run_move()
        self.assertFalse(self.commands)

    def test_clearance_and_remaining_steps_gate_entire_motion(self):
        self.objects.append(replace(self.item, id=3, center_xyz=(-.17, -.13, self.item.center[2])))
        with self.assertRaisesRegex(CallFailed, "obstruct"):
            self.run_move()
        self.objects.pop()
        self.host.snap.step_limit = 7
        with self.assertRaisesRegex(CallFailed, "step budget"):
            self.run_move()
        self.assertFalse(self.commands)

    def test_table_edge_and_low_target_are_rejected(self):
        self.objects[0] = replace(self.item, center_xyz=(.675, -.1, self.item.center[2]))
        with self.assertRaisesRegex(CallFailed, "table"):
            self.run_move()
        self.objects[0] = replace(self.item, top=self.item.on_z + .010, size=(.053, .024, .010),
                                  center_xyz=(*self.item.center[:2], self.item.on_z + .005))
        with self.assertRaises(CallFailed):
            self.run_move(mode="press", direction="down", distance_m=.008)
        self.assertFalse(self.commands)

    def test_blocked_stroke_cancels_further_advance_and_withdraws(self):
        strokes = []

        def block(name, args, options):
            move = self.manipulation.dispatch(name, args, options)
            if name == "goto" and options.get("contact") and not options.get("dry_run"):
                strokes.append(args)
                return replace(move, blocked=True, lag_mm=6.)
            return move

        self.dispatch.side_effect = block
        result = self.run_move()
        self.assertEqual(len(strokes), 1)
        self.assertEqual(result["status"], "stopped")
        self.assertIn("blocked", result["stop_reason"])
        self.assertTrue(result["withdrawn"])
        self.assertEqual(result["lag_mm"], 6.)

    def test_stop_propagates_and_preflight_refusals_do_not_move(self):
        with patch.object(self.host.driver, "goto", side_effect=CallFailed("NotExecuted", "unreachable")), \
                self.assertRaises(CallFailed):
            self.run_move()
        with patch.object(self.host.driver, "goto", side_effect=Stop("finished")), self.assertRaises(Stop):
            self.run_move()
        self.assertFalse(self.commands)
