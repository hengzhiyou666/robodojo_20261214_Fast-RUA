"""Run the managed survey through X5 kinematics with synthetic RGB and ideal joint feedback."""
import json
from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from rua_harness.kernel.host import CallFailed
from rua_harness.motion.chain import arm_chain
from rua_harness.motion.rig import ROBODOJO
from rua_harness.robot.host import RobotHost
from rua_harness.runtime.managed_actions import ManagedActions
from rua_harness.state import ArmReading, Snapshot
from rua_harness.vision.scene import Scene, silhouette, solid_points
from rua_harness.xpl.grasp_state import Carry
from rua_harness.xpl.manipulation import Manipulation
from rua_harness.xpl.oblique import observe
from rua_harness.xpl.rim_vision import Rim
from rua_harness.xpl.scene_scan import clear_after_release, clear_view


def _reading(arm, joints, opening=1.):
    q = np.array(joints, dtype=float)
    return ArmReading(q, arm_chain(arm).flange(q), opening)


class SurveyTests(TestCase):
    def setUp(self):
        self.events, self.commands, self.pictures, self.searches = [], [], [], []
        arms = {a: _reading(a, np.zeros(6)) for a in ROBODOJO.arms}
        snap = Snapshot(1, arms, {"head": np.full((480, 640, 3), 110, np.uint8)}, "", step=0, step_limit=800)
        scene = Scene("", client=Mock(), oblique_views=True)
        self.addCleanup(scene.close)
        self.host = RobotHost(SimpleNamespace(over=False), snap, scene=scene, log=self.events.append,
                              attach=lambda *args: self.pictures.append(args))
        self.host.act = self.advance
        scene.segment = self.segment
        self.manipulation = Manipulation(self.host)
        self.session = SimpleNamespace(host=self.host, manipulation=self.manipulation, step=0, over=False)
        self.actions = ManagedActions(self.session, self.manipulation.dispatch, {}, self.events.append)
        self.tools = self.actions.api

    def advance(self, command):
        self.commands.append(command)
        old = self.host.snap
        arms = {a: _reading(a, command[f"{a}_arm_joint_state"], command[f"{a}_ee_joint_state"][0])
                for a in ROBODOJO.arms}
        self.host.snap = replace(old, arms=arms, seq=old.seq+1, step=old.step+1,
                                 pictured_arms=old.arms if old.pictures_behind else None)
        self.session.step = self.host.snap.step
        return self.host.snap

    def segment(self, view, **kwargs):
        text = kwargs.get("text")
        if text:
            self.searches.append((view.seq, text))
        if text not in ("object", "part", "piece"):
            return []
        solid = solid_points((.05, .02), (.1, .1), 0., True, ROBODOJO.table_z, ROBODOJO.table_z + .06)
        mask, _ = silhouette(view.camera, solid)
        return [SimpleNamespace(score=.99, mask=mask, area=mask.sum())]

    def scan(self, **args):
        return json.loads(self.tools.call("scan_scene", args))

    def test_open_hands_leave_frame_then_numbered_search_reuses_identity(self):
        start = self.host.scene.views()["head"]
        self.assertTrue(all(start.fingers(a).any() for a in ROBODOJO.arms))
        self.host.snap.pictures_behind = 1
        data = self.scan()
        self.assertEqual(data["moved_arms"], ["left", "right"])
        self.assertEqual(data["fingers_in_view"], [])
        end = self.host.scene.views()["head"]
        self.assertLess(end.robot.sum(), start.robot.sum())
        self.assertTrue(all(not end.fingers(a).any() for a in ROBODOJO.arms))
        self.assertEqual([e["steps"] for e in self.events if e["kind"] == "wait"], [1])
        self.assertEqual(self.searches[0], (self.host.snap.seq, "object"))
        self.assertEqual(data["status"], "scanned")
        self.assertEqual(data["visible_ids"], [1])
        self.assertEqual(data["objects"][0]["views"], ["head"])
        self.assertTrue(data["objects"][0]["warning"])
        self.assertIn("outlines", self.pictures[-1][2])
        self.assertTrue(self.commands)
        steps = len(self.commands)
        repeat = self.scan(query=" part ")
        self.assertEqual(repeat["visible_ids"], data["visible_ids"])
        self.assertFalse(repeat["moved_arms"])
        self.assertEqual(len(self.commands), steps)
        self.assertEqual(len(self.pictures), 2)
        self.assertEqual(self.tools.review.queries, ["part"])

    def test_targeted_clearance_only_moves_occluding_arm(self):
        review = self.tools.review
        review.frame = (1, 0)
        review.occlusion = dict(object_id=7, arm="left", can_home=True)
        data = self.scan(query="part")
        self.assertEqual(data["moved_arms"], ["left"])
        self.assertIn("right", data["fingers_in_view"])
        self.assertTrue(all(not any(cmd["right_arm_joint_state"]) for cmd in self.commands))
        self.assertIsNone(review.occlusion)

    def test_recover_after_oblique_wrist_inspection(self):
        self.host.snap.images.update({a + "_wrist": self.host.snap.images["head"] for a in ROBODOJO.arms})
        clear_view(self.tools)
        for arm in ROBODOJO.arms:
            _, _, view = observe(self.host, Rim(0., -.09, .055, .83), arm)
            self.assertAlmostEqual(view["axis_tilt_deg"], 35., delta=1.)
            result = clear_view(self.tools)
            self.assertEqual(result["moved_arms"], [arm])
            self.assertEqual(result["fingers_in_view"], [])

    def test_place_retracts_then_moves_only_released_arm_and_keeps_release_frame(self):
        host = self.host
        host.snap.images["left_wrist"] = host.snap.images["head"]
        host.snap.pictures_behind = 1
        above = (-.045, -.10, .95)
        host.dispatch("goto", ("left", above), dict(pitch=70., yaw=-30., roll=90.))
        host.driver.grip_goal["left"] = 0.
        host.snap.arms["left"].gripper = .09
        self.manipulation.carries["left"] = Carry(
            (-.045, 0., .04), (0., -.10, .825), .95, .07, (70., -30., 90.), 1, 2)

        def hold_until_open(command):
            snap = self.advance(command)
            if command["left_ee_joint_state"][0] < .05:
                snap.arms["left"].gripper = .09
            return snap

        host.act = hold_until_open
        result = self.manipulation.dispatch("place", ("left",), {})
        self.assertEqual(result["status"], "released_unverified")
        release = self.manipulation.last_release
        self.assertEqual((release["source"], release["target"]), (1, 2))
        np.testing.assert_allclose(release["xy"], (0., -.1), atol=.001)
        self.assertLess(release["seq"], host.snap.seq)
        self.assertFalse(self.manipulation.carries)
        self.assertEqual([e["status"] for e in self.events if e["kind"] == "post_release_clearance"],
                         ["moved"])
        self.assertEqual([e["steps"] for e in self.events if e["kind"] == "wait"], [1])
        self.assertEqual([e["goal"] for e in self.events if e["kind"] == "gripper"], [1.])
        self.assertFalse(any(e["kind"] == "home" for e in self.events))
        moves = [e for e in self.events if e["kind"] == "goto"]
        np.testing.assert_allclose(moves[-2]["target"], above)
        self.assertTrue(all(not any(cmd["right_arm_joint_state"]) for cmd in self.commands))
        self.assertFalse(host.scene.views()["head"].fingers("left").any())

    def test_post_release_clearance_fails_closed(self):
        host = self.host
        above = host.driver.grasp_pose("right")[:3, 3]
        pre = above - (0., 0., .01)
        host.driver.grip_goal["left"] = 0.
        self.assertEqual(clear_after_release(host, "right", above, pre), "load_or_uncertain_hand")
        host.driver.grip_goal["left"] = 1.
        host.snap.arms["right"].gripper = .50
        self.assertEqual(clear_after_release(host, "right", above, pre), "incomplete_open")
        host.snap.arms["right"].gripper = 1.
        self.assertEqual(clear_after_release(host, "right", above + (.05, 0., 0.), pre), "off_retreat_pose")
        with patch.object(host.driver, "goto", side_effect=CallFailed("Blocked", "refused")):
            self.assertEqual(clear_after_release(host, "right", above, pre), "Blocked")
        self.assertEqual(clear_after_release(host, "right", above, above + (0., 0., .1)), "no_clear_path")
        host.snap.step_limit = 1
        self.assertEqual(clear_after_release(host, "right", above, pre), "no_clear_path")
        host.snap.images.clear()
        self.assertEqual(clear_after_release(host, "right", above, pre), "no_head_image")
        self.assertFalse(self.commands)

    def test_direct_python_search_reuse_and_repeated_scan_guard(self):
        self.actions.worker_dispatch("find", ("head", "part"), {})
        self.assertEqual(self.tools.review.queries, ["part"])
        self.scan()
        self.assertEqual(self.searches[-1][1], "part")
        for _ in range(2):
            self.actions.loop.record("scan_scene", {}, "no match")
        self.assertNotIn("scan_scene", {s["function"]["name"] for s in self.actions.tools([])})
        self.assertIn("NotExecuted", self.actions.run("scan_scene", {})[1])
        with self.assertRaises(CallFailed):
            self.actions.worker_dispatch("scan_scene", (None,), {})
        self.actions.loop.record("inspect_object", {}, None, progress=True)
        self.assertNotIn("scan_scene", self.actions.paused)

    def test_no_gripper_command_or_pose_change_for_a_load(self):
        carry = Carry((.01, 0., .02), (.15, .08, .86), 1., .07, (70., 0., 0.), 8, 10)
        self.manipulation.carries["right"] = carry
        self.host.driver.grip_goal["right"] = 0.
        self.host.snap.arms["right"].gripper = .12
        feedback = self.host.act
        def hold(command):
            snap = feedback(command)
            snap.arms["right"].gripper = .12
            return snap
        self.host.act = hold
        data = clear_view(self.tools)
        self.assertEqual(data["moved_arms"], ["left"])
        self.assertIn("right", data["skipped_arms"])
        self.assertIs(carry, self.manipulation.carries["right"])
        for cmd in self.commands:
            self.assertEqual(cmd["right_ee_joint_state"], [0.])
            self.assertFalse(any(cmd["right_arm_joint_state"]))

    def test_uncertain_and_closed_grippers_never_move(self):
        for arm in ROBODOJO.arms:
            self.host.driver.grip_goal[arm] = 0.
        self.host.snap.arms["right"].gripper = 0.
        data = self.scan(query="part")
        self.assertFalse(self.commands)
        self.assertEqual(set(data["skipped_arms"]), {"left", "right"})
        self.assertEqual(data["visible_ids"], [1])

    def test_no_motion_on_warning_or_insufficient_budget(self):
        trial = SimpleNamespace(ok=True, moved=False, dry_run=True, halt="", notes=["obstacle"])
        with patch.object(self.host.driver, "goto", return_value=trial) as goto:
            self.assertFalse(clear_view(self.tools)["moved_arms"])
            self.assertTrue(goto.called)
            for call in goto.call_args_list:
                self.assertTrue(call.kwargs["dry_run"] and call.kwargs["check_hand_clearance"])
                self.assertEqual(call.kwargs["path"], "line")
                self.assertIsNone(call.kwargs["grip"])
        self.host.snap.step_limit = 1
        self.assertFalse(clear_view(self.tools)["moved_arms"])
        self.assertFalse(self.commands)

    def test_no_matches_always_attaches_current_head_image_without_old_ids(self):
        self.assertEqual(self.scan(query="part")["visible_ids"], [1])
        empty = self.scan(query="missing")
        self.assertEqual(empty["status"], "no_matches")
        self.assertEqual(empty["visible_ids"], [])
        self.assertNotIn("outlines", self.pictures[-1][2])
        self.assertEqual(self.tools.review.current_scan(self.host), set())
        again = self.scan()
        self.assertEqual(again["visible_ids"], [1])
        self.assertEqual(self.tools.review.queries, ["missing", "part"])

    def test_validation_and_no_camera_no_motion(self):
        for args in ({"query": "  "}, {"query": 4}, {"arm": "left"}, {"text": "part"}):
            with self.assertRaises(CallFailed):
                self.scan(**args)
        self.assertEqual(self.actions.resolve_name("function", '{"query":"part"}'), "function")
        self.assertEqual(self.actions.resolve_name("function", '{"text":"part"}'), "find_objects")
        self.host.snap.images.clear()
        with self.assertRaisesRegex(CallFailed, "No head RGB"):
            self.scan()
        self.assertFalse(self.commands)
