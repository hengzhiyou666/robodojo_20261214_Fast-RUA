from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

import numpy as np

from rua_harness.kernel.host import CallFailed
from rua_harness.motion.pose import rotation_of
from rua_harness.motion.rig import ROBODOJO
from rua_harness.robot.results import Thing
from rua_harness.xpl.managed_proxy import Robot
from rua_harness.xpl.manipulation import Manipulation


class DynamicTests(TestCase):
    def setUp(self):
        self.pose = np.eye(4)
        self.pose[:3, 3] = (.1, .2, .8)
        self.pose[:3, :3] = rotation_of(90, 0, 0)
        self.snap = SimpleNamespace(step=0, seq=1, arms={
            arm: SimpleNamespace(gripper=1.) for arm in ROBODOJO.arms})
        self.host = Mock(rig=ROBODOJO, snap=self.snap)
        self.host.driver.grasp_pose.return_value = self.pose
        self.host.driver.asked = dict.fromkeys(ROBODOJO.arms)
        self.host.driver.holding.return_value = False
        self.host.dispatch.return_value = SimpleNamespace(holding=False)
        self.m = Manipulation(self.host)
        self.robot = Robot(self.m.dispatch)

    def status(self, arm="left"):
        return next(x for x in self.m.context_state()["tools"] if x["arm"] == arm)

    def close(self, arm="left"):
        self.robot.gripper(arm, "close")

    def test_similar_empty_closes_and_independent_recovery(self):
        self.close()
        self.assertEqual(self.status()["status"], "miss")
        self.pose[0, 3] += .002
        self.pose[:3, :3] = rotation_of(90, 179, 0)
        self.close()
        self.assertEqual(self.status()["status"], "restricted")
        with self.assertRaisesRegex(CallFailed, "two empty"):
            self.robot.gripper("left", 0.)
        self.assertEqual(self.host.dispatch.call_count, 2)
        self.close("right")
        self.assertEqual(self.status("right")["misses"], 1)
        self.robot.goto("left", (.1, .2, .8), contact=True)
        self.robot.gripper("left", "open")
        self.pose[:3, :3] = rotation_of(90, 90, 0)
        self.close()
        self.pose[:3, :3] = rotation_of(90, 0, 0)
        with self.assertRaises(CallFailed):
            self.close()
        self.snap.arms["left"].gripper = .6
        self.close()
        self.pose[1, 3] += .05
        self.snap.arms["left"].gripper = 1.
        self.close()

    def test_combined_move_relative_and_dry_run(self):
        dest = tuple(self.pose[:3, 3])
        for _ in range(2):
            self.robot.goto("left", dest, grip="close")
        self.pose[2, 3] += .1
        self.robot.goto("left", dest, grip=0., dry_run=True)
        with self.assertRaises(CallFailed):
            self.robot.goto("left", by=(0, 0, -.1), grip="close")
        self.assertEqual(self.host.dispatch.call_count, 3)

    def test_block_first_centre_close_even_after_approach(self):
        obj = Thing(1, "item", True, (.1, .2, .8), .835, (.14, .14, .07),
                    round=True, views=["head", "left_wrist"], err_mm=2, seq=1, step=0)
        self.host.dispatch.return_value = obj
        self.robot.measure(obj)
        self.host.dispatch.return_value = SimpleNamespace(holding=False)
        self.robot.goto("left", obj.center, grip="open")
        self.snap.seq, self.snap.step = 10, 9
        with self.assertRaisesRegex(CallFailed, "pick_object"):
            self.close()
        with self.assertRaisesRegex(CallFailed, "outer edges"):
            self.robot.goto("right", obj.center, pitch=90, grip=0.)
        with self.assertRaisesRegex(CallFailed, "outer edges"):
            self.robot.goto("left", obj.center, pitch=90, contact=True, grip="close")
        self.assertEqual(self.host.dispatch.call_count, 2)
        self.assertEqual(self.status()["misses"], 0)
        self.robot.goto("left", obj.center, grip=0., dry_run=True)
        self.robot.goto("left", obj.center, contact=True)
        self.robot.goto("left", (.16, .2, .82), grip="close")
        self.assertEqual(self.host.dispatch.call_count, 5)
        self.host.dispatch.return_value = replace(obj, warning="uncertain", seq=10, step=9)
        self.robot.measure(obj)
        self.host.dispatch.return_value = SimpleNamespace(holding=False)
        self.close()

    def test_wrong_grip_parameter_explains_mode_before_motion(self):
        for mode in ("rim", "pinch", " auto "):
            with self.subTest(mode=mode):
                with self.assertRaisesRegex(CallFailed, "pick_and_place.*grasp_mode"):
                    self.robot.goto("left", tuple(self.pose[:3, 3]), grip=mode)
                with self.assertRaisesRegex(CallFailed, "pick_object"):
                    self.robot.gripper("right", mode)
        self.host.dispatch.assert_not_called()

    def test_uncertain_rejected_and_manual_load(self):
        self.host.dispatch.side_effect = CallFailed("Blocked", "finger rest")
        with self.assertRaises(CallFailed):
            self.close()
        self.host.dispatch.side_effect = None
        self.host.dispatch.return_value.holding = None
        self.close()
        self.assertEqual(self.status()["misses"], 0)
        self.host.driver.holding.return_value = True
        self.assertEqual(self.status()["status"], "manual_load")
        with self.assertRaisesRegex(CallFailed, "empty arm"):
            self.robot.side_view("left", None)
        self.robot.gripper("left", "open")

    def test_fresh_measurement_must_change_geometry(self):
        obj = Thing(1, "item", True, (.1, .2, .8), .82, (.05, .04, .04),
                    views=["head", "left_wrist"], err_mm=3, seq=1, step=0)
        def observe(item):
            self.host.dispatch.return_value = item
            self.robot.measure(item)
            self.host.dispatch.return_value = SimpleNamespace(holding=False)
        observe(obj)
        self.close()
        self.close()
        self.snap.seq += 1
        observe(replace(obj, seq=2))
        with self.assertRaises(CallFailed):
            self.close()
        moved = replace(obj, seq=2, center_xyz=(.14, .2, .8))
        observe(replace(moved, views=["head"]))
        self.assertEqual(self.status()["blocked"], 1)
        with self.assertRaises(CallFailed):
            self.close()
        observe(moved)
        self.assertEqual(self.status()["blocked"], 0)
