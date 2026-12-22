"""Synthetic X5 motions, ideal feedback, no simulator or saved episode state."""
from dataclasses import replace
import json
from math import radians
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from rua_harness.kernel.host import CallFailed
from rua_harness.motion.chain import arm_chain
from rua_harness.motion.driver import Solid
from rua_harness.motion.rig import ROBODOJO
from rua_harness.robot.results import Thing
from rua_harness.state import ArmReading, Snapshot
from rua_harness.xpl.oblique import _view_plan, observe
from rua_harness.xpl.return_home import at_home, check_empty_hand_path
from rua_harness.xpl.rim_vision import initial
from rua_harness.xpl.session import RoboDojoSession


def reading(arm, joints):
    q = np.array(joints, float)
    return ArmReading(q, arm_chain(arm).flange(q), 1.)


class WristRecoveryTests(TestCase):
    def setUp(self):
        # Skip only the driver's textual suggestions after a failed solve.
        # All IK, camera geometry, table and path tests run normally.
        hints = patch("rua_harness.motion.driver.Driver._alternatives", return_value=[])
        hints.start()
        self.addCleanup(hints.stop)
        self.commands, self.events = [], []
        arms = {a: reading(a, np.zeros(6)) for a in ROBODOJO.arms}
        images = {c: np.zeros((480, 640, 3), np.uint8) for c in ("head", "left_wrist", "right_wrist")}
        first = Snapshot(1, arms, images, "Inspect an object.", step=0)
        self.session = RoboDojoSession(SimpleNamespace(over=False, latest=lambda: (1, {})), {})
        settings = SimpleNamespace(sam3_url="", motion="v2", managed_context=True)
        with patch("rua_harness.xpl.session.parse_obs", return_value=first):
            self.session.open(settings, SimpleNamespace(event=self.events.append, state=Mock()), Mock())
        self.host = self.session.host
        self.host.act = self.advance
        parked = {a: reading(a, [radians(35 if a == "left" else -35), 0., .40, 0., 0., 0.])
                  for a in ROBODOJO.arms}
        self.host.driver.command = {a: p.joints.copy() for a, p in parked.items()}
        self.host.snap = self.host.driver.now = replace(first, arms=parked, seq=2, step=1)
        self.item = Thing(12, "part", True, (.2, -.2, .81), .85, (.15, .15, .08),
                          seq=2, step=1, views=["head"], round=True)
        self.target = initial(self.host, self.item)

    def advance(self, command):
        old = self.host.snap
        self.commands.append(command)
        arms = {a: reading(a, command[a + "_arm_joint_state"]) for a in ROBODOJO.arms}
        self.host.snap = replace(old, seq=old.seq+1, step=old.step+1, arms=arms)
        return self.host.snap

    def recoveries(self):
        return [e["arm"] for e in self.events if e["kind"] == "wrist_view_recovery"]

    def test_inspection_replans_only_the_requested_arm_after_a_checked_return(self):
        self.assertIsNone(_view_plan(self.host, self.target, "right", 0))
        self.assertFalse(self.commands)
        left = self.host.snap.arms["left"].joints.copy()
        self.host._things = lambda: [self.item]
        self.host._measure = lambda item: replace(item, seq=self.host.snap.seq, step=self.host.snap.step)
        self.host._solids = lambda: [Solid(12, "part", (.2, -.2), (.075, .075), 0., True,
                                           ROBODOJO.table_z, .85, 1, step=1)]
        checks = []

        def check(driver, solids, arm, goal):
            checks.append((driver is self.host.driver, driver.grasp_pose(arm)[:3, 3].copy()))
            return check_empty_hand_path(driver, solids, arm, goal)

        with patch("rua_harness.xpl.oblique.check_empty_hand_path", side_effect=check):
            response = self.session.object_tools.call("inspect_object", dict(arm="right", object_id=self.item.id))
        self.assertEqual([live for live, _ in checks], [False, True])
        for _, start in checks:
            np.testing.assert_allclose(start, self.host.driver.start_pose["right"][:3, 3], atol=.005)
        view = json.loads(response)["view"]
        self.assertEqual(self.recoveries(), ["right"])
        self.assertAlmostEqual(view["axis_tilt_deg"], 35., delta=1.)
        for cmd in self.commands:
            np.testing.assert_equal(cmd["left_arm_joint_state"], left)
            self.assertTrue(all(cmd[arm + "_ee_joint_state"] == [1.] for arm in ROBODOJO.arms))

    def test_same_label_obstacle_at_view_endpoint_rejects_the_candidate(self):
        target = replace(self.target, y=0., radius=.05)
        xyz, opts = _view_plan(self.host, target, "right", 0)
        angles = (opts["pitch"], opts["yaw"], opts["roll"])
        blocking = Solid(23, "part", xyz[:2], (.02, .02), 0., False, ROBODOJO.table_z,
                         xyz[2]+.02, 2, step=1)
        far = replace(blocking, id=24, center=(-.4, .1))
        self.host._solids = lambda: [blocking, far]
        self.assertEqual(self.host.driver._standing(self.host._solids()), [far])
        with patch("rua_harness.xpl.oblique._poses", return_value=[(xyz, angles)]):
            self.assertIsNone(_view_plan(self.host, target, "right", 0))
        self.assertFalse(self.commands)

    def test_rim_pick_keeps_original_source_and_checks_new_observation(self):
        with (patch("rua_harness.xpl.rim_vision._outline", side_effect=ValueError("missing silhouette")) as outline,
              self.assertRaisesRegex(CallFailed, "missing silhouette")):
            self.session.dispatch("pick_object", ("right", self.item), dict(grasp_mode="rim"))
        self.assertEqual(self.recoveries(), ["right"])
        self.assertEqual(outline.call_args.args[1].name, "right_wrist")
        self.assertEqual(outline.call_args.args[2], self.target)
        self.assertFalse(self.session.manipulation.carries)

    def test_no_return_for_a_direct_view_or_unobservable_target(self):
        with (patch("rua_harness.xpl.oblique.view_geometry", return_value=None),
              self.assertRaisesRegex(ValueError, "No reachable")):
            observe(self.host, self.target, "right")
        self.assertFalse(self.commands)
        observe(self.host, replace(self.target, y=0., radius=.05), "right")
        self.assertTrue(self.commands)
        self.assertFalse(self.recoveries())

    def test_neither_partial_release_nor_uncertain_other_hand_allows_recovery(self):
        self.session.manipulation.carries["left"] = SimpleNamespace(opening=True)
        with self.assertRaisesRegex(ValueError, "No reachable"):
            observe(self.host, self.target, "right")
        self.session.manipulation.carries.clear()
        self.host.driver.grip_goal["left"] = 0.
        with self.assertRaisesRegex(ValueError, "No reachable"):
            observe(self.host, self.target, "right")
        self.assertFalse(self.commands)
        self.assertFalse(self.recoveries())

    def test_known_insufficient_budget_never_starts_a_recovery(self):
        self.host.snap.step_limit = self.host.snap.step + 2
        with self.assertRaisesRegex(ValueError, "Insufficient steps"):
            observe(self.host, self.target, "right")
        self.assertFalse(self.commands)

    def test_new_warning_on_the_actual_second_leg_aborts_without_a_second_return(self):
        goto = self.host.driver.goto

        def reject_new_route(*args, **kwargs):
            if kwargs["grip"] and at_home(self.host._state()["right"]):
                self.assertTrue(kwargs["dry_run"])
                self.assertTrue(kwargs["check_hand_clearance"])
                return replace(goto(*args, **kwargs), notes=["possible collision"])
            return goto(*args, **kwargs)

        with (patch.object(self.host.driver, "goto", side_effect=reject_new_route),
              self.assertRaisesRegex(ValueError, "No reachable")):
            observe(self.host, self.target, "right")
        self.assertEqual(self.recoveries(), ["right"])
        self.assertTrue(at_home(self.host._state()["right"]))
        self.assertFalse(any(e["kind"] == "wrist_view" for e in self.events))
