"""Synthetic targets, X5 forward/inverse kinematics and calibrated pinhole cameras only."""
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from rua_harness.motion.chain import arm_chain
from rua_harness.motion.driver import Driver, Solid
from rua_harness.motion.rig import ROBODOJO
from rua_harness.state import ArmReading, Snapshot
from rua_harness.vision.cameras import cameras_for
from rua_harness.xpl.oblique import _poses, _wrist, observe, overhead_inspection, view_geometry
from rua_harness.xpl.rim_vision import Rim
from rua_harness.xpl.session import RoboDojoSession


def home():
    q = np.zeros(6)
    arms = {a: ArmReading(q.copy(), arm_chain(a).flange(q), 1.) for a in ROBODOJO.arms}
    return Snapshot(1, arms, {}, "")


class TestOblique(unittest.TestCase):
    def setUp(self):
        self.snap = home()
        self.head = cameras_for(self.snap)["head"]
        self.target = Rim(-.18, -.1, .06, .85)

    def test_table_guard_rechecks_final_driver_waypoints(self):
        driver = Driver(None, self.snap)
        point, angles = next(_poses(ROBODOJO, "left", self.target))
        kwargs = dict(pitch=angles[0], yaw=angles[1], roll=angles[2], grip="open", dry_run=True)
        self.assertTrue(driver.goto("left", point, **kwargs).reached)
        with patch("rua_harness.motion.grasp_geometry.path_clears_table", return_value=False) as check:
            rejected = driver.goto("left", point, check_hand_clearance=True, **kwargs)
            check.assert_called_once()
        self.assertFalse(rejected.reached)
        self.assertEqual(driver.actions, 0)

    def test_all_candidates_use_oblique_optical_axis_and_side_offset(self):
        for arm in ROBODOJO.arms:
            for radius in (.035, .065, .10):
                t = replace(self.target, radius=radius)
                poses = list(_poses(ROBODOJO, arm, t))
                self.assertTrue(poses)
                for point, angles in poses:
                    cam = _wrist(arm, ROBODOJO, point, angles)
                    delta = np.array([t.x, t.y, t.top]) - cam.position
                    self.assertGreater(np.linalg.norm(delta[:2]), radius + .015)
                    self.assertGreater(np.linalg.norm(cam.axis[:2]), .42)
                    np.testing.assert_allclose(cam.axis, delta / np.linalg.norm(delta), atol=1e-6)
                    self.assertGreater(point[2], t.top + .04)

    def test_actual_driver_finds_reachable_oblique_views(self):
        driver = Driver(None, self.snap)
        for arm, sign in (("left", -1), ("right", 1)):
            for radius, y in ((.04, -.1), (.08, .08)):
                target = replace(self.target, x=sign * .18, y=y, radius=radius)
                for p, (pitch, yaw, roll) in _poses(ROBODOJO, arm, target):
                    m = driver.goto(arm, p, pitch=pitch, yaw=yaw, roll=roll, grip="open", dry_run=True)
                    if not m.reached or np.linalg.norm(np.subtract(m.at, p)) >= .01:
                        continue
                    metrics = view_geometry(_wrist(arm, ROBODOJO, m.at, m.angles), self.head, target)
                    if metrics:
                        self.assertAlmostEqual(metrics["tilt_deg"], 35., delta=2.)
                        break
                else:
                    self.fail(f"Missing side view for {arm} at radius {radius}")
        self.assertEqual(driver.actions, 0)

    def test_reject_vertical_axis_camera_over_target_and_coincident_views(self):
        p, angles = next(_poses(ROBODOJO, "left", self.target))
        good = _wrist("left", ROBODOJO, p, angles)
        self.assertIsNotNone(view_geometry(good, self.head, self.target))
        self.assertIsNone(view_geometry(good, good, self.target))
        vertical = _wrist("left", ROBODOJO, p, (60., 0., 0.))
        vertical.pose[:3, 3] = good.position
        self.assertIsNone(view_geometry(vertical, self.head, self.target))
        good.pose[:2, 3] = (self.target.x, self.target.y)
        self.assertIsNone(view_geometry(good, self.head, self.target))

    def test_wrong_achieved_view_stops_before_look(self):
        calls = []
        def dispatch(op, args, kw):
            calls.append(op)
            if op == "state":
                return {"left": SimpleNamespace(holding=False, goal=1.)}
            if op == "goto":
                return SimpleNamespace(reached=True, blocked=False, at=args[1],
                                       angles=(kw["pitch"], kw["yaw"], kw["roll"]))
            self.fail(op)
        host = SimpleNamespace(rig=ROBODOJO, dispatch=dispatch, cameras_now=lambda names: cameras_for(self.snap))
        with self.assertRaisesRegex(ValueError, "measured wrist view"):
            observe(host, self.target, "left")
        self.assertEqual(calls, ["state", "goto", "goto"])

    def test_manual_hover_rejected_before_motion_with_no_effect_on_grasps_or_baseline(self):
        self.snap.step = 5
        driver = Driver(None, self.snap)
        solid = Solid(9, "object", (-.18, -.10), (.06, .06), 0., True, .765, .85, 2, step=5)

        def reach(z=.99, pitch=60., grip="open", dry_run=True, contact=False):
            return driver.goto("left", (-.18, -.1, z), pitch=pitch, yaw=0., roll=0., grip=grip,
                               things=[solid], contact=contact, dry_run=dry_run)

        self.assertTrue(reach().reached)
        driver.hover_guard = overhead_inspection
        self.assertFalse(reach().reached)
        refusal = reach(dry_run=False)
        self.assertFalse(refusal.moved)
        self.assertIn("side_view", refusal.notes[0])
        self.assertTrue(reach(z=.86).reached)
        self.assertTrue(reach(grip="close").reached)
        self.assertTrue(reach(contact=True).reached)
        self.assertTrue(reach(pitch=90.).reached)
        self.snap.step += 1
        self.assertTrue(reach().reached)
        self.assertEqual(driver.actions, 0)

    def test_managed_scene_advice_uses_only_free_wrist_and_no_vertical_goto(self):
        session = RoboDojoSession(None, {})
        session.rec = Mock()
        with patch("rua_harness.vision.scene.Sam3Client") as sam:
            sam.return_value.health.return_value = {"ok": True}
            scene = session._scene(SimpleNamespace(sam3_url="mock", managed_context=True))
            self.addCleanup(scene.close)
            shape = SimpleNamespace(center=(-.2, -.1, .8))
            with patch.object(scene, "_look_pose", side_effect=AssertionError("vertical advice")):
                hint = scene._hover_advice(shape, None)
                self.assertIn("robot.side_view('left'", hint)
                self.assertNotIn("robot.goto", hint)
                with patch.object(scene, "_holding", side_effect=lambda a: a == "left"):
                    self.assertIn("robot.side_view('right'", scene._hover_advice(shape, None))
