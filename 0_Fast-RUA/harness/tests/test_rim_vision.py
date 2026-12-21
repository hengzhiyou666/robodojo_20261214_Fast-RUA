"""Geometry, freshness and active observation without loading models or a simulator."""
from dataclasses import replace
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

from rua_harness.robot.results import Mask, Thing
from rua_harness.geometry import homogeneous
from rua_harness.motion.pose import rotation_of
from rua_harness.motion.rig import ROBODOJO
from rua_harness.vision.cameras import Camera, HEAD_FOCAL, HEAD_POSE, WRIST_FOCAL, wrist_pose
from rua_harness.xpl.managed_proxy import Robot
from rua_harness.xpl.manipulation import Manipulation
from rua_harness.xpl.rim_vision import Rim, _fit, initial, refine


def silhouette(camera, rim, seq=2):
    theta = np.linspace(0, 2 * np.pi, 360)
    xyz = np.column_stack((rim.x + rim.radius * np.cos(theta), rim.y + rim.radius * np.sin(theta),
                           np.full(theta.size, rim.top)))
    uv = camera.project(xyz)[0]
    image = np.zeros((camera.height, camera.width), np.uint8)
    cv2.fillConvexPoly(image, np.rint(uv).astype(np.int32), 1)
    y, x = np.nonzero(image)
    return Mask(1, camera.name, rim.label, 1., image.astype(bool), (x.min(), y.min(), x.max(), y.max()),
                (x.mean(), y.mean()), len(x), seq=seq)


class Observer:
    def __init__(self, rim):
        self.snap = SimpleNamespace(seq=1, step=0)
        self.rig = ROBODOJO.on_table(.7)
        self.target = rim
        self.head = Camera("head", HEAD_FOCAL, HEAD_POSE)
        self.trace = []
        self.events = []
        self.log = self.events.append
        self.can_move = True
        self.rejections = 0
        self.held = False

    def cameras_now(self, names):
        return {name: self.head if name == "head" else self.wrist for name in names}

    def dispatch(self, name, args, kwargs):
        self.trace.append((name, self.snap.seq, args, kwargs))
        if name == "state":
            return {arm: SimpleNamespace(holding=self.held, goal=1.) for arm in self.rig.arms}
        if name == "goto":
            arm, xyz = args
            angles = tuple(kwargs[k] for k in ("pitch", "yaw", "roll"))
            if self.rejections:
                self.rejections -= 1
                return SimpleNamespace(reached=False)
            if not kwargs.get("dry_run"):
                self.snap.seq += 1
                rotation = rotation_of(*angles)
                pose = homogeneous(rotation, np.asarray(xyz) - self.rig.grasp_reach * rotation[:, 0])
                self.wrist = Camera(arm + "_wrist", WRIST_FOCAL, wrist_pose(pose))
            return SimpleNamespace(reached=self.can_move, blocked=False, at=xyz, angles=angles)
        if name == "look":
            return
        if name == "find":
            return [silhouette(self.cameras_now(args)[args[0]], self.target, self.snap.seq)]
        if name == "measure":
            r = self.target
            return Thing(1, r.label, True, (r.x, r.y, 0.75), r.top, (2 * r.radius, 2 * r.radius, 0.1),
                         seq=self.snap.seq)
        raise AssertionError(name)


class TestRimVision(unittest.TestCase):
    def setUp(self):
        self.rim = Rim(.025, -.09, .063, .8, "round container")
        self.host = Observer(self.rim)

    def test_stale_mask_rejected_before_depth_prediction(self):
        from rua_harness.xpl.rim_vision import wrist_scene
        from unittest.mock import Mock, patch
        mask = silhouette(self.host.head, self.rim, seq=0)
        mask.cam = "left_wrist"
        view = SimpleNamespace(cam=mask.cam, seq=0)
        self.host.scene = Mock()
        self.host.scene.mask_and_view.return_value = mask, view
        with patch("rua_harness.vision.wrist_depth.predict") as predict:
            self.assertRaisesRegex(ValueError, "stale", wrist_scene, self.host, mask)
            predict.assert_not_called()
            self.host.scene.segment.assert_not_called()

    def test_reject_old_outline_and_remeasure_old_object(self):
        old = silhouette(self.host.head, self.rim, seq=0)
        self.assertRaisesRegex(ValueError, "Old outline", initial, self.host, old)
        self.assertEqual(initial(self.host, replace(old, seq=1)), self.rim)
        thing = Thing(1, "round container", True, (0, 0, 0), .9, (.3, .3, .2), seq=0)
        self.assertEqual(initial(self.host, thing), self.rim)
        self.assertEqual([name for name, *_ in self.host.trace], ["measure", "measure"])
        self.assertRaises(ValueError, initial, self.host, replace(thing, seq=1, found=False))

    def test_fresh_two_view_recovery_for_different_sizes(self):
        heights = []
        for radius, arm in ((.04, "left"), (.083, "right")):
            target = replace(self.rim, radius=radius)
            host = Observer(target)
            prior = replace(target, y=target.y + .007, top=target.top - .011)
            fitted, mask = refine(host, prior, arm)
            self.assertEqual((mask.seq, mask.cam), (host.snap.seq, arm + "_wrist"))
            self.assertAlmostEqual(fitted.x, target.x, delta=.002)
            self.assertAlmostEqual(fitted.y, target.y, delta=.002)
            self.assertAlmostEqual(fitted.radius, radius, delta=.003)
            self.assertAlmostEqual(fitted.top, target.top, delta=.005)
            self.assertEqual([(args[0], seq) for name, seq, args, _ in host.trace if name == "find"],
                             [(arm + "_wrist", 2), ("head", 2)])
            self.assertEqual(host.events[-1]["seq"], 2)
            self.assertTrue(25 <= host.events[-1]["tilt_deg"] <= 50)
            self.assertGreater(host.events[-1]["lateral_m"], target.radius)
            heights.append(host.wrist.position[2])
        self.assertGreater(heights[1], heights[0])

    def test_alternative_side_view_without_grasping(self):
        self.host.rejections = 1
        self.host.driver = SimpleNamespace(squeezing=lambda arm: False)
        robot = Robot(Manipulation(self.host).dispatch)
        thing = self.host.dispatch("measure", (), {})
        result = robot.side_view("left", thing)
        self.assertEqual(result["status"], "observed")
        self.assertGreater(result["lateral_m"], self.rim.radius)
        self.assertTrue(25 <= result["tilt_deg"] <= 50)
        poses = [kw for op, seq, args, kw in self.host.trace if op == "goto"]
        self.assertEqual(len(poses), 3)
        self.assertNotEqual(poses[0]["yaw"], poses[1]["yaw"])
        self.assertTrue(all(kw["grip"] == "open" for kw in poses))
        self.assertEqual([op for op, *_ in self.host.trace][-1], "look")

    def test_refusal_does_not_move_or_use_old_pixels(self):
        self.host.can_move = False
        self.assertRaisesRegex(ValueError, "reachable", refine, self.host, self.rim, "left")
        self.assertEqual(self.host.snap.seq, 1)
        self.assertTrue(all(kw["dry_run"] for op, _, _, kw in self.host.trace if op == "goto"))
        self.host.trace.clear()
        self.host.held = True
        self.assertRaisesRegex(ValueError, "empty", refine, self.host, self.rim, "right")
        self.assertEqual([op for op, *_ in self.host.trace], ["state"])

    def test_reject_other_instance_and_clipped_wrist(self):
        refine(self.host, self.rim, "left")
        head, wrist = self.host.head, self.host.wrist
        side = silhouette(head, replace(self.rim, x=.22)).pixels
        near = silhouette(wrist, self.rim).pixels
        self.assertRaisesRegex(ValueError, "disagree", _fit, self.rim, wrist, head, near, side, .7)
        self.assertRaisesRegex(ValueError, "Incomplete", _fit, self.rim, wrist, head,
                               np.ones_like(near), side, .7)


if __name__ == "__main__":
    unittest.main()
