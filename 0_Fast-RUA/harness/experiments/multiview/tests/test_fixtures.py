"""Analytic scene tests, without any model, simulator, or recorded trajectory."""
import json
import unittest

import numpy as np

from multiview.fixtures import FAMILIES, make_scene, render
from rua_harness.vision.cameras import Camera, HEAD_FOCAL, HEAD_POSE, WRIST_FOCAL


class TestFixtures(unittest.TestCase):
    head = Camera("head", HEAD_FOCAL, HEAD_POSE)

    def test_all_scenes_have_consistent_geometry_and_visible_pixels(self):
        seeds = set()
        small_head = Camera("head", HEAD_FOCAL / 4, HEAD_POSE, width=160, height=120)
        for family in FAMILIES:
            for i in range(10):
                with self.subTest(family=family, index=i):
                    info = make_scene(family, i)
                    self.assertEqual(json.loads(json.dumps(info)), make_scene(family, i))
                    seeds.add(info["seed"])
                    self.assertAlmostEqual(info["table_z"] + info["size_xyz"][2], info["top_z"])
                    if info["opening_xy"]:
                        self.assertTrue(np.all(np.array(info["opening_xy"]) < info["size_xyz"][:2]))
                        if family != "ring":
                            self.assertTrue(info["table_z"] < info["floor_z"] < info["top_z"])
                    rgb, target, support = render(info, small_head)
                    self.assertEqual(rgb.dtype, np.uint8)
                    self.assertEqual(rgb.shape, (120, 160, 3))
                    self.assertEqual(target.dtype, bool)
                    self.assertEqual(support.dtype, bool)
                    self.assertFalse((target & support).any())
                    self.assertTrue(target.any() and support.any())
        self.assertEqual(len(seeds), 80)

    def test_visible_hole_vs_visible_container_bottom(self):
        for family in ("tray", "bowl", "socket", "ring"):
            with self.subTest(family=family):
                info = make_scene(family, 0)
                _, mask, support = render(info, self.head)
                x, y = np.rint(self.head.pixel([*info["center_xy"], info["top_z"]])).astype(int)
                self.assertEqual(mask[y, x], family != "ring")
                self.assertEqual(support[y, x], family == "ring")

    def test_distractor_occludes_exactly_the_target_pixels_behind_it(self):
        info = make_scene("box", 3)
        _, occluded, support = render(info, self.head)
        info["distractor"]["center_xy"] = [-.5, .05]
        _, clear, _ = render(info, self.head)
        self.assertLess(occluded.sum(), clear.sum())
        self.assertFalse((occluded & ~clear).any())
        self.assertFalse((clear & support).any())

    def test_wrist_ray_through_hole_is_bare_support(self):
        info = make_scene("ring", 0)
        pose = HEAD_POSE.copy()
        pose[:3, 3] = [*info["center_xy"], info["top_z"]] + .24 * pose[:3, 2]
        wrist = Camera("left_wrist", WRIST_FOCAL, pose)
        first = render(info, wrist)
        for a, b in zip(first, render(info, wrist)):
            np.testing.assert_array_equal(a, b)
        rgb, mask, support = first
        self.assertEqual(rgb.shape, (480, 640, 3))
        self.assertTrue(support[240, 320] and not mask[240, 320])
        self.assertGreater(mask.sum(), 1000)

    def test_reject_bad_scene_id(self):
        for family, index in (("camera", 2), ("box", -1), ("rod", 10)):
            with self.assertRaises(ValueError):
                make_scene(family, index)
