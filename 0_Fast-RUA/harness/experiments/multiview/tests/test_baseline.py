"""Exercise production geometry with local masks and a synthetic depth stub."""
import json
import unittest
from unittest.mock import patch

import numpy as np

from multiview.baseline import measure
from multiview.capture import cameras
from multiview.fixtures import make_scene, render
from rua_harness.vision import hull


class TestBaseline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cams = cameras([0., 0., .79], .25)
        cls.images, cls.masks, cls.supports = zip(
            *(render(make_scene("box", 0), cam) for cam in cls.cams))
        # Two planes at arbitrary relative scale, purely to test the depth
        # adapter. This is not a model result or part of the ablation.
        cls.depths = np.full((3, 480, 640), np.nan, np.float32)
        cam = cls.cams[2]
        y, x = np.indices((480, 640))
        dz = ((x - cam.cx) * cam.pose[2, 0] / cam.fx
              - (y - cam.cy) * cam.pose[2, 1] / cam.fy - cam.pose[2, 2])
        cls.depths[2] = 2.3 * (.765 + .036 * cls.masks[2] - cam.position[2]) / dz

    def test_hull_and_registered_wrist_only(self):
        # Even completely absent left-wrist data must not change this baseline.
        with patch.object(hull, "shape", wraps=hull.shape) as production:
            result = measure([self.cams[0], None, self.cams[2]], self.images,
                             [self.masks[0], None, self.masks[2]], self.supports, self.depths, .765)
        self.assertEqual([s.cam for s in production.call_args.args[0]], ["head", "right_wrist"])
        json.dumps(result, allow_nan=False)
        outline, cloud, info = result
        self.assertIsNone(info["placement_error"])
        self.assertGreater(info["background_points"], info["target_points"])
        self.assertLess(info["plane_p90_mm"], .01)
        self.assertAlmostEqual(cloud["top_z"], .801, places=5)
        self.assertGreater(cloud["uncertainty_mm"], outline["uncertainty_mm"])

    def test_bad_mask_rejects_both_stages(self):
        for bad in (None, np.zeros_like(self.masks[2]), self.masks[2].astype(np.uint8)):
            with self.subTest(kind=type(bad).__name__):
                result = measure(self.cams, self.images, [self.masks[0], None, bad],
                                 self.supports, self.depths, .765)
                self.assertEqual(result[:2], (None, None))
                self.assertTrue(result[2]["hull_error"])
                json.dumps(result, allow_nan=False)

    def test_bad_depth_preserves_hull(self):
        result = measure(self.cams, self.images, self.masks, self.supports,
                         np.full_like(self.depths, np.nan), .765)
        self.assertIsNotNone(result[0])
        self.assertIsNone(result[1])
        self.assertTrue(result[2]["placement_error"])
        json.dumps(result, allow_nan=False)
