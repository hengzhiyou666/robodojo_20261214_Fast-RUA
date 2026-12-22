import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from multiview.capture import cameras
from multiview.condition import consistency
from multiview.native import calibrated_inputs, check_output, predict


class NativeTests(unittest.TestCase):
    def setUp(self):
        self.cams = [replace(c, focal=f) for c, f in zip(cameras([0., 0., .79], .24), [288., 362., 426.])]
        self.images = [np.zeros((480, 640, 3), np.uint8) for _ in self.cams]
        self.k, self.ext = calibrated_inputs(self.cams)
        small_k = self.k.copy()
        small_k[:, :2] *= .5
        self.pred = SimpleNamespace(depth=np.ones((3, 240, 320)), conf=np.ones((3, 240, 320)),
                                    processed_images=np.zeros((3, 240, 320, 3), np.uint8),
                                    extrinsics=self.ext[:, :3], intrinsics=small_k)

    def test_one_call_with_all_three_distinct_k_and_world_to_camera(self):
        net = Mock()
        net.inference.return_value = self.pred
        result, output = predict(net, self.images, self.cams)
        self.assertEqual(net.inference.call_count, 1)
        kw = net.inference.call_args.kwargs
        self.assertTrue(kw["align_to_input_ext_scale"])
        self.assertIs(kw["image"], self.images)
        self.assertIs(result, self.pred)
        self.assertEqual([cam.fx for cam in output], [144., 181., 213.])
        xyz = np.array([[.023, .018, .80], [-.010, .003, .78]])
        for i, cam in enumerate(self.cams):
            x = xyz @ kw["extrinsics"][i, :3, :3].T + kw["extrinsics"][i, :3, 3]
            uvz = x @ kw["intrinsics"][i].T
            np.testing.assert_allclose(uvz[:, :2] / uvz[:, 2:], cam.project(xyz)[0], atol=.0002)

    def test_output_change_refused(self):
        self.pred.extrinsics = self.pred.extrinsics[::-1]
        with self.assertRaises(ValueError):
            check_output(self.pred, self.cams, self.k, self.ext)

    def test_degenerate_positions(self):
        with self.assertRaises(ValueError):
            calibrated_inputs([self.cams[0]] * 3)

    def test_flat_consistency(self):
        # Translations parallel to a fronto-parallel plane cause no Z disagreement.
        self.pred.extrinsics = np.stack([np.eye(4)] * 3)
        self.pred.extrinsics[:, 0, 3] = [-.01, 0, .01]
        result = consistency(self.pred, np.ones_like(self.pred.depth, bool))
        self.assertAlmostEqual(result["median_mm"], 0.)
        self.assertGreater(result["overlap"], .7)
        np.testing.assert_allclose(result["within_3mm"], result["overlap"])
        self.pred.depth[0] += .05
        self.assertGreater(consistency(self.pred, np.ones_like(self.pred.depth, bool))["median_mm"], 40.)
