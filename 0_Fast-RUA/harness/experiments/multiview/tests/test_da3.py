"""Model-free tests of the calibrated DA3 input and output contracts."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from multiview.da3 import DepthEngine, _calibration
from rua_harness.vision.cameras import Camera, HEAD_FOCAL, HEAD_POSE


class TestDepthEngine(unittest.TestCase):
    def setUp(self):
        self.engine = DepthEngine.__new__(DepthEngine)
        self.engine.mono = Mock()
        self.cams = [Camera("head", HEAD_FOCAL, HEAD_POSE.copy(), 10, 8),
                     Camera("left_wrist", 8, np.eye(4), 10, 8)]
        self.rgb = [np.full((8, 10, 3), i, np.uint8) for i in (1, 2)]

    def test_calibration_matches_world_projection(self):
        for cam in self.cams:
            k, w2c = _calibration(cam)
            xyz = cam.position + cam.rays([[1, 3], [5, 6]]) * np.array([[.2], [.7]])
            expected_uv, expected_z = cam.project(xyz)
            cv = xyz @ w2c[:3, :3].T + w2c[:3, 3]
            pix = cv @ k.T
            np.testing.assert_allclose(pix[:, :2] / pix[:, 2:], expected_uv, atol=1e-4)
            np.testing.assert_allclose(cv[:, 2], expected_z, atol=1e-6)

    def test_independent_baseline(self):
        self.engine.mono.predict.side_effect = lambda rgb, cam: rgb[:, :, 0].astype(np.float32)
        output = self.engine.predict(self.rgb, self.cams)
        self.assertEqual(self.engine.mono.predict.call_count, 2)
        self.engine.mono.model.inference.assert_not_called()
        np.testing.assert_array_equal(output[:, 0, 0], [1, 2])

    def test_joint_single_call_order_sky_and_resize(self):
        raw = np.stack([np.full((4, 5), i, float) for i in (3., 6.)])
        sky = np.zeros_like(raw, bool)
        sky[1, 1, 1] = True
        raw[0, 3, 2] = 0.
        fn = self.engine.mono.model.inference
        fn.return_value = SimpleNamespace(depth=raw, sky=sky)
        output = self.engine.predict(self.rgb, self.cams, joint=True)
        fn.assert_called_once()
        self.engine.mono.predict.assert_not_called()
        self.assertEqual(fn.call_args.kwargs["extrinsics"].shape, (2, 4, 4))
        self.assertEqual(fn.call_args.kwargs["intrinsics"].shape, (2, 3, 3))
        self.assertEqual(output.shape, (2, 8, 10))
        self.assertEqual(output.dtype, np.float32)
        np.testing.assert_array_equal(output[:, 0, 0], [3., 6.])
        self.assertTrue(np.isnan(output[1, 2:4, 2:4]).all())
        self.assertTrue(np.isnan(output[0, 6:8, 4:6]).all())

    def test_restore_unequal_principal_points(self):
        self.cams[1].k = np.array([[8., 0, 3], [0, 8., 5], [0, 0, 1.]])
        self.rgb[0][2:5, 2, 0] = 91
        self.rgb[1][4, 6:9, 0] = 57

        def echo(**kwargs):
            padded = np.stack(kwargs["image"])
            self.assertEqual(padded.shape, (2, 10, 14, 3))
            np.testing.assert_allclose(kwargs["intrinsics"][:, :2, 2], [[6.5, 4.5], [7., 5.]])
            return SimpleNamespace(depth=padded[:, :, :, 0], sky=None)

        self.engine.mono.model.inference.side_effect = echo
        output = self.engine.predict(self.rgb, self.cams, joint=True)
        np.testing.assert_array_equal(output, np.stack(self.rgb)[:, :, :, 0])

    def test_invalid_inputs_fail_before_inference(self):
        with self.assertRaises(ValueError):
            self.engine.predict(self.rgb[:1], self.cams[:1], joint=True)
        with self.assertRaises(ValueError):
            self.engine.predict(self.rgb, self.cams[:1])
        with self.assertRaises(ValueError):
            self.engine.predict(self.rgb, [self.cams[0]] * 2, joint=True)
        self.cams[0].pose[1, 1] = 10
        with self.assertRaises(ValueError):
            self.engine.predict(self.rgb, self.cams, joint=True)
        self.engine.mono.model.inference.assert_not_called()
