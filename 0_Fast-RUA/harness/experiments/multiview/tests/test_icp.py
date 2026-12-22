"""Registration must abstain when views cannot constrain a small rigid motion."""
import json
import unittest

import cv2
import numpy as np

from multiview.icp import register


def _corner(seed):
    rng = np.random.default_rng(seed)
    half = np.array([.0335, .026, .021])
    xyz = rng.uniform(-1, 1, (4600, 3)) * half
    j = np.arange(len(xyz))
    xyz[j, j % 3] = half[j % 3]
    return xyz + rng.normal(0, .00006, xyz.shape)


class TestICP(unittest.TestCase):
    def setUp(self):
        self.at = np.array([-.11, .13, .8])
        self.x = _corner(7) + self.at
        self.y = _corner(8) + self.at

    def refused(self, reference, moving, reason):
        result, d = register(reference, moving)
        self.assertFalse(d["accepted"])
        self.assertEqual(d["reason"], reason)
        np.testing.assert_array_equal(result, moving)
        json.dumps(d, allow_nan=False)

    def test_independent_sampling_with_rotation_and_outliers(self):
        r = cv2.Rodrigues(np.radians([.3, -.4, .866]))[0]
        moved = (self.y - self.at) @ r.T + self.at + [.0012, .0008, .0015]
        moved[:200, 0] += .03
        original = moved.copy()
        aligned, d = register(self.x, moved)
        json.dumps(d, allow_nan=False)
        self.assertTrue(d["accepted"], d)
        self.assertAlmostEqual(d["rotation_deg"], 1., delta=.2)
        self.assertLess(d["after_mm"], d["before_mm"])
        self.assertLess(np.linalg.norm(aligned[200:] - self.y[200:], axis=1).mean(), .0002)
        np.testing.assert_array_equal(original, moved)
        np.testing.assert_allclose(aligned, moved @ np.array(d["rotation"]).T + d["translation_m"])

    def test_reject_no_overlap_and_small_subset(self):
        self.refused(self.x, self.y + .25, "low_overlap")
        self.refused(self.x, self.y[self.y[:, 1] < .11], "low_overlap")

    def test_flat_or_collapsed(self):
        self.x[:, 2] = .8
        self.refused(self.x, self.x + .001, "degenerate_geometry")
        self.refused(self.y, np.zeros_like(self.x), "too_few_voxels")

    def test_reject_unchanged_and_excessive(self):
        self.refused(self.x, self.x, "no_validation_gain")
        self.refused(self.x, self.y + [.005, 0, 0], "correction_limit")

    def test_invalid(self):
        self.refused(self.x, self.y[:30], "too_few_points")
        self.refused(self.x, self.y[:, :2], "invalid_input")
        self.y[0] = np.nan
        self.refused(self.x, self.y, "invalid_input")
