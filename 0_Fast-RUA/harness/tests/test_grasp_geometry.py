"""Analytic heights and synthetic poses. No scene or inference dependencies."""
import unittest

import numpy as np

from rua_harness.motion.grasp_geometry import TABLE_MARGIN_M, grasp_metrics, table_clearance
from rua_harness.motion.pose import rotation_of
from rua_harness.motion.rig import ROBODOJO


class GraspGeometryTests(unittest.TestCase):
    def setUp(self):
        self.rig = ROBODOJO.on_table(.83)
        self.top = self.rig.table_z + .06

    def test_one_open_finger_can_hit_table_despite_clear_centre(self):
        z = self.rig.table_z + .031
        pads = np.array([[.1, .1, z]] * 3)
        rotations = [rotation_of(60, 25, roll) for roll in [90, -90, 0]]
        clearance, depth, score = grasp_metrics(self.rig, pads, rotations, self.top)
        self.assertGreater(z - .013 - self.rig.table_z, TABLE_MARGIN_M)
        self.assertTrue((clearance[:2] < 0).all())
        self.assertGreater(clearance[2], TABLE_MARGIN_M)
        np.testing.assert_allclose(clearance[0], clearance[1], atol=1.e-6)
        self.assertLess(depth[2], depth[0])
        np.testing.assert_allclose(score, 1.)  # even a deep grip can hit the table

    def test_clearance_uses_full_hand_and_measured_table(self):
        # At a horizontal approach the palm is much wider than the distal pads.
        pads = [[.1, .1, self.rig.table_z + .075]]
        rotations = [rotation_of(0, 0, 90)]
        clearance = table_clearance(self.rig, pads, rotations)
        self.assertLess(clearance[0], 0.)
        shifted = self.rig.on_table(self.rig.table_z - .02)
        np.testing.assert_allclose(table_clearance(shifted, pads, rotations), clearance + .02)

    def test_shallow_partial_and_deep_pinch(self):
        pads = [[.12, 0., self.top - d] for d in [.001, .006, .012, .021]]
        rotations = [rotation_of(90., 0., 90.)] * len(pads)
        clearance, depth, score = grasp_metrics(self.rig, pads, rotations, self.top)
        np.testing.assert_allclose(clearance, np.array(pads)[:, 2] - .013 - self.rig.table_z)
        np.testing.assert_allclose(depth, self.top - np.array(pads)[:, 2] - .0024)
        self.assertTrue(np.all(np.diff(score) > 0))
        self.assertEqual(score[0], 0.)
        self.assertEqual(score[-1], 1.)

    def test_empty_batch_and_invalid_geometry(self):
        for v in grasp_metrics(self.rig, np.empty((0, 3)), np.empty((0, 3, 3)), self.top):
            self.assertEqual(v.shape, (0,))
        with self.assertRaises(ValueError):
            table_clearance(self.rig, [[0., 0., np.nan]], [np.eye(3)])
        with self.assertRaises(ValueError):
            table_clearance(self.rig, [[0., 0., .85]], np.eye(3))
        with self.assertRaises(ValueError):
            grasp_metrics(self.rig, [[0., 0., .85]], [np.eye(3)], np.nan)
