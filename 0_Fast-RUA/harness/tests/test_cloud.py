"""CPU-only checks using analytic rays from a tilted pinhole camera."""

import unittest

import numpy as np

from rua_harness.vision.cameras import Camera
from rua_harness.vision.cloud import build_cloud


class SingleViewCloudTests(unittest.TestCase):
    def setUp(self):
        h, w = 72, 96
        pose = np.array([[1, 0, 0, 0.2], [0, 0.8, -0.6, -0.3],
                         [0, 0.6, 0.8, 1.4], [0, 0, 0, 1]])
        k = np.array([[100, 0, 45], [0, 90, 37], [0, 0, 1]])
        self.camera = Camera("test", 100, pose, w, h, k=k)
        self.rgb = np.zeros((h, w, 3), np.uint8)
        self.target = np.zeros((h, w), bool)
        self.target[16:52, 30:66] = True
        self.support = ~self.target
        self.y, self.x = np.indices((h, w))
        self.plane_z = 0.4
        self.unit_m = 0.25
        self.dy = (self.y - 37) / 90
        # A 12 cm raised patch. Optical depth varies even on the flat support.
        self.relative = (1 - 0.12 * self.target) / (0.8 + 0.6 * self.dy) / self.unit_m

    def reconstruct(self):
        return build_cloud(self.rgb, self.relative, self.target, self.support, self.camera, self.plane_z)

    def test_obstacles_include_non_table_objects_and_exclude_robot_and_full_target(self):
        from rua_harness.vision.cloud import build_grasp_scene
        robot = np.zeros_like(self.target)
        robot[10:25, 18:40] = True
        self.support[25:35, 76:80] = False
        self.relative[20, 44] *= 3
        self.relative[5, 5] = np.nan
        scene = build_grasp_scene(self.rgb, self.relative, self.target, self.support,
                                  robot, self.camera, self.plane_z)
        uv, _ = self.camera.project(scene.background)
        wanted = ~(self.target | robot) & np.isfinite(self.relative)
        np.testing.assert_array_equal(np.rint(uv), np.argwhere(wanted)[:, ::-1])
        x, y = scene.target.uv.T
        self.assertFalse(robot[y, x].any())
        self.assertEqual(len(x), np.count_nonzero(self.target & ~robot) - 1)
        self.assertEqual(scene.background.dtype, np.float32)

    def test_metric_points_and_source_pixels(self):
        cloud = self.reconstruct()
        self.assertAlmostEqual(cloud.scale, self.unit_m)
        self.assertLess(cloud.plane_p90_abs_m, 1e-6)
        y, x = np.nonzero(self.target)
        np.testing.assert_array_equal(cloud.uv, np.column_stack([x, y]))
        z = self.relative[y, x] * self.unit_m
        np.testing.assert_allclose(cloud.xyz_m[:, 0], 0.2 + z * (x - 45) / 100, atol=1e-6)
        np.testing.assert_allclose(cloud.xyz_m[:, 1], -0.3 + z * (0.6 - 0.8 * self.dy[y, x]), atol=1e-6)
        np.testing.assert_allclose(cloud.xyz_m[:, 2], 0.52, atol=1e-6)

    def test_isolated_spike_and_missing_depth(self):
        self.relative[23, 40] *= 3
        self.relative[30, 43:46] = [np.nan, np.inf, 0]
        expected = self.target.copy()
        expected[23, 40] = expected[30, 43:46] = False
        np.testing.assert_array_equal(self.reconstruct().uv, np.argwhere(expected)[:, ::-1])

    def test_below_plane_patch_kept_for_diagnostics(self):
        self.relative[25:30, 45:50] *= 1.02 / 0.88
        heights = self.reconstruct().xyz_m[:, 2] - self.plane_z
        self.assertEqual((heights < 0).sum(), 25)
        np.testing.assert_allclose(heights[heights < 0], -0.02, atol=1e-6)

    def test_target_cannot_supply_calibration(self):
        for support in (np.zeros_like(self.support), self.target.copy()):
            self.support = support
            with self.assertRaisesRegex(ValueError, "support"):
                self.reconstruct()

    def test_holdout_does_not_change_scale(self):
        # At this resolution, the alternating validation blocks are 4 by 4.
        holdout = (self.x // 4 + self.y // 4) % 2 == 1
        self.relative[self.support & holdout] *= 1.1
        cloud = self.reconstruct()
        self.assertAlmostEqual(cloud.scale, self.unit_m)
        self.assertAlmostEqual(cloud.plane_median_abs_m, 0.1, places=6)

    def test_misaligned_grids_rejected(self):
        for key in ("rgb", "relative", "target", "support"):
            with self.subTest(key=key):
                original = getattr(self, key)
                setattr(self, key, original[:-1])
                with self.assertRaisesRegex(ValueError, "pixel grid"):
                    self.reconstruct()
                setattr(self, key, original)


if __name__ == "__main__":
    unittest.main()
