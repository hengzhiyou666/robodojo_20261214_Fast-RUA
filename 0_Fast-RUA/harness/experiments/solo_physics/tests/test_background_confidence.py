"""Depth spill and real obstacles in a synthetic wrist image."""
import unittest

import numpy as np

from rua_harness.vision.cameras import Camera
from solo_physics.background_confidence import build_grasp_scene


class BackgroundConfidenceTests(unittest.TestCase):
    def setUp(self):
        angle = np.radians(35)
        c, s = np.cos(angle), np.sin(angle)
        self.plane_z = .765
        pose = np.array([[1, 0, 0, .07], [0, c, -s, -.11],
                         [0, s, c, 1.03], [0, 0, 0, 1.]])
        self.camera = Camera("right_wrist", 145., pose, width=160, height=120)
        shape = (self.camera.height, self.camera.width)
        self.target = np.zeros(shape, dtype=bool)
        self.target[25:95, 61:112] = True
        self.support = ~self.target
        self.robot = np.zeros(shape, dtype=bool)
        self.rgb = np.full((*shape, 3), [173, 153, 127], dtype=np.uint8)
        self.rgb[self.target] = [218, 97, 33]
        self.height = .08 * self.target.astype(float)
        self.height[38:82, 60] = .025
        self.height[38:82, 59] = .013
        self.y, self.x = np.indices(shape)

    def scene(self):
        camera = self.camera
        vertical_ray = (-(self.y - camera.cy) / camera.fy * camera.pose[2, 1]
                        - camera.pose[2, 2])
        relative = (self.plane_z + self.height - camera.position[2]) / vertical_ray / .4
        return build_grasp_scene(self.rgb, relative, self.target, self.support, self.robot, camera,
                                 self.plane_z)

    def point(self, cloud, pixel):
        uv, _ = self.camera.project(cloud)
        match = np.flatnonzero((np.rint(uv) == pixel).all(axis=1))
        self.assertEqual(len(match), 1, f"expected one point from pixel {pixel}")
        return cloud[match[0]]

    def assert_preserved(self, scene, pixel):
        original = self.point(scene.background, pixel)
        np.testing.assert_array_equal(self.point(scene.collision_background, pixel), original)

    def test_only_collision_background_snaps_spill_to_plane_on_the_same_ray(self):
        scene = self.scene()
        for x, height in ((59, .013), (60, .025)):
            with self.subTest(x=x):
                pixel = (x, 60)
                original = self.point(scene.background, pixel)
                corrected = self.point(scene.collision_background, pixel)
                self.assertAlmostEqual(original[2], self.plane_z + height, places=6)
                np.testing.assert_allclose(corrected, self.camera.on_plane([pixel], self.plane_z)[0],
                                           atol=1e-6)
        self.assertEqual(len(scene.background), len(scene.collision_background))
        self.assert_preserved(scene, (54, 60))
        self.assertAlmostEqual(scene.target.xyz_m[:, 2].mean(), self.plane_z + .08, places=6)

    def test_thin_distinct_obstacle_remains_occupied_even_if_labelled_table(self):
        # A one-pixel strip immediately beside the target, under a broad SAM table mask.
        self.rgb[38:82, 60] = [41, 166, 195]
        self.height[38:82, 60] = .045
        scene = self.scene()
        self.assert_preserved(scene, (60, 60))
        self.assertAlmostEqual(self.point(scene.collision_background, (60, 60))[2],
                               self.plane_z + .045, places=6)

    def test_table_coloured_obstacle_without_local_plane_support_is_not_flattened(self):
        # Constant height over a narrow strip. The colour alone is indistinguishable from the table.
        self.height[38:82, 52:61] = .039
        self.assert_preserved(self.scene(), (60, 60))

    def test_flat_one_or_two_pixel_table_coloured_obstacle_is_preserved(self):
        for width in (1, 2):
            with self.subTest(width=width):
                self.height[38:82, 59:61] = 0.
                self.height[38:82, 61 - width:61] = .039
                scene = self.scene()
                self.assert_preserved(scene, (60, 60))
                if width == 2:
                    self.assert_preserved(scene, (59, 60))
                self.assertIsNone(scene.mixed_edge)

    def blend_edge(self):
        target_rgb = self.rgb[60, 61].astype(float)
        table_rgb = self.rgb[60, 58].astype(float)
        self.rgb[38:82, 60] = np.rint(.65 * target_rgb + .35 * table_rgb)
        self.rgb[38:82, 59] = np.rint(.30 * target_rgb + .70 * table_rgb)
        self.support[38:82, 60] = False

    def test_mixed_pixels_record_correspondence_without_editing_raw_cloud(self):
        self.blend_edge()
        scene = self.scene()
        self.assertIsNotNone(scene.mixed_edge)
        edge = scene.mixed_edge
        self.assertIs(edge.camera, self.camera)
        np.testing.assert_array_equal(edge.uv, self.camera.project(scene.background[edge.indices])[0].round())
        self.assertIn((60, 60), map(tuple, edge.uv))
        self.assertNotIn((59, 60), map(tuple, edge.uv))
        self.assert_preserved(scene, (60, 60))
        self.assert_preserved(scene, (59, 60))

    def test_foreign_colour_and_occluded_profile_do_not_supply_edge_evidence(self):
        for fault in ("independent boundary", "occluded anchor"):
            with self.subTest(fault=fault):
                self.setUp()
                self.blend_edge()
                if fault == "independent boundary":
                    self.rgb[38:82, 60] = [41, 166, 195]
                else:
                    self.robot[38:82, 57] = True
                scene = self.scene()
                self.assertTrue(scene.mixed_edge is None or (60, 60) not in map(tuple, scene.mixed_edge.uv))
                self.assert_preserved(scene, (60, 60))

    def test_unreliable_plane_and_non_wrist_views_use_raw_depth(self):
        for fault in ("unreliable plane", "head camera"):
            with self.subTest(fault=fault):
                self.setUp()
                self.blend_edge()
                if fault == "unreliable plane":
                    self.height[::2, :36] = .015
                else:
                    self.camera.name = "head"
                scene = self.scene()
                if fault == "unreliable plane":
                    self.assertGreater(scene.target.plane_p90_abs_m, .004)
                self.assertIsNone(scene.mixed_edge)
                np.testing.assert_array_equal(scene.collision_background, scene.background)

    def test_missing_or_ambiguous_evidence_preserves_original_points(self):
        for fault in ("no table label", "no contrast", "above target", "far from target"):
            with self.subTest(fault=fault):
                self.setUp()
                pixel = (60, 60)
                if fault == "no table label":
                    self.support[38:82, 59:61] = False
                elif fault == "no contrast":
                    self.rgb[self.target] = self.rgb[60, 60]
                elif fault == "above target":
                    self.height[38:82, 59:61] = .105
                else:
                    pixel = (44, 60)
                    self.height[38:82, 44] = .025
                self.assert_preserved(self.scene(), pixel)
