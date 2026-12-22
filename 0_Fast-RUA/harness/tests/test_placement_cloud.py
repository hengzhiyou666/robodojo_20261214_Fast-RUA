"""Synthetic world geometry and pinhole RGB reconstructions only."""
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from rua_harness.robot.results import Mask, Thing
from rua_harness.vision.cameras import Camera
from rua_harness.vision.cloud import build_grasp_scene
from rua_harness.vision.placement_cloud import analyze_cloud, placement_cloud


class OpeningTests(unittest.TestCase):
    def shape(self, mode):
        # Grid in millimetres, translated and rotated into world coordinates.
        y, x = np.mgrid[-60:61, -90:91].reshape(2, -1)
        outer = (abs(x) < 80) & (abs(y) < 50)
        inside = (abs(x - 8) < 46) & (abs(y) < 23)
        if mode == "round":
            outer, inside = np.hypot(x, y) <= 60, np.hypot(x, y) < 46
        if mode == "two":
            inside &= abs(x) > 4
        z = np.where(inside, 22., 80.)
        if mode == "solid":
            z[:] = 80
        if mode == "missing":
            outer &= ~inside
        if mode == "broken":
            outer &= ~((x < 0) & (abs(y) < 12))
        if mode == "partial":
            outer &= ~((abs(x) < 12) & (abs(y) < 12))
        if mode == "tilted":
            z[inside] += .2 * x[inside]
        if mode == "table":
            z[inside] = 0
        c, s = np.cos(np.deg2rad(37)), np.sin(np.deg2rad(37))
        return np.column_stack((x * c - y * s, x * s + y * c, z))[outer] / 1000 + [.2, .1, .74]

    def inspect(self, mode, **kwargs):
        return analyze_cloud(self.shape(mode), uncertainty_m=.001, table_z=.74, **kwargs)

    def test_offset_slot_and_world_axis(self):
        cloud = self.inspect("slot")
        gap = cloud.opening
        self.assertAlmostEqual(cloud.yaw_deg, 37., places=2)
        self.assertAlmostEqual(gap.yaw_deg, 37., delta=.4)
        self.assertFalse(gap.round)
        np.testing.assert_allclose(gap.center_xy, [.20639, .10481], atol=.001)
        self.assertTrue(.078 < gap.size_xy[0] < .092)
        self.assertTrue(.035 < gap.size_xy[1] < .046)
        self.assertAlmostEqual(gap.floor_z, .762)
        self.assertAlmostEqual(gap.max_descent_m, .056)

    def test_circular_aperture_and_uncertainty(self):
        cloud = self.inspect("round")
        self.assertIsNone(cloud.yaw_deg)
        self.assertTrue(cloud.opening.round)
        self.assertTrue(.08 < cloud.opening.size_xy[0] <= .092)
        self.assertEqual(cloud.opening.size_xy[0], cloud.opening.size_xy[1])
        uncertain = analyze_cloud(cloud.xyz_m, uncertainty_m=.005)
        self.assertLess(uncertain.opening.max_descent_m, cloud.opening.max_descent_m)

    def test_no_invented_aperture(self):
        for mode in ("solid", "broken", "missing", "two"):
            with self.subTest(mode=mode):
                self.assertIsNone(self.inspect(mode).opening)

    def test_unverified_floor_or_intrusion_blocks_descent(self):
        for mode in ("partial", "tilted", "table", "slot"):
            with self.subTest(mode=mode):
                obstacle = [[.2, .1, .8]] if mode == "slot" else None
                gap = self.inspect(mode, background_m=obstacle).opening
                self.assertIsNone(gap.floor_z)
                self.assertEqual(gap.max_descent_m, 0.)

    def test_far_context_removed_without_including_neighbour_in_target(self):
        points = self.shape("solid")
        cloud = analyze_cloud(points, uncertainty_m=.002, background_m=[[.3, .1, .82], [1., .3, .89]])
        np.testing.assert_array_equal(cloud.xyz_m, points)
        np.testing.assert_allclose(cloud.background_m, [[.3, .1, .82]])

    def test_high_obstacle_above_descent_column_still_blocks(self):
        cloud = self.inspect("slot", background_m=[[.2, .1, 1.1]])
        self.assertEqual(len(cloud.background_m), 1)
        self.assertEqual(cloud.opening.max_descent_m, 0.)

    def test_invalid_or_insufficient_cloud(self):
        for points in (np.ones((10, 3)), np.zeros((500, 3)), np.full((300, 3), np.nan)):
            with self.assertRaises(ValueError):
                analyze_cloud(points, uncertainty_m=.001)
        with self.assertRaises(ValueError):
            analyze_cloud(self.shape("slot"), uncertainty_m=np.inf)


class FrameTests(unittest.TestCase):
    def setUp(self):
        # A calibrated synthetic image with one selected surface, robot
        # occlusion, an unrelated nearby raised patch, and the table.
        pose = np.eye(4)
        pose[:3, 3] = (.2, -.1, 1.14)
        self.cam = Camera("head", 400., pose, 192, 160)
        y, x = np.indices((160, 192))
        self.target = (abs(x - 95.5) < 44) & (abs(y - 79.5) < 32)
        self.robot = (x < 57) & (y >= 44)
        self.table = ~(self.target | self.robot | (x > 155))
        self.depth = np.where(self.target, .32, np.where(x > 155, .35, .4)) / .25
        self.rgb = np.zeros((*x.shape, 3), np.uint8)
        self.mask = Mask(1, "head", "part", .9, self.target, (52, 48, 139, 111), (95.5, 79.5),
                         int(self.target.sum()), seq=4, frame_id="f4")
        self.item = Thing(3, "part", True, (.2, -.1, .78), .82, (.071, .052, .08), grip_yaw=90.,
                          views=["head"], masks={"head": self.mask}, seq=4, step=8, err_mm=1.,
                          frame_ids={"head": "f4"})
        self.view = SimpleNamespace(image=self.rgb, cam="head", seq=4, camera=self.cam, robot=self.robot)
        scene = SimpleNamespace(mask_and_view=lambda _: (self.mask, self.view), table_words="table",
                                segment=lambda *_a, **_k: [SimpleNamespace(mask=self.table)])
        self.host = SimpleNamespace(scene=scene, snap=SimpleNamespace(seq=4, step=8),
                                    rig=SimpleNamespace(table_z=.74))

    def cached(self):
        return build_grasp_scene(self.rgb, self.depth, self.target, self.table, self.robot, self.cam, .74)

    def test_registered_rgb_only_and_one_prediction(self):
        with patch("rua_harness.vision.wrist_depth.predict", return_value=self.depth) as predict:
            first = placement_cloud(self.host, self.item)
            reused = placement_cloud(self.host, self.item, cam="head", scene=self.cached())
            predict.assert_called_once_with(self.rgb, self.cam)
        np.testing.assert_array_equal(reused.xyz_m, first.xyz_m)
        self.assertEqual(len(first.xyz_m), np.count_nonzero(self.target & ~self.robot))
        self.assertIsNone(first.opening)
        self.assertAlmostEqual(first.top_z, .82, places=5)
        self.assertGreater(first.uncertainty_m, .0017)
        x, y = np.rint(self.cam.project(first.background_m)[0]).astype(int).T
        self.assertFalse((self.target | self.robot)[y, x].any())
        self.assertTrue((x > 155).any())

    def test_enclosed_mask_hole_only_never_supplies_a_floor(self):
        self.target[60:100, 76:116] = False
        self.depth[60:100, 76:116] = .4 / .25
        gap = placement_cloud(self.host, self.item, scene=self.cached()).opening
        self.assertIsNotNone(gap)
        self.assertIsNone(gap.floor_z)
        self.assertEqual(gap.max_descent_m, 0.)

    def test_missing_depth_on_solid_is_not_a_mask_hole(self):
        self.depth[60:100, 76:116] = np.nan
        result = placement_cloud(self.host, self.item, scene=self.cached())
        self.assertIsNone(result.opening)

    def test_wrong_or_missing_selection_rejected_before_prediction(self):
        with patch("rua_harness.vision.wrist_depth.predict") as predict:
            for change in (dict(step=9), dict(seq=3), dict(masks={}), dict(frame_ids={"head": "f3"}),
                           dict(warning="inconsistent"), dict(views=["left_wrist"])):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    placement_cloud(self.host, replace(self.item, **change))
            predict.assert_not_called()

    def test_edited_mask_and_frame_change_during_prediction_are_refused(self):
        self.host.scene.masks = {1: (replace(self.mask, pixels=self.table), self.view)}
        with self.assertRaisesRegex(ValueError, "original"):
            placement_cloud(self.host, self.item, scene=self.cached())
        self.host.scene.masks = {1: (self.mask, self.view)}

        def predict(*args):
            self.host.snap.seq += 1
            return self.depth

        with patch("rua_harness.vision.wrist_depth.predict", side_effect=predict):
            with self.assertRaisesRegex(ValueError, "changed"):
                placement_cloud(self.host, self.item)

    def test_overheight_evidence_is_not_discarded_as_a_speck(self):
        self.depth[74:86, 90:102] = .27 / .25
        with self.assertRaisesRegex(ValueError, "above"):
            placement_cloud(self.host, self.item, scene=self.cached())

    def test_unrelated_cloud_or_background_cannot_replace_target(self):
        scene = self.cached()
        with self.assertRaises(ValueError):
            placement_cloud(self.host, self.item, scene=replace(scene, background=scene.target.xyz_m))
        with self.assertRaises(ValueError):
            wrong = replace(scene.target, xyz_m=scene.background, uv=self.cam.project(scene.background)[0].round())
            placement_cloud(self.host, self.item, scene=replace(scene, target=wrong))
        with self.assertRaises(ValueError):
            placement_cloud(self.host, replace(self.item, center_xyz=(.4, -.1, .78)), scene=scene)
        with self.assertRaises(ValueError):
            bad = replace(scene.target, plane_p90_abs_m=.06)
            placement_cloud(self.host, self.item, scene=replace(scene, target=bad))


if __name__ == "__main__":
    unittest.main()
