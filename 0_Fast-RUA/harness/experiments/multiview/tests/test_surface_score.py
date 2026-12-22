import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from multiview.surface_score import GUIDED, IDEAL, NATIVE, distances, evaluate


def target(family, **options):
    scene = dict(family=family, center_xy=[0., 0.], table_z=0., size_xyz=[10., 10., 4.],
                 yaw_deg=None, opening_xy=None, floor_z=None, taper=0.)
    scene.update(options)
    return scene


class TestSurface(unittest.TestCase):
    def test_rotated_rectangle_corner_and_no_contact_face(self):
        for family in ("box", "thin"):
            with self.subTest(family=family):
                scene = target(family, center_xy=[1., 2.], table_z=1., yaw_deg=90., size_xyz=[10., 6., 1.])
                points = [[1, 2, 1], [1, 2, 2], [4, 7, 1.5], [7, 11, 1.5], [4, 7, 3]]
                np.testing.assert_allclose(distances(scene, points), [1, 0, 0, 5, 1], atol=1e-12)

    def test_rectangular_cavity(self):
        scene = target("tray", opening_xy=[6., 4.], floor_z=1.)
        np.testing.assert_allclose(distances(scene, [[0, 0, 4], [0, 0, 1], [0, 2, 2], [4, 0, 4], [0, 0, 0]]),
                                   [2, 0, 0, 0, 1])

    def test_round_hole_and_floor(self):
        points = [[0, 0, 0], [0, 0, 1], [3, 0, 2], [5, 0, 3], [0, 0, 4]]
        np.testing.assert_allclose(distances(target("cylinder"), points), [4, 3, 2, 0, 0])
        np.testing.assert_allclose(distances(target("ring", opening_xy=[6., 6.]), points), [3, 3, 0, 0, 3])
        socket = target("socket", opening_xy=[6., 6.], floor_z=1.)
        np.testing.assert_allclose(distances(socket, points), [1, 0, 0, 0, 3])

    def test_bowl_frustum_projection_and_clipping(self):
        scene = target("bowl", opening_xy=[8., 8.], floor_z=1., taper=.5)
        points = [[4, 0, 2], [3, 0, 2], [0, 0, 1], [4.5, 0, 2], [6, 0, 5], [3, 0, -1]]
        np.testing.assert_allclose(distances(scene, points), [0, 0, 0, 1 / np.sqrt(5), np.sqrt(2), 1])

    def test_rod_axis_and_end_caps(self):
        scene = target("rod", size_xyz=[10., 4., 4.])
        np.testing.assert_allclose(distances(scene, [[0, 0, 2], [5, 0, 2], [-5, 2, 2], [8, 6, 2]]),
                                   [2, 0, 0, 5])

    def test_missing_cloud_excluded_from_paired_summary(self):
        with tempfile.TemporaryDirectory() as path:
            for i in (0, 6, 7):
                directory = Path(path) / "scenes" / str(i)
                directory.mkdir(parents=True)
                (directory / "truth.json").write_text(json.dumps(target("box", index=i)))
                points = np.array([[0., 0., 4., 0., 0., 0.], [0., 0., 4.01, 0., 0., 0.]])
                data = {k: points for k in IDEAL}
                if i == 7:
                    del data["hybrid"]
                np.savez(directory / "clouds.npz", **data)
            report = evaluate(Path(path))
            self.assertEqual(report["test_size"], 2)
            self.assertEqual(report["test"]["head"]["n"], 2)
            self.assertEqual(report["paired_ideal_test"]["head"]["n"], 1)
            self.assertAlmostEqual(report["test"]["head"]["median_p90_mm"], 9.)
            self.assertEqual(report["test"]["head"]["median_within_2mm_fraction"], .5)
            self.assertEqual(report["paired_guided_test"]["guided_fused"]["n"], 0)

    def test_partial_native_archives_do_not_change_paired_comparison(self):
        with tempfile.TemporaryDirectory() as path:
            points = np.array([[0., 0., 4., 0., 0., 0.]])
            for i in (6, 7):
                directory = Path(path) / "scenes" / str(i)
                directory.mkdir(parents=True)
                (directory / "truth.json").write_text(json.dumps(target("box", index=i)))
                np.savez(directory / "clouds.npz", **{k: points for k in IDEAL + GUIDED})
                if i == 7:
                    self.assertNotIn("native", evaluate(Path(path))["test"])
                available = NATIVE if i == 6 else NATIVE[:-1]
                np.savez(directory / "native.npz", **{k: points for k in available})
            report = evaluate(Path(path))
            self.assertEqual(report["paired_ideal_native_test"]["native"]["n"], 2)
            self.assertEqual(report["test"]["guided_kept"]["n"], 1)
            self.assertEqual(report["paired_guided_native_test"]["guided_right_wrist"]["n"], 1)
            self.assertEqual(report["paired_guided_test"]["guided_right_wrist"]["n"], 2)
