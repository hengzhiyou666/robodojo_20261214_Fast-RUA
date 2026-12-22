"""Independent oblique observations. No reference geometry enters the estimator."""
import unittest

import cv2
import numpy as np

from multiview.capture import cameras
from multiview.contours import fit_contours
from multiview.fixtures import make_scene, render
from multiview.opening import refine_opening


def observations(scene):
    # Independent coarse pointing, as in capture.py.
    aim = [*(np.round(np.asarray(scene["center_xy"]) / .04) * .04), .79]
    cams = cameras(aim, .26)
    rgb, masks, _ = zip(*(render(scene, cam) for cam in cams))
    outside = fit_contours(cams, masks, .765)
    return cams[1:], list(rgb[1:]), list(masks[1:]), [np.empty((0, 3))] * 2, outside, .765


class OpeningTests(unittest.TestCase):
    def test_profiles_and_lower_boundary_without_depth(self):
        for kind in ("bowl", "socket", "tray"):
            with self.subTest(kind=kind):
                scene = make_scene(kind, 0)
                estimate = refine_opening(*observations(scene))
                self.assertIsNotNone(estimate)
                self.assertFalse(estimate["through"])
                self.assertEqual(estimate["kind"], "rect" if kind == "tray" else "round")
                np.testing.assert_allclose(estimate["center_xy"], scene["center_xy"], atol=.0015)
                np.testing.assert_allclose(estimate["size_xy"], scene["opening_xy"], atol=.002)
                self.assertAlmostEqual(estimate["floor_z"], scene["floor_z"], delta=.002)

    def test_no_floor_in_a_through_hole_even_with_spurious_cloud(self):
        scene = make_scene("ring", 0)
        args = observations(scene)
        # A few random returns inside a mask gap are not proof of its floor.
        args[3][:] = [np.tile([*args[4]["center_xy"], .768], (60, 1))] * 2
        estimate = refine_opening(*args)
        self.assertIsNotNone(estimate)
        self.assertTrue(estimate["through"])
        self.assertIsNone(estimate["floor_z"])
        np.testing.assert_allclose(estimate["size_xy"], scene["opening_xy"], atol=.002)

    def test_no_opening_from_an_external_silhouette_only(self):
        for kind in ("box", "thin", "cylinder", "rod"):
            with self.subTest(kind=kind):
                self.assertIsNone(refine_opening(*observations(make_scene(kind, 0))))

    def test_invalid_or_repeated_view(self):
        args = observations(make_scene("tray", 0))
        with self.assertRaises(ValueError):
            refine_opening(args[0], [], *args[2:])
        with self.assertRaises(ValueError):
            refine_opening(args[0], args[1], [m[:-1] for m in args[2]], *args[3:])
        with self.assertRaises(ValueError):
            refine_opening(*args[:3], [np.array([[1, 1, np.nan]])] * 2, *args[4:])
        self.assertIsNone(refine_opening(*([v[0], v[0]] for v in args[:4]), *args[4:]))
        args[2][0][:] = False
        self.assertIsNone(refine_opening(*args))

    def test_printed_border_without_depth_is_inconclusive(self):
        cams, images, masks, points, outer, table = observations(make_scene("cylinder", 0))
        # Print a complete dark disc on a flat face, with one edge shared
        # by both cameras, no independently visible lower boundary or step.
        angle = np.linspace(0., 2 * np.pi, 180, endpoint=False)
        xy = np.column_stack((np.cos(angle), np.sin(angle))) * (.32 * min(outer["size_xy"]))
        boundary = np.column_stack((xy + outer["center_xy"], np.full(len(angle), outer["top_z"])))
        for cam, image in zip(cams, images):
            uv = np.rint(cam.project(boundary)[0]).astype(np.int32)
            cv2.fillConvexPoly(image, uv, (15, 15, 15))
        self.assertIsNone(refine_opening(cams, images, masks, points, outer, table))

        # With a step in both recovered depth maps, the edge becomes a
        # possible lip. This cannot supply a measured floor on its own.
        rim = boundary.copy()
        rim[:, :2] += .10 * xy
        interior = np.column_stack((.3 * xy + outer["center_xy"], boundary[:, 2] - .012))
        points[0] = np.vstack((rim, interior))
        self.assertIsNone(refine_opening(cams, images, masks, points, outer, table))
        points[1] = points[0].copy()
        hint = refine_opening(cams, images, masks, points, outer, table)
        self.assertIsNotNone(hint)
        self.assertIsNone(hint["floor_z"])


if __name__ == "__main__":
    unittest.main()
