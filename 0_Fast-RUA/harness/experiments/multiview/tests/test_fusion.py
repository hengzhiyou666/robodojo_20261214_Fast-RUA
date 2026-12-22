import unittest
from pathlib import Path
import tempfile

import numpy as np

from multiview.capture import cameras
from multiview.estimate import measure, ply
from multiview.fusion import Cloud, EMPTY, choose_fit, consistent_colour, fuse, reproject
from multiview.infer import MODES


class FusionTests(unittest.TestCase):
    def test_voxel_density_cannot_buy_extra_votes(self):
        grid = np.arange(40) * .002 + .0002
        points = np.column_stack((grid, np.zeros((40, 5))))
        shifted = points + np.array([.0005, 0., 0., 0., 0., 0.])
        a = Cloud(np.repeat(points, 10, axis=0), 1., 1., 1.)
        b = Cloud(shifted, 1., 1., 1.)
        expected = grid + .00025
        np.testing.assert_allclose(fuse([a, b])[:, 0], expected, atol=1e-8)
        np.testing.assert_allclose(fuse([b, a])[:, 0], expected, atol=1e-8)

    def test_reprojection_veto(self):
        cams = cameras([0., 0., .79], .24)
        points = np.array([[0., 0., .79], [0., .1, .79], [0., 0., 1.5]])
        masks = []
        for c in cams:
            m = np.zeros((480, 640), bool)
            x, y = np.rint(c.pixel(points[0])).astype(int)
            m[y, x] = True
            masks.append(m)
        self.assertEqual(reproject(points, cams, masks).tolist(), [True, False, False])
        masks[0][:] = False
        self.assertFalse(reproject(points, cams, masks).any())

    def test_different_colours(self):
        images = [np.tile(np.array(c, np.uint8), (10, 10, 1)) for c in ([255, 5, 1], [5, 255, 1])]
        self.assertFalse(consistent_colour(images, [np.ones((10, 10), bool)] * 2))

    def test_conflicting_pairs(self):
        a = dict(kind="rect", center_xy=[0, .01], top_z=.817, residual_px=2.)
        b = dict(a, center_xy=[0, .07])
        fits = dict(head_left=None, head_right=a, wrists=b, triple=None)
        self.assertIsNone(choose_fit(fits))
        fits["head_right"] = None
        self.assertIs(choose_fit(fits), b)

    def test_all_empty_no_measurement_or_fallback(self):
        cams = cameras([0., 0., .79], .24)
        masks = [np.zeros((480, 640), bool)] * 3
        depths = {k: np.ones((len(v), 480, 640), np.float32) for k, v in MODES.items()}
        result, clouds = measure(cams, [np.zeros((480, 640, 3), np.uint8)]*3, masks, masks, depths)
        self.assertFalse(any(result["methods"].values()))
        self.assertFalse(any(len(p) for p in clouds.values()))

    def test_empty_ply(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "unavailable.ply"
            ply(path, EMPTY)
            self.assertIn(b"element vertex 0", path.read_bytes())
