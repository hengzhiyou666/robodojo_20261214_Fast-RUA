"""Test the fit without depth maps or object-class inputs."""
import json
import unittest
from dataclasses import replace

import cv2
import numpy as np

from multiview.capture import cameras
from multiview.contours import fit_contours
from multiview.fixtures import make_scene, render


def example(family="box", index=1):
    scene = make_scene(family, index)
    # Deliberately aim away from the centre and away from the top surface.
    x, y = scene["center_xy"]
    rig = cameras([x - .018, y + .012, scene["table_z"] + .017], .258, 50.)
    masks = [render(scene, cam)[1] for cam in rig]
    return scene, rig, masks


class ContourTests(unittest.TestCase):
    def test_shape_is_selected_from_observations(self):
        for kind, families in (("rect", ["box", "tray", "thin"]),
                               ("round", ["cylinder", "bowl", "ring", "socket"]),
                               ("rod", ["rod"])):
            for family in families:
                scene, rig, masks = example(family)
                for count in (2, 3):
                    with self.subTest(family=family, cameras=count):
                        result = fit_contours(rig[:count], masks[:count], scene["table_z"])
                        json.dumps(result, allow_nan=False)
                        self.assertEqual(result["kind"], kind)
                        self.assertLess(result["residual_px"], 2.)
                        np.testing.assert_allclose(result["center_xy"], scene["center_xy"], atol=.0015)
                        np.testing.assert_allclose(result["size_xy"], scene["size_xyz"][:2], atol=.002)
                        self.assertLess(abs(result["top_z"] - scene["top_z"]), .002)
                        if scene["yaw_deg"] is None:
                            self.assertIsNone(result["yaw_deg"])
                        else:
                            delta = (result["yaw_deg"] - scene["yaw_deg"] + 90.) % 180. - 90.
                            self.assertLess(abs(delta), 1.5)

    def test_camera_order_cannot_determine_result(self):
        scene, rig, masks = example("thin")
        direct = fit_contours(rig, masks, scene["table_z"])
        reverse = fit_contours(rig[::-1], masks[::-1], scene["table_z"])
        for key in ("center_xy", "size_xy", "top_z", "yaw_deg", "residual_px"):
            np.testing.assert_allclose(direct[key], reverse[key], atol=1.e-8)

    def test_disagreeing_boundaries_raise_the_residual(self):
        scene, rig, masks = example("bowl")
        clean = fit_contours(rig, masks, scene["table_z"])
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        masks[1] = cv2.dilate(masks[1].astype(np.uint8), kernel) > 0
        masks[2] = cv2.erode(masks[2].astype(np.uint8), kernel) > 0
        noisy = fit_contours(rig, masks, scene["table_z"])
        self.assertGreater(noisy["residual_px"], clean["residual_px"])
        np.testing.assert_allclose(noisy["center_xy"], scene["center_xy"], atol=.002)

    def test_insufficient_views_and_bad_calibration(self):
        scene, rig, masks = example()
        altered = replace(rig[0], pose=rig[0].pose * 2)
        for cams, targets in ((rig, masks[:2]), (rig[:1], masks[:1]),
                              ([rig[0], rig[0]], [masks[0], masks[0]]),
                              ([altered, *rig[1:]], masks)):
            with self.assertRaises(ValueError):
                fit_contours(cams, targets, scene["table_z"])

    def test_malformed_clipped_or_displaced_mask(self):
        scene, rig, masks = example()
        near = masks[-1]
        edge = np.roll(near, -np.nonzero(near)[1].min(), axis=1)
        for bad in (None, near[:-1], near.astype(np.uint8), np.zeros_like(near),
                    edge, np.roll(near, 100, axis=1)):
            with self.assertRaises(ValueError):
                fit_contours(rig, [*masks[:-1], bad], scene["table_z"])
