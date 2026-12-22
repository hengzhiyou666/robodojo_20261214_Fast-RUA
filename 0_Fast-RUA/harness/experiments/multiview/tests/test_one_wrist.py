import unittest
from unittest.mock import patch

import numpy as np

from multiview.capture import cameras
from multiview.fixtures import make_scene, render
from multiview.one_wrist import measure_selected, quick_measure, select_wrist


class QuickTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.target = make_scene("box", 2)
        cams = cameras([*cls.target["center_xy"], .79], .25)
        cls.head, cls.left, cls.right = [(c, *render(cls.target, c)[:2]) for c in cams]

    def test_two_silhouettes_no_depth_or_fusion(self):
        with patch("multiview.fusion.fuse", side_effect=AssertionError), \
             patch("multiview.one_wrist.reconstruct", side_effect=AssertionError):
            for wrist in (self.left, self.right):
                result = quick_measure(self.head, wrist)
                self.assertIsNone(result["opening"])
                self.assertEqual(result["views"], ["head", wrist[0].name])
                self.assertLess(np.linalg.norm(np.subtract(result["center_xy"], self.target["center_xy"])), .003)
                self.assertLess(abs(result["top_z"] - self.target["top_z"]), .003)

    def test_missing_head_never_guesses(self):
        cam, image, mask = self.head
        empty = np.zeros_like(mask)
        self.assertIsNone(select_wrist(cam, empty))
        with self.assertRaises(ValueError):
            quick_measure((cam, image, empty), self.right)

    def test_preselect_from_head(self):
        c, _, mask = self.head
        m = np.zeros_like(mask)
        m[20:40, 20:40] = True
        self.assertEqual(select_wrist(c, m), "left_wrist")
        self.assertEqual(select_wrist(c, m[:, ::-1]), "right_wrist")
        with self.assertRaises(ValueError):
            quick_measure(self.left, self.right)

    def test_requests_at_most_one_camera(self):
        from unittest.mock import Mock
        supply = Mock(side_effect={"left_wrist": self.left, "right_wrist": self.right}.__getitem__)
        result = measure_selected(self.head, supply)
        supply.assert_called_once_with(result["views"][1])
        supply.reset_mock()
        with self.assertRaises(ValueError):
            measure_selected((*self.head[:2], np.zeros_like(self.head[2])), supply)
        supply.assert_not_called()
