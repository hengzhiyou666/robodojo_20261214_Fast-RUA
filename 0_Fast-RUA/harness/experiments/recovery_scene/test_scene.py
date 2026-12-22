"""Independent measurements computed strictly from the rendered camera views."""
import json
import unittest
from unittest.mock import patch

import numpy as np

from . import load_frames


class TestLoadedMasks(unittest.TestCase):
    def setUp(self):
        self.bgr = np.zeros((80, 140, 3), dtype=np.uint8)
        self.bgr[10:40, 15:45, 1] = 230
        self.bgr[20:26, 25:30] = 0
        self.bgr[15:60, 60:105, 2] = 230
        self.bgr[70:75, 10:15, 1] = 230  # ignore a small speck
        self.rows = [dict(id=key, label="cube", found=True, center_xyz=[x, 0, .8], seq=7)
                     for key, x in ((81, .04), (99, -.02), (5, .04))]
        self.rows.append(dict(id=7, label="cube", found=False, seq=7))

    def load(self):
        with (patch("pathlib.Path.read_text", return_value=json.dumps({"observation": self.rows})),
              patch("cv2.imread", return_value=self.bgr)):
            return load_frames(".")["observation"]

    def test_masks_match_saturated_pixels_in_spatial_order(self):
        right, left, duplicate, missing = self.load()
        self.assertFalse(missing.masks)
        a, b = left.masks["head"], right.masks["head"]
        self.assertEqual((a.box, a.area), ((15, 10, 44, 39), 870))
        self.assertEqual(a.pixels.dtype, np.bool_)
        self.assertFalse(a.pixels[22, 27])
        self.assertFalse((a.pixels & b.pixels).any())
        self.assertEqual(b.centroid, (82., 37.))
        self.assertIs(b.pixels, duplicate.masks["head"].pixels)
        self.assertEqual((b.frame_id, b.seq), (right.frame_ids["head"], right.seq))

    def test_missing_component_does_not_reassign_neighbour(self):
        self.bgr[10:40, 15:45] = 0
        with self.assertRaisesRegex(ValueError, "Unresolved RGB"):
            self.load()


class TestRecoveryScene(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from .generate import TABLE, observe, simulate
        cls.table = TABLE
        cls.frames = {}
        for seq, (stage, cameras) in enumerate(simulate(), start=1):
            rows = observe(stage, seq, cameras["head"], cameras["side"])
            cls.frames[stage] = {row["id"]: row for row in rows}

    def test_neighbour_does_not_disappear_behind_screen(self):
        before, hidden = self.frames["visible"], self.frames["occluded"]
        self.assertEqual([11, 12, 13], list(before))
        self.assertFalse(hidden[11]["found"])
        for key in ("center_xyz", "size", "top"):
            self.assertNotIn(key, hidden[11])
            self.assertEqual(before[12][key], hidden[12][key])

    def test_new_id_same_footprint(self):
        earlier = self.frames["visible"][11]
        later = self.frames["recovered"][21]
        self.assertNotEqual(earlier["id"], later["id"])
        np.testing.assert_allclose(earlier["center_xyz"], later["center_xyz"], atol=.0015)
        self.assertGreater(later["step"], earlier["step"])

    def test_rgb_height_and_duplicate(self):
        for name, layers in (("visible", 1), ("partial", 2), ("complete", 3), ("complete_review", 3)):
            self.assertAlmostEqual(self.frames[name][12]["top"] - self.table, .064 * layers, delta=.0015)
        copies = self.frames["duplicate"]
        self.assertEqual(copies[12]["center_xyz"], copies[31]["center_xyz"])

    def test_contact_break_reveals_free_object(self):
        self.assertEqual(set(self.frames["complete"]), {12})
        slipped = self.frames["slipped"]
        self.assertEqual(set(slipped), {12, 13})
        self.assertAlmostEqual(slipped[12]["top"] - self.table, .128, delta=.0015)
        self.assertAlmostEqual(slipped[13]["top"] - self.table, .064, delta=.0015)
        self.assertGreater(abs(slipped[13]["center_xyz"][0] - slipped[12]["center_xyz"][0]), .07)

    def test_no_coordinates_if_views_disagree(self):
        from .generate import observe
        empty = np.zeros((48, 48, 3), dtype=np.uint8)
        with self.assertRaisesRegex(ValueError, "Unresolved RGB"):
            observe("complete", 1, empty, empty)
