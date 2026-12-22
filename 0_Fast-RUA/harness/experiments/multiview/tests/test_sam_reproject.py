"""Isolated geometry and prompt checks without weights or fixture metadata."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from multiview import sam_reproject as guide
from rua_harness.vision.cameras import Camera
from rua_harness.world import TABLE_Z


def frame(mask, shifted=False):
    pose = np.eye(4)
    pose[:3, 3] = [.05 if shifted else 0., 0., TABLE_Z + .50]
    cam = Camera("b" if shifted else "a", 96., pose, 80, 60)
    rgb = np.full((*mask.shape, 3), 140, dtype=np.uint8)
    rgb[mask] = [200, 70, 50]
    return guide.Frame(cam, rgb, ~mask, mask, np.where(mask, .48, .5) * 3.)


class GuidedTests(unittest.TestCase):
    def test_ring_and_rod_reproject_surface_not_hole(self):
        y, x = np.indices((60, 80))
        radius = np.hypot(x - 44, y - 30)
        for mask in ((radius >= 9) & (radius <= 12), (abs(y - 30) <= 1) & (abs(x - 44) <= 14)):
            src = frame(mask)
            moved = np.roll(mask, -10, axis=1)
            dest = frame(moved, True)
            dest.mask = np.zeros_like(mask)
            engine = Mock()
            engine.by_prompt.return_value = [(moved, .8)]
            row = {}
            np.testing.assert_array_equal(guide.match(engine, dest, [src], row), moved)
            u, v = row["click_xy"]
            self.assertTrue(mask[v, u + 10])
            self.assertTrue(moved[v, u])
            self.assertEqual(row["min_coverage"], 1.)
            self.assertEqual(engine.by_prompt.call_args.args[1], [[u, v]])

    def test_reject_unrelated_wide_mask_even_with_same_color(self):
        m = np.zeros((60, 80), bool)
        m[24:36, 34:46] = True
        src, dest = frame(m), frame(m)
        wide = np.zeros_like(m)
        wide[6:-6, 6:-6] = True
        dest.rgb[wide] = [200, 70, 50]
        engine = Mock()
        engine.by_prompt.return_value = [(wide, .99)]
        with self.assertRaisesRegex(ValueError, "no_consistent"):
            guide.match(engine, dest, [src], {})

    def test_skip_unscaled_source_and_do_not_overwrite_input(self):
        for original in [False, True]:
            m = np.zeros((60, 80), bool)
            m[24:36, 34:46] = original
            src, dest = frame(m), frame(np.zeros_like(m), True)
            src.table[:] = False
            engine = Mock()
            with patch.object(guide, "load", return_value=[src, dest]), tempfile.TemporaryDirectory() as d:
                folder = Path(d)
                for f in (src, dest):
                    Image.fromarray(f.mask.astype(np.uint8) * 255).save(folder / f"{f.cam.name}_sam.png")
                originals = [(folder / f"{c}_sam.png").read_bytes() for c in "ab"]
                rows = list(guide.process(engine, folder))
                self.assertEqual(rows[1]["status"], "rejected" if original else "no_anchor")
                self.assertEqual((folder / "a_guided.png").read_bytes(), originals[0])
                self.assertEqual([(folder / f"{c}_sam.png").read_bytes() for c in "ab"], originals)
                with Image.open(folder / "b_guided.png") as result:
                    self.assertFalse(np.asarray(result).any())
            engine.encode.assert_not_called()
