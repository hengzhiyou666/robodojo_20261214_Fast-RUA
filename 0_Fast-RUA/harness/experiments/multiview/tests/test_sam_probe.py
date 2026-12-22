"""No GPU or server required."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, call

import numpy as np
from PIL import Image

from multiview import sam_probe as probe


class SamProbeTest(unittest.TestCase):
    def test_all_synthetic_rgb_only(self):
        jobs = list(probe.paths(Path(".")))
        self.assertEqual(len(set(jobs)), 240)
        self.assertTrue(all(p.stem in probe.CAMERAS for p, _ in jobs))
        self.assertEqual({int(p.parent.name[-2:]) for p, _ in jobs}, set(range(10)))

    def test_target_excluded_and_support_fallback(self):
        engine = Mock()
        mask = np.eye(25, dtype=bool)
        engine.by_text.side_effect = [[(mask, .7)], [(mask, .6)], [(np.ones_like(mask), .8)]]
        rgb = np.zeros((25, 25, 3), dtype=np.uint8)
        target, surface, info = probe.segment(engine, rgb, "ring")
        np.testing.assert_array_equal(target, mask)
        np.testing.assert_array_equal(surface, ~mask)
        self.assertEqual(info["support_prompt"], "floor")
        engine.encode.assert_called_once_with(rgb)
        pic = engine.encode.return_value
        self.assertEqual(engine.by_text.call_args_list, [
            call(pic, "ring", max_masks=1, min_score=.25),
            call(pic, "tabletop", max_masks=8, min_score=.1),
            call(pic, "floor", max_masks=8, min_score=.1),
        ])

    def test_no_target_or_table_explicitly_writes_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "head.png"
            Image.new("RGB", (32, 30)).save(path)
            for detected in (True, False):
                engine = Mock()
                area = np.ones((30, 32), bool)
                engine.by_text.side_effect = [[(area, .8)] if detected else [], [], []]
                info = probe.run_frame(engine, path, "bowl")
                self.assertEqual(info["target_pixels"], area.size if detected else 0)
                self.assertIsNone(info["support_prompt"])
                for filename, expected in (("head_sam.png", 255 if detected else 0), ("head_sam_table.png", 0)):
                    with Image.open(path.with_name(filename)) as im:
                        self.assertEqual(im.mode, "L")
                        self.assertEqual(im.size, (32, 30))
                        self.assertEqual(im.getextrema(), (expected, expected))
