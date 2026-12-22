import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, call

import numpy as np

from multiview.capture import cameras, image, save
from multiview.fixtures import make_scene, render
from multiview.production_probe import MODES, replay, score, trial


class TestProductionProbe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.truth = make_scene("box", 0)
        cls.frames = {c.name: (c, *render(cls.truth, c)[:2])
                      for c in cameras([*cls.truth["center_xy"], .79], .25)}

    def test_one_preselected_wrist_and_unchanged_uncertainty(self):
        supply = Mock(side_effect=self.frames.__getitem__)
        baseline = trial(supply, refine=False)
        improved = trial(supply, refine=True)
        self.assertEqual(supply.call_args_list, [call("head"), call(baseline["chosen"])] * 2)
        self.assertFalse(baseline["refined"])
        self.assertTrue(improved["refined"])
        self.assertEqual(baseline["estimate"]["uncertainty_mm"], improved["estimate"]["uncertainty_mm"])

    def test_no_arm_without_a_head_outline(self):
        head = self.frames["head"]
        supply = Mock(return_value=(*head[:2], np.zeros_like(head[2])))
        self.assertEqual(trial(supply, refine=True)["failure"], "missing_head")
        supply.assert_called_once_with("head")

    def test_empty_mask_recovery_and_common_denominator(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "scenes" / "sample"
            folder.mkdir(parents=True)
            save(folder / "cameras.json", {c.name: dict(pose=c.pose, focal=c.focal)
                                           for c, _, _ in self.frames.values()})
            for name, (_, rgb, mask) in self.frames.items():
                image(folder / f"{name}.png", rgb[:, :, ::-1])
                image(folder / f"{name}_sam.png", mask.astype(np.uint8) * (0 if name == "head" else 255))
                image(folder / f"{name}_recovered.png", mask.astype(np.uint8) * 255)
            # No labels exist in the observation directory during measurement.
            row = replay(folder, root)
            self.assertEqual(row["recovered"], ["head"])
            save(folder / "truth.json", self.truth)
            report = score([row], root)
            self.assertEqual([report["all"][m]["returned"] for m in MODES], [0, 0, 1])
            self.assertEqual([report["common"][m]["returned"] for m in MODES], [0, 0, 0])
            self.assertEqual(report["all"]["refined_crop"]["clear"]["returned"], 1)
            self.assertEqual(report["all"]["refined_crop"]["warned"]["returned"], 0)
            wrist = row["results"]["refined_crop"]["chosen"]
            image(folder / f"{wrist}_recovered.png", np.zeros_like(self.frames[wrist][2], np.uint8))
            with self.assertRaisesRegex(ValueError, "pre-existing detection"):
                replay(folder, root)
