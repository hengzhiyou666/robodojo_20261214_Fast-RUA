"""Properties of the added calibration-stress diagnostics."""
import unittest

import numpy as np

from multiview.capture import cameras
from multiview.fixtures import make_scene, render
from multiview.stress import SEED, evaluate, summarize, variants


class StressTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = make_scene("box", 0)
        x, y = cls.scene["center_xy"]
        cls.cams = cameras([x - .012, y + .01, cls.scene["table_z"] + .025], .24)
        cls.masks = [render(cls.scene, c)[1] for c in cls.cams]
        other_scene = make_scene("cylinder", 1)
        donor = cameras([*other_scene["center_xy"], other_scene["table_z"] + .025], .252)
        cls.wrong = render(other_scene, donor[1])[1]
        cls.groups = variants(cls.cams, cls.masks, cls.wrong, np.random.default_rng(SEED))

    def test_perturbations_are_repeatable_and_have_the_stated_norms(self):
        cams, masks = self.groups["wrist_perturbed"]
        again = variants(self.cams, self.masks, self.wrong, np.random.default_rng(SEED))
        self.assertIs(cams[0], self.cams[0])
        self.assertIs(masks, self.masks)
        for i in (1, 2):
            delta = cams[i].position - self.cams[i].position
            rotation = cams[i].pose[:3, :3] @ self.cams[i].pose[:3, :3].T
            angle = np.degrees(np.arccos((rotation.trace() - 1) / 2))
            self.assertAlmostEqual(np.linalg.norm(delta), .001)
            self.assertAlmostEqual(angle, .25, delta=.0005)
            np.testing.assert_array_equal(cams[i].pose, again["wrist_perturbed"][0][i].pose)

    def test_shared_horizontal_shift_is_not_in_the_reprojection_residual(self):
        actual = evaluate(self.cams, self.masks, self.scene)["metrics"]
        shifted = evaluate(*self.groups["shared_shift"], self.scene)["metrics"]
        self.assertAlmostEqual(shifted["dx_mm"] - actual["dx_mm"], 3.)
        for field in ("residual_px", "top_mm", "size_mm"):
            self.assertAlmostEqual(shifted[field], actual[field])

    def test_only_left_mask_changes(self):
        for case in ("mismatched", "occluded"):
            cams, masks = self.groups[case]
            self.assertIs(cams, self.cams)
            for i in (0, 2):
                self.assertIs(masks[i], self.masks[i])
            self.assertFalse(np.array_equal(masks[1], self.masks[1]))
        self.assertIs(self.groups["mismatched"][1][1], self.wrong)
        self.assertLess(self.groups["occluded"][1][1].sum(), self.masks[1].sum())

    def test_rejected_measurements_never_count_as_zero_error(self):
        accepted = evaluate(*self.groups["shared_shift"], self.scene)
        failed = evaluate(self.cams[:1], self.masks[:1], self.scene)
        self.assertFalse(failed["accepted"])
        self.assertEqual(summarize([failed])["metrics"], {})
        summary = summarize([accepted, failed])
        self.assertEqual((summary["total"], summary["accepted"], summary["rejected"]), (2, 1, 1))
        self.assertEqual(summary["metrics"]["xy_mm"]["p90"], accepted["metrics"]["xy_mm"])
