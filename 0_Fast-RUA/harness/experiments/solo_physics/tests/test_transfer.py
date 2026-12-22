"""Scoring must reject a dropped load, a perched placement or an unsettled object."""
import unittest

import numpy as np

from solo_physics.transfer import score
from solo_physics.world import TABLE


class TestTransfer(unittest.TestCase):
    dims = (.06, .034, .04)
    platform = (.10, .10, .03)
    destination = (0., 0.)

    def samples(self):
        def sample(stage, x, z, *contacts):
            pose = np.eye(4)
            pose[:3, 3] = (x, 0., TABLE + z + self.dims[-1]/2)
            return dict(stage=stage, pose=pose.tolist(), contacts=contacts)
        return [sample("start", -.15, 0., "table"),
                sample("move", -.15, .10, "pad1", "pad-1"),
                sample("move", 0., .0365, "pad1", "pad-1"),
                sample("open", 0., .03, "target"),
                sample("end", 0., .03, "target"),
                sample("settled", 0., .03, "target")]

    def passed(self, samples):
        return score(samples, self.dims, self.destination, self.platform)["passed"]

    def test_requires_bilateral_contact_to_release(self):
        samples = self.samples()
        self.assertTrue(self.passed(samples))
        samples[2]["contacts"] = ["pad1"]
        self.assertFalse(self.passed(samples))
        self.assertFalse(self.passed(self.samples()[:3]))

    def test_rejects_overhang_motion_and_hand_support(self):
        samples = self.samples()
        for row in samples[-2:]:
            row["pose"][0][3] = .025
        self.assertFalse(self.passed(samples))
        samples = self.samples()
        samples[-1]["pose"][0][3] = .003
        self.assertFalse(self.passed(samples))
        samples = self.samples()
        samples[-1]["contacts"] = ["pad1", "target"]
        self.assertFalse(self.passed(samples))
