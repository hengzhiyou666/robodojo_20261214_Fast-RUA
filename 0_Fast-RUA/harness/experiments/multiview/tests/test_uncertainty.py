import unittest

from multiview.capture import cameras
from multiview.score import errors, paired
from multiview.uncertainty import bounds, calibrate, coverage, proxies


class ErrorTests(unittest.TestCase):
    def test_disjoint_split(self):
        with self.assertRaises(ValueError):
            calibrate([dict(split="test")])
        with self.assertRaises(ValueError):
            coverage([dict(split="calibration")], {})

    def test_small_sample_does_not_invent_confidence(self):
        r = dict(scale=dict(z_mm=1.), errors=dict(z_mm=1.), split="calibration")
        self.assertEqual(bounds(calibrate([r]*8), r["scale"]), {})
        self.assertEqual(bounds(calibrate([r]*9), r["scale"]), dict(z_mm=1.))

    def test_scale_depends_on_fit_and_no_false_floor_bound(self):
        cams = cameras([0., 0., .795], .245)
        estimate = dict(center_xy=[0., 0.], top_z=.79, views=[1, 2], yaw_deg=None,
                        residual_px=.5, opening=dict(residual_px=1., floor_z=None))
        scales = proxies(cams, estimate)
        self.assertNotIn("yaw_deg", scales)
        self.assertNotIn("floor_mm", scales)
        self.assertGreater(proxies(cams, dict(estimate, residual_px=2.))["z_mm"], scales["z_mm"])
        self.assertEqual(proxies(cams, None), {})

    def test_quantile_and_conditional_coverage(self):
        rows = [dict(scale=dict(z_mm=2.), errors=dict(z_mm=i), split="calibration") for i in range(1, 20)]
        model = calibrate(rows)
        self.assertEqual(bounds(model, dict(z_mm=2.)), dict(z_mm=18.))
        values = coverage([dict(r, split="test") for r in rows], model)["z_mm"]
        self.assertEqual((values["covered"], values["evaluated"]), (18, 19))

    def test_axis_wrap_and_paired_denominator(self):
        scene = dict(center_xy=[0., 0.], size_xyz=[.1, .02, .03], top_z=.8, yaw_deg=89., opening_xy=None)
        estimate = dict(center_xy=[.003, .004], size_xy=[.1, .02], top_z=.8, yaw_deg=-89.)
        e = errors(scene, estimate)
        self.assertAlmostEqual(e["xy_mm"], 5.)
        self.assertAlmostEqual(e["yaw_deg"], 2.)
        rows = [dict(method=m, name=str(i), errors=e if i == 0 or m == "a" else {})
                for m in ("a", "b") for i in range(2)]
        self.assertEqual(paired(rows, "a", "b")["xy_mm"]["before"]["n"], 1)
