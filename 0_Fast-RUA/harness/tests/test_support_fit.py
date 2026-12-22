"""Synthetic registered silhouettes through the public RGB measurement pipeline."""
from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

import numpy as np

from rua_harness.motion.rig import ROBODOJO
from rua_harness.vision.cameras import Camera, HEAD_FOCAL, HEAD_POSE
from rua_harness.vision.scene import Scene, View, silhouette, solid_points
from rua_harness.xpl.grasp_planner import GraspPlanner
from rua_harness.xpl.oblique import _poses, _wrist
from rua_harness.xpl.rim_vision import Rim
from rua_harness.xpl.source_support import verify_support


class TestSupportFit(TestCase):
    def observe(self, heading):
        rig = ROBODOJO
        floor = rig.table_z
        target = Rim(.03, -.10, .06, floor + .09)
        wrist = _wrist("right", rig, *list(_poses(rig, "right", target))[heading])
        head = Camera("head", HEAD_FOCAL, HEAD_POSE)
        scene = Scene("", client=Mock(), oblique_views=True)
        self.addCleanup(scene.close)
        host = SimpleNamespace(rig=rig, snap=SimpleNamespace(seq=1, step=1), log=Mock(),
                               _things=scene.things, scene=scene)
        scene.bind(host)
        pictures, outlines = {}, {}
        xy = (target.x, target.y)
        for cam in (head, wrist):
            base = solid_points(xy, (.085, .075), 0., False, floor, floor + .04)
            part = solid_points(xy, (.04, .03), 0., False, floor + .04, target.top)
            lower = silhouette(cam, base)[0]
            upper = silhouette(cam, part)[0]
            outlines[cam.name] = {"lower": lower & ~upper, "upper": upper}
            image = np.zeros((cam.height, cam.width, 3), np.uint8)
            image[lower], image[upper] = [255, 0, 0], [0, 224, 0]
            pictures[cam.name] = View(cam.name, 1, cam, image, {})
        scene._pictures = lambda _: pictures

        def segment(view, *, text=None, points=None, **kwargs):
            masks = outlines[view.cam]
            mask = masks.get(text)
            if points:
                x, y = np.rint(points[0]).astype(int)
                mask = next((m for m in masks.values() if m[y, x]), None)
            return [] if mask is None else [SimpleNamespace(score=.99, mask=mask, area=mask.sum())]

        scene.segment = segment
        host.dispatch = lambda name, args, kw: scene.measure(*args, **kw)
        bottom = scene.measure(scene.find("head", "lower")[0])
        top = scene.measure(scene.find("head", "upper")[0])
        self.assertTrue(top.on.startswith("something at z"))
        return host, bottom, top

    def test_fit_separately_observed_top_when_lower_hull_overestimates_height(self):
        host, base, top = self.observe(1)
        expected = host.rig.table_z + .04
        self.assertGreater(base.top - expected, .012)
        GraspPlanner(host).locate(top)
        source, support = verify_support(host, top, "right", None)
        self.assertAlmostEqual(support.rig.table_z, expected, delta=.002)
        self.assertEqual(source.on, f"Thing#{base.id}")
        self.assertEqual(support.rig.table_z, source.on_z)
        self.assertGreater(base.top - expected, .012)  # no revision of the original observation
        self.assertTrue(top.on.startswith("something at z"))
        host._things = lambda: [base, top, replace(base, id=9)]
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            verify_support(host, top, "right", None)

    def test_mismatched_tangent_planes_reject_even_with_same_support_prior(self):
        host, _, top = self.observe(0)
        with self.assertRaisesRegex(ValueError, "two-view fit"):
            verify_support(host, top, "right", None)
