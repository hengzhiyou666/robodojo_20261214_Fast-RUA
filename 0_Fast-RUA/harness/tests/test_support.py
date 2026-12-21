"""Freshness and target identity for active and passive RGB support measurements."""
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from rua_harness.motion.rig import ROBODOJO
from rua_harness.robot.results import Mask, Thing
from rua_harness.xpl.support import measure_support


def measurement(seq, top=.85, cameras=("head", "left_wrist")):
    masks = {cam: Mask(i, cam, "container", .9, np.ones((12, 12), bool),
                       (0, 0, 11, 11), (5.5, 5.5), 144, seq=seq)
             for i, cam in enumerate(cameras)}
    return Thing(4, "container", True, (.12, -.11, .80), top, (.13, .12, .09),
                 views=list(cameras), err_mm=3., masks=masks, seq=seq, step=seq)


class TestSupport(unittest.TestCase):
    def setUp(self):
        self.host = SimpleNamespace(snap=SimpleNamespace(seq=1, step=1), rig=ROBODOJO,
                                    dispatch=Mock(), log=Mock())

    def test_oblique_remeasurement_uses_stack_top_and_two_current_views(self):
        old = measurement(1, .81, ("head",))
        old.warning = "height from its earlier measurement"
        stack = measurement(2, .90)
        self.host.dispatch.side_effect = [old, stack]

        def move(host, prior, arm, *, view_index):
            self.assertEqual(view_index, 0)
            self.assertEqual(arm, "left")
            self.assertEqual(prior.top, old.top)
            host.snap = SimpleNamespace(seq=2, step=2)
            return SimpleNamespace(name="left_wrist"), Mock(), {}

        with (patch("rua_harness.xpl.support.observe", side_effect=move),
              patch("rua_harness.xpl.support.view_geometry", return_value={"tilt_deg": 35.})):
            xyz = measure_support(self.host, old.masks["head"], inspect_arm="left")
        self.assertEqual(xyz, (.12, -.11, .90))
        self.host.dispatch.assert_called_with("measure", (old,), {"cams": ["head", "left_wrist"]})
        self.assertEqual(self.host.log.call_args.args[0]["seq"], 2)

    def test_passive_remeasurement_does_not_move_or_reuse_old_height(self):
        target = measurement(0, .81)
        self.host.dispatch.return_value = measurement(1)
        with patch("rua_harness.xpl.support.observe") as observe:
            self.assertEqual(measure_support(self.host, target), (.12, -.11, .85))
            observe.assert_not_called()
        self.host.dispatch.assert_called_once_with("measure", (target,), {"cams": "auto"})

    def test_visual_hull_updates_after_another_layer_is_added(self):
        # Exercise the real scene cache, association and hull solver. Only the
        # camera views and segmentation masks are synthetic.
        from rua_harness.vision.cameras import Camera, HEAD_FOCAL, HEAD_POSE
        from rua_harness.vision.scene import Scene, View, silhouette, solid_points
        from rua_harness.xpl.oblique import _poses, _wrist
        from rua_harness.xpl.rim_vision import Rim

        scene = Scene("", client=Mock(), oblique_views=True)
        self.addCleanup(scene.close)
        scene.bind(self.host)
        target = Rim(.03, -.10, .06, ROBODOJO.table_z + .05)
        wrist = _wrist("right", ROBODOJO, *next(_poses(ROBODOJO, "right", target)))
        head = Camera("head", HEAD_FOCAL, HEAD_POSE)
        def pictures(snap):
            return {c.name: View(c.name, snap.seq, c, np.zeros((480, 640, 3), np.uint8), {})
                    for c in (head, wrist)}

        def segment(view, **kwargs):
            top = target.top if view.seq == 1 else target.top + .03
            solid = solid_points((target.x, target.y), (.12, .12), 0., True, ROBODOJO.table_z, top)
            mask, _ = silhouette(view.camera, solid)
            return [SimpleNamespace(score=.99, mask=mask, area=mask.sum())]

        scene._pictures = pictures
        scene.segment = segment
        self.host.dispatch.side_effect = lambda name, args, kw: scene.measure(*args, **kw)
        original = scene.measure(scene.find("head", "container")[0])
        self.host.snap = SimpleNamespace(seq=2, step=2)
        updated = measure_support(self.host, original)
        self.assertAlmostEqual(updated[2], target.top + .03, delta=.01)
        self.assertGreater(updated[2], original.top + .015)

    def test_do_not_reuse_old_mask_even_if_thing_sequence_could_be_current(self):
        with self.assertRaisesRegex(ValueError, "Old support"):
            measure_support(self.host, measurement(0).masks["head"])
        self.host.dispatch.assert_not_called()

    def test_reject_ambiguous_stale_or_single_view_result(self):
        target = measurement(1)
        bad_masks = {**target.masks, "head": replace(target.masks["head"], seq=0)}
        for bad in [measurement(0), measurement(1, cameras=("head",)), replace(target, masks=bad_masks),
                    replace(target, id=8), replace(target, center_xyz=(-.2, -.1, .81)),
                    replace(target, found=False), replace(target, on="held by left"),
                    replace(target, top=float("nan")), replace(target, warning="partly hidden"),
                    replace(target, err_mm=40.), replace(target, err_mm=None)]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.host.dispatch.return_value = bad
                measure_support(self.host, target)
        self.host.log.assert_not_called()


if __name__ == "__main__":
    unittest.main()
