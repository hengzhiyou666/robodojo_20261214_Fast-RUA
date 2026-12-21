"""Exercise episode-local visual identity on synthetic calibrated views."""
from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from rua_harness.motion.rig import ROBODOJO
from rua_harness.vision import hull
from rua_harness.vision.cameras import Camera, HEAD_FOCAL, HEAD_POSE
from rua_harness.vision.robotmask import LABELS
from rua_harness.vision.scene import Scene, View, silhouette, solid_points
from rua_harness.xpl.oblique import _poses, _wrist
from rua_harness.xpl.rim_vision import Rim


class SceneIdentityTests(TestCase):
    def setUp(self):
        scene = self.scene = Scene("", client=Mock(), oblique_views=True)
        self.addCleanup(scene.close)
        self.host = SimpleNamespace(snap=SimpleNamespace(seq=1, step=1), rig=ROBODOJO)
        scene.bind(self.host)
        self.target = Rim(.045, -.09, .052, ROBODOJO.table_z + .067)
        self.head = Camera("head", HEAD_FOCAL, HEAD_POSE)
        self.wrist = _wrist("right", ROBODOJO, *next(_poses(ROBODOJO, "right", self.target)))
        self.visible = [self.target]
        self.rgb = [45, 100, 180]

        def pictures(snap):
            return {c.name: View(c.name, snap.seq, c, np.full((480, 640, 3), self.rgb, np.uint8), {})
                    for c in (self.head, self.wrist)}

        def segment(view, **kwargs):
            result = []
            for t in self.visible:
                points = solid_points((t.x, t.y), (2*t.radius, 2*t.radius), 0., True, ROBODOJO.table_z, t.top)
                mask, _ = silhouette(view.camera, points)
                if mask is not None and mask.any():
                    result.append(SimpleNamespace(score=.99, mask=mask, area=mask.sum()))
            return result

        scene._pictures = pictures
        scene.segment = segment
        self.original = self.fresh()
        self.assertEqual(len(self.original.views), 2)
        self.advance()

    def fresh(self):
        return self.scene.measure(self.scene.find("head", "item")[0])

    def advance(self):
        self.host.snap.seq += 1
        self.host.snap.step += 1

    def test_head_occluder_counts_links_of_one_arm_only(self):
        mask = self.original.masks["head"].pixels
        labels = np.zeros(mask.shape, np.uint8)
        ids = {name: i for i, name in LABELS.items()}
        indices = np.flatnonzero(mask)
        thirds = np.array_split(indices, 3)
        labels.flat[thirds[0]] = ids["left hand"]
        labels.flat[thirds[1]] = ids["right fingers"]
        head = self.scene.views()["head"]
        with patch.object(head, "labels", return_value=labels):
            self.assertIsNone(self.scene.head_occluder(self.original.id))
            labels.flat[thirds[2]] = ids["left wrist"]
            self.assertEqual(self.scene.head_occluder(self.original.id), "left")
            labels.flat[indices] = 0
            labels.flat[indices[:len(indices)//2]] = ids["right hand"]
            self.assertIsNone(self.scene.head_occluder(self.original.id))
            labels.flat[indices[len(indices)//2]] = ids["right wrist"]
            self.assertEqual(self.scene.head_occluder(self.original.id), "right")

    def test_head_occluder_requires_stationary_unheld_history(self):
        mask = self.original.masks["head"]
        labels = np.full(mask.pixels.shape, next(iter(LABELS)), np.uint8)
        key = self.original.id
        rec = self.scene.records[key]
        with patch.object(self.scene.views()["head"], "labels", return_value=labels):
            self.assertIsNotNone(self.scene.head_occluder(key))
            self.assertIsNone(self.scene.head_occluder(True))
            self.assertIsNone(self.scene.head_occluder(999))
            self.scene.carried["left"][key] = np.eye(4)
            self.assertIsNone(self.scene.head_occluder(key))
            self.scene.carried["left"].clear()
            rec.held_by = "right"
            self.assertIsNone(self.scene.head_occluder(key))
            rec.held_by = None
            self.scene._set_down(key, np.eye(4))
            self.assertIsNone(self.scene.head_occluder(key))

    def test_head_occluder_ignores_unusable_outlines(self):
        mask = self.original.masks["head"]
        labels = np.full(mask.pixels.shape, next(iter(LABELS)), np.uint8)
        with patch.object(self.scene.views()["head"], "labels", return_value=labels):
            for bad in [replace(mask, pixels=mask.pixels[:-1]), replace(mask, seq=self.host.snap.seq),
                        replace(mask, pixels=np.zeros_like(mask.pixels)), replace(mask, pixels=labels), None]:
                self.original.masks["head"] = bad
                self.assertIsNone(self.scene.head_occluder(self.original.id))

    def test_reordering_similar_instances(self):
        other = replace(self.target, x=-.18)
        self.visible = [other, self.target]
        first, second = self.scene.find("head", "item")
        new_item = self.scene.measure(first, cams=["head"])
        self.assertNotEqual(new_item.id, self.original.id)
        self.assertEqual(self.scene.measure(second).id, self.original.id)
        self.advance()
        self.visible.reverse()
        self.assertEqual(self.fresh().id, self.original.id)

    def test_explicit_id_cannot_follow_a_distant_same_label(self):
        self.visible = [replace(self.target, x=-.18)]
        refreshed = self.scene.measure(self.original, cams=["head"])
        self.assertFalse(refreshed.found)
        self.assertIs(self.scene.records[self.original.id].thing, self.original)
        self.assertNotEqual(self.fresh().id, self.original.id)

    def test_wrong_wrist_correspondence_degrades_to_uncertain_head(self):
        def wrong_shape(sights, *_):
            bogus = hull.Shape(views=[s.cam for s in sights], center=(.26, .02, .85),
                               size=(.12, .12, .17), top=.935, bottom=.765)
            return bogus, sights
        with patch.object(self.scene, "_solve", side_effect=wrong_shape):
            current = self.fresh()
        self.assertTrue(current.found)
        self.assertEqual(current.id, self.original.id)
        self.assertEqual(current.views, ["head"])
        self.assertIn("1 view", current.warning)
        self.assertAlmostEqual(current.center[0], self.target.x, delta=.025)
        self.advance()
        good = self.scene.measure(current)
        self.assertEqual(good.id, self.original.id)
        self.assertEqual(len(good.views), 2)

    def test_release_prediction_ignores_previous_head_mask(self):
        move = np.eye(4)
        move[0, 3] = -.22
        self.scene._set_down(self.original.id, move)
        self.assertNotEqual(self.fresh().id, self.original.id)
        self.advance()
        self.visible = [replace(self.target, x=self.target.x-.22)]
        moved = self.scene.measure(self.original, cams=["head"])
        self.assertTrue(moved.found)
        self.assertEqual(moved.id, self.original.id)

    def test_stationary_support_survives_overlapping_release(self):
        self.visible = [replace(self.target, x=-.17)]
        other = self.scene.measure(self.scene.find("head", "item")[0], cams=["head"])
        move = np.eye(4)
        move[:2, 3] = np.subtract(self.original.center[:2], other.center[:2])
        move[2, 3] = .027
        self.scene._set_down(other.id, move)
        self.advance()
        self.visible = [replace(self.target, top=self.target.top+.027)]
        merged = self.fresh()
        self.assertEqual(merged.id, self.original.id)
        self.assertGreater(merged.top, self.original.top+.01)
        self.assertTrue(self.scene.records[other.id].set_down)

    def test_new_colour_at_same_location_is_not_the_original(self):
        self.rgb = [235, 5, 6]
        self.assertNotEqual(self.fresh().id, self.original.id)
