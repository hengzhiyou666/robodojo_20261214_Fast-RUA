"""Exercise the managed RGB path with calibrated synthetic pictures and a local SAM stub."""
from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from rua_harness.errors import Refused
from rua_harness.motion.rig import ROBODOJO
from rua_harness.vision.cameras import Camera, HEAD_FOCAL, HEAD_POSE
from rua_harness.vision.sam3_client import Sam3Unavailable, Segment
from rua_harness.vision.scene import Scene, View, silhouette, solid_points
from rua_harness.xpl.oblique import _poses, _wrist
from rua_harness.xpl.rim_vision import Rim


class SceneRefinementTests(TestCase):
    def setUp(self):
        self.target = Rim(.045, -.09, .0425, ROBODOJO.table_z + .044)
        self.head = Camera("head", HEAD_FOCAL, HEAD_POSE)
        self.host = SimpleNamespace(snap=SimpleNamespace(seq=1, step=1), rig=ROBODOJO)
        self.full_score = .9
        self.crop_score = .9
        self.crops = []
        self.events = []

    def picture(self, camera, seq):
        t = self.target
        solid = solid_points((t.x, t.y), (.085, .045), 13., False, ROBODOJO.table_z, t.top)
        mask, _ = silhouette(camera, solid)
        image = np.zeros((*mask.shape, 3), np.uint8)
        image[mask] = [147, 120, 74]
        return View(camera.name, seq, camera, image, arms={}, _robot=np.zeros_like(mask))

    def detect(self, image, **prompt):
        """See painted pixels, optionally only when shown in a crop."""
        score = self.full_score
        if image.shape[:2] != (self.head.height, self.head.width):
            self.crops.append(prompt)
            score = self.crop_score
            if isinstance(score, Exception):
                raise score
        mask = image[:, :, 0] > 0
        y, x = np.nonzero(mask)
        if not score or not len(x):
            return []
        return [Segment(mask, score, (x.min(), y.min(), x.max(), y.max()), len(x))]

    def scene(self, *, arm=None, managed=True, refine=True):
        cameras = [self.head]
        if arm:
            cameras.append(_wrist(arm, ROBODOJO, *next(_poses(ROBODOJO, arm, self.target))))
        scene = Scene("", client=Mock(segment=self.detect), log=self.events.append,
                      oblique_views=managed, refine_oblique=refine)
        self.addCleanup(scene.close)
        scene.bind(self.host)
        scene._pictures = lambda snap: {c.name: self.picture(c, snap.seq) for c in cameras}
        return scene

    def pair(self, scene):
        return [scene.find(cam, "item")[0] for cam in scene.views()]

    def test_no_crop_on_full_hit_non_text_table_or_unmanaged_search(self):
        scene = self.scene()
        self.assertEqual(len(scene.find("head", "item")), 1)
        self.full_score = 0
        self.assertFalse(scene.find("head", at=(300, 240)))
        self.assertFalse(scene.find("head", box=(200, 160, 420, 310)))
        self.assertFalse(scene.find("head", scene.table_words))
        old = self.scene(managed=False)
        self.assertFalse(old.find("head", "item"))
        self.assertFalse(old.measure("item").found)
        self.assertFalse(self.crops)

    def test_weak_full_frame_recovered_once_and_shared_with_measure(self):
        self.full_score = .12
        scene = self.scene()
        first, = scene.find("head", "item")
        expected = scene.view("head").image[:, :, 0] > 0
        np.testing.assert_array_equal(first.pixels, expected)
        self.assertEqual(first.prompt, {"text": "item"})
        self.assertEqual(first.score, self.crop_score)
        first.pixels[:] = False
        again, = scene.find("head", "item")
        self.assertNotEqual(first.id, again.id)
        np.testing.assert_array_equal(again.pixels, expected)
        item = scene.measure("item", cams=["head"])
        self.assertTrue(item.found)
        np.testing.assert_array_equal(item.masks["head"].pixels, expected)
        self.assertEqual(len(self.crops), 4)
        self.assertTrue(all(p["text"] == "item" for p in self.crops))
        self.assertEqual([e["found"] for e in self.events if e["kind"] == "sam3_recovery"], [1])

    def test_negative_cache_is_scoped_to_camera_query_and_frame(self):
        self.full_score = self.crop_score = 0
        scene = self.scene(arm="right")
        self.assertFalse(scene.find("head", "item"))
        self.crop_score = .9
        self.assertFalse(scene.find("head", "item"))
        self.assertEqual(len(self.crops), 4)
        self.assertTrue(scene.find("right_wrist", "item"))
        self.assertTrue(scene.find("head", "another"))
        self.host.snap.seq += 1
        mask, = scene.find("head", "item")
        self.assertEqual(mask.seq, self.host.snap.seq)
        self.assertEqual(len(self.crops), 16)

    def test_missed_identity_recovered_by_a_single_bounded_crop_pass(self):
        scene = self.scene()
        prior = scene.measure("item", cams=["head"])
        self.full_score = self.crop_score = 0
        self.host.snap.seq += 1
        self.assertFalse(scene.measure(prior).found)
        self.assertFalse(scene.measure(prior).found)
        self.assertEqual(len(self.crops), 4)
        self.crop_score = .91
        self.host.snap.seq += 1
        current = scene.measure(scene.things()[0])
        self.assertTrue(current.found)
        self.assertEqual(current.id, prior.id)
        self.assertEqual(len(self.crops), 8)
        self.assertEqual([e["kind"] for e in self.events if e["kind"].startswith("identity_")],
                         ["identity_missing", "identity_recovered"])

    def test_failed_crop_service_is_not_cached_as_a_miss(self):
        self.full_score = 0
        self.crop_score = Sam3Unavailable("offline")
        scene = self.scene()
        with self.assertRaisesRegex(Refused, "SAM3"):
            scene.find("head", "item")
        self.crop_score = .9
        self.assertTrue(scene.find("head", "item"))

    def test_direct_text_measure_retries_one_view_only_when_all_miss(self):
        self.full_score = self.crop_score = 0
        scene = self.scene(arm="right")
        self.assertFalse(scene.measure("item").found)
        self.assertEqual(len(self.crops), 4)
        self.assertEqual([e["cam"] for e in self.events if e["kind"] == "sam3_recovery"], ["head"])

    def test_recovered_head_id_survives_fresh_oblique_inspection(self):
        scene = self.scene(arm="right")
        self.full_score = 0
        initial = scene.measure(scene.find("head", "item")[0], cams=["head"])
        self.assertEqual(initial.views, ["head"])
        self.host.snap.seq += 1
        self.full_score = .9
        current = scene.measure(initial, cams=["head", "right_wrist"])
        self.assertTrue(current.found)
        self.assertEqual(current.id, initial.id)
        self.assertEqual(set(current.views), {"head", "right_wrist"})
        self.assertEqual([e["seq"] for e in self.events if e["kind"] == "oblique_refined"],
                         [self.host.snap.seq])
        self.assertIs(scene.records[initial.id].thing, current)
        self.assertEqual(len(self.crops), 4)

    def test_match_retries_missing_wrist_only_after_full_image_and_clicks_fail(self):
        scene = self.scene(arm="right")
        head = scene.find("head", "item")[0]
        self.full_score = 0
        item = scene.measure(head, cams=["head", "right_wrist"])
        self.assertEqual(item.masks["right_wrist"].prompt["by"], "crop")
        self.assertEqual(len(self.crops), 4)
        self.assertTrue(item.found)

    def test_slanted_height_contradiction_does_not_replace_a_remembered_height(self):
        scene = self.scene(arm="right")
        previous = scene.measure(self.pair(scene))
        self.host.snap.seq += 1
        solve = scene._solve

        def partial_outline(*args):
            shape, sights = solve(*args)
            shape.tops = {"head": shape.bottom + .004, "right_wrist": shape.top}
            return shape, sights

        with patch.object(scene, "_solve", side_effect=partial_outline):
            rejected = scene.measure(self.pair(scene))
        self.assertFalse(rejected.found)
        self.assertEqual(rejected.id, previous.id)
        self.assertIn("disagree on height", rejected.why_missing)
        self.assertIs(scene.records[previous.id].thing, previous)

    def test_overhead_view_does_not_veto_a_slanted_height(self):
        scene = self.scene(arm="right")
        shape = SimpleNamespace(tops={"head": .77, "right_wrist": .85}, size=(.07, .05, .085), err_mm=3.,
                                center=(0., 0., .81))
        angles = [SimpleNamespace(steepness=Mock(return_value=deg)) for deg in (5, 35)]
        self.assertFalse(scene._conflicting_tops(shape, angles))

    def test_pair_updates_measurement_and_record_without_lowering_uncertainty(self):
        for arm in ("left", "right"):
            with self.subTest(arm=arm):
                self.events.clear()
                base = self.scene(arm=arm, refine=False)
                old = base.measure(self.pair(base))
                scene = self.scene(arm=arm)
                measured = scene.measure(self.pair(scene))
                self.assertTrue(measured.found)
                self.assertLess(abs(measured.top - self.target.top), abs(old.top - self.target.top))
                self.assertEqual(measured.err_mm, old.err_mm)
                rec = scene.records[measured.id]
                self.assertIs(rec.thing, measured)
                self.assertAlmostEqual(rec.height, measured.size[2], delta=.0001)
                self.assertAlmostEqual(rec.solid[:, 2].max(), measured.top, delta=.0001)
                np.testing.assert_allclose(rec.solid.mean(axis=0), measured.center_xyz, atol=.0001)
                self.assertEqual([e["wrist"] for e in self.events if e["kind"] == "oblique_refined"],
                                 [f"{arm}_wrist"])

    def test_stale_edited_and_unmanaged_pairs_skip_refiner(self):
        with patch("rua_harness.vision.scene.refine_tabletop", return_value=None) as fit:
            old = self.scene(arm="left", managed=False)
            self.assertTrue(old.measure(self.pair(old)).found)
            scene = self.scene(arm="left")
            head, wrist = self.pair(scene)
            edited = replace(wrist, pixels=np.roll(wrist.pixels, 1, axis=0))
            self.assertTrue(scene.measure([head, edited]).found)
            self.host.snap.seq += 1
            self.assertTrue(scene.measure([head, wrist]).found)
            self.assertTrue(scene.measure([scene.find("head", "item")[0], wrist]).found)
            fit.assert_not_called()

    def test_moving_or_stacked_history_is_not_a_tabletop_prior(self):
        for state in ("held", "placed", "stacked", "carried"):
            with self.subTest(state=state):
                scene = self.scene(arm="left")
                item = scene.measure(self.pair(scene))
                record = scene.records[item.id]
                if state == "held":
                    record.held_by = "left"
                elif state == "placed":
                    scene._set_down(item.id, np.eye(4))
                elif state == "stacked":
                    record.thing.on = "Thing#2"
                else:
                    scene.carried["right"][item.id] = np.eye(4)
                self.host.snap.seq += 1
                with (patch.object(scene, "_holding", side_effect=lambda a: state == "carried" and a == "right"),
                      patch.object(scene, "_grasp_pose", return_value=np.eye(4)),
                      patch("rua_harness.vision.scene.refine_tabletop", return_value=None) as fit):
                    measured = scene.measure(self.pair(scene))
                    self.assertEqual(measured.id, item.id)
                    fit.assert_not_called()
