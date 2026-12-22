"""Final group review with synthetic camera masks and public robot feedback only."""
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from rua_harness.robot.results import Thing
from rua_harness.runtime.context_manager.task_progress import TaskProgressManager
from rua_harness.runtime.task_constraints import task_constraints
from rua_harness.xpl.scene_review import SceneReview


class GroupEvidenceTests(TestCase):
    def setUp(self):
        self.progress = TaskProgressManager()
        self.memory = self.progress.memory
        self.memory.enabled = True
        self.review = SceneReview()
        self.host = SimpleNamespace(snap=SimpleNamespace(seq=1, step=1), _things=lambda: self.objects)
        self.motion = SimpleNamespace(last_release=None, carries={})
        self.session = SimpleNamespace(host=self.host, manipulation=self.motion)
        self.frame((10, -.2), (20, 0.), (30, .2))
        self.update()

    def frame(self, *items, complete=True):
        snap = self.host.snap
        snap.step += 1
        snap.seq += 1
        self.objects = [Thing(i, "part", True, (x, .1, .67), .7, (.1, .1, .06),
                              views=["head"], seq=snap.seq, step=snap.step) for i, x in items]
        self.review.record_scan(self.host, [obj.id for obj in self.objects], complete=complete)

    def mask(self, obj, start, stop, *, cam="head"):
        pixels = np.zeros((16, 48), bool)
        pixels[3:12, start:stop] = True
        obj.masks[cam] = SimpleNamespace(pixels=pixels, seq=obj.seq, frame_id="current")

    def update(self, target=None, *, repair=False, missing=(), error=None, relation=None):
        name = "verify_placement" if target else "scan_scene"
        args = dict(destination_id=target, needs_correction=repair) if target else {}
        self.progress.update(name, args, error, self.session, self.review, missing=missing,
                             relation_verified=relation)

    def release(self, source, target, *items, lag=1):
        self.motion.last_release = dict(source=source, target=target, xy=(0., .1),
                                        seq=self.host.snap.seq + 1 - lag)
        self.review.new_release(self.motion.last_release)
        self.frame(*items)
        self.update()

    def last_release(self, *, lag=1):
        self.release(10, 20, (40, 0.), (30, .2))
        self.assertEqual(self.memory.member_count, 2)
        self.assertFalse(self.progress.review_due)
        self.release(30, 40, (50, 0.), lag=lag)
        self.assertEqual(self.memory.member_count, 3)

    def test_complete_survey_requires_review_after_the_last_release(self):
        self.last_release()
        self.assertTrue(self.progress.review_due)
        self.assertFalse(self.progress.group_reviewed)
        self.update(50)
        self.assertTrue(self.progress.group_reviewed)
        self.frame((50, 0.))
        self.update()
        self.assertFalse(self.progress.group_reviewed)
        self.update(50, relation=True)
        self.assertTrue(self.progress.group_reviewed)
        self.update(50, error="NotFound")
        self.assertFalse(self.progress.group_reviewed)

    def test_same_frame_and_delayed_camera_cannot_certify_a_release(self):
        self.last_release(lag=0)
        self.update(50)
        self.assertFalse(self.progress.review_due)
        self.assertFalse(self.progress.group_reviewed)
        self.frame((50, 0.))
        self.host.snap.pictures_behind = 1
        self.update(50)
        self.assertFalse(self.progress.group_reviewed)

    def test_incomplete_occluded_or_unreliable_scene_invalidates_review(self):
        self.last_release()
        self.update(50)
        self.frame((50, 0.), complete=False)
        self.update(50)
        self.assertFalse(self.progress.group_reviewed)
        self.frame((50, 0.))
        self.review.occlusion = {"object_id": 10, "arm": "left"}
        self.update(50)
        self.assertFalse(self.progress.group_reviewed)
        self.review.occlusion = None
        self.motion.carries["left"] = SimpleNamespace(source=10)
        self.update(50)
        self.assertFalse(self.progress.group_reviewed)
        self.motion.carries.clear()
        self.update(50, missing={30})
        self.assertFalse(self.progress.group_reviewed)
        self.objects[0].warning = "uncertain"
        self.update(50)
        self.assertFalse(self.progress.group_reviewed)

    def test_unknown_scan_id_or_stale_outline_blocks_completion(self):
        self.last_release()
        self.review.record_scan(self.host, [50, 99])
        self.update(50)
        self.assertFalse(self.progress.review_due)
        self.review.record_scan(self.host, [50])
        self.mask(self.objects[0], 4, 20)
        self.objects[0].frame_ids["head"] = "other"
        self.update(50)
        self.assertFalse(self.progress.group_reviewed)
        self.assertIsNone(self.progress.support_id)

    def test_split_silhouette_does_not_become_new_work_or_a_new_destination(self):
        self.last_release()
        for key in (31, 39):
            self.frame((50, 0.), (key, .066))
            self.mask(self.objects[0], 4, 22)
            self.mask(self.objects[1], 16, 22)
            self.update(50)
            self.assertEqual(self.memory.fragments, (key,))
            self.assertFalse(self.memory.pending)
            self.assertFalse(self.memory.sources)
            self.assertEqual(self.memory.support_ids, (50,))
            self.assertEqual(self.memory.member_count, 3)
            self.assertTrue(self.progress.group_reviewed)

    def test_distinct_wrist_outline_overrules_head_overlap(self):
        self.last_release()
        self.frame((50, 0.), (80, .066))
        self.mask(self.objects[0], 4, 22)
        self.mask(self.objects[1], 16, 22)
        self.mask(self.objects[0], 4, 22, cam="right_wrist")
        self.mask(self.objects[1], 25, 39, cam="right_wrist")
        self.update(50)
        self.assertTrue(self.memory.pending)
        self.assertEqual(self.memory.sources, (80,))
        self.assertFalse(self.progress.group_reviewed)
        self.frame((50, 0.))
        self.update(50)
        self.assertTrue(self.memory.pending)
        self.assertFalse(self.progress.review_due)

    def test_known_pending_track_survives_apparent_overlap(self):
        self.frame((10, -.2), (20, 0.), (30, .2), (60, .066))
        self.update()
        self.release(10, 20, (40, 0.), (30, .2), (60, .066))
        self.release(30, 40, (50, 0.))
        self.frame((50, 0.), (61, .067))
        self.mask(self.objects[0], 4, 22)
        self.mask(self.objects[1], 16, 22)
        self.update(50)
        self.assertEqual(self.memory.fragments, (61,))
        self.assertTrue(self.memory.pending)
        self.assertFalse(self.memory.sources)
        self.assertFalse(self.progress.group_reviewed)
        self.frame((50, 0.), (62, .068))
        self.mask(self.objects[0], 4, 22)
        self.mask(self.objects[1], 24, 34)
        self.update()
        self.assertEqual(self.memory.sources, (62,))

    def test_support_renumbering_cannot_consume_occluded_source(self):
        self.frame((10, -.2), (20, 0.), (30, .2), (40, .4))
        self.update()
        self.release(10, 20, (40, 0.), (30, .2))
        self.release(30, 40, (50, 0.))
        self.update(50)
        self.assertEqual(self.memory.member_count, 3)
        self.assertTrue(self.memory.pending)
        self.assertFalse(self.progress.group_reviewed)
        self.frame((50, 0.), (90, .4))
        self.update()
        self.assertEqual(self.memory.sources, (90,))

    def test_slip_or_new_object_reopens_group(self):
        self.last_release()
        self.update(50)
        self.frame((50, 0.), (30, .14), (91, -.2))
        # An explicit wide re-identification released the old ID lock.
        self.review.ambiguous.discard(30)
        self.update(50)
        self.assertEqual(self.memory.member_count, 2)
        self.assertEqual(self.memory.sources, (30, 91))
        self.assertTrue(self.memory.pending)
        self.assertFalse(self.progress.group_reviewed)

    def test_negative_relation_revokes_review(self):
        self.last_release()
        self.update(50)
        self.update(50, relation=False)
        self.assertTrue(self.memory.repair)
        self.assertFalse(self.progress.group_reviewed)
        self.assertFalse(self.progress.checked)
        self.update(50)
        self.assertFalse(self.progress.group_reviewed)

    def test_unique_replacement_resolves_omission_only_after_use_and_fresh_review(self):
        self.frame((10, -.2), (20, 0.), (31, .2))
        self.update(missing={30})
        self.assertEqual(self.memory.unresolved({30}), {30})
        self.release(10, 20, (40, 0.), (31, .2))
        self.update(missing={30})
        self.motion.last_release = dict(source=31, target=40, xy=(0., .1), seq=self.host.snap.seq)
        self.review.new_release(self.motion.last_release)
        self.frame((50, 0.))
        self.update(missing={30})
        self.assertFalse(self.progress.group_reviewed)
        self.update(50, missing={30})
        self.assertTrue(self.progress.group_reviewed)
        self.assertEqual(self.memory.unresolved({30, 31, 99}), {31, 99})
        self.assertEqual(self.review.accounted, {30})
        self.update(50, missing={30, 31})
        self.assertFalse(self.progress.group_reviewed)

    def test_incomplete_or_ambiguous_replacement_never_discharges_old_handle(self):
        for extra, complete in (([], False), ([(32, .201)], True)):
            with self.subTest(extra=extra, complete=complete):
                self.setUp()
                self.frame((10, -.2), (20, 0.), (31, .2), *extra, complete=complete)
                self.update(missing={30})
                self.motion.last_release = dict(source=31, target=20, xy=(0., .1), seq=self.host.snap.seq)
                self.review.new_release(self.motion.last_release)
                self.frame((40, 0.), (10, -.2))
                self.update(missing={30})
                self.assertEqual(self.memory.unresolved({30}), {30})

    def appearance(self, *colors):
        rgb = self.host.snap.images = {"head": np.zeros((16, 48, 3), dtype=np.uint8)}
        for index, (obj, color) in enumerate(zip(self.objects, colors)):
            self.mask(obj, index * 16, index * 16 + 12)
            rgb["head"][obj.masks["head"].pixels] = color
        self.update()

    def test_explicit_color_order_checks_base_then_sources_in_both_directions(self):
        self.appearance((245, 140, 16), (25, 24, 250), (245, 25, 25))
        self.last_release()
        self.update(50)
        for text, mismatch in (
                ("From bottom to top in the order of blue, orange, red.", False),
                ("From top to bottom in the order of red, orange, blue.", False),
                ("From bottom to top in the order of red, orange, blue.", True),
                ("From top to bottom in the order of blue, orange, red.", True),
                ("Color order is red, orange, blue.", False)):
            self.assertEqual(self.memory.order_conflict(task_constraints(text)), mismatch, text)
        self.assertIn("blue, orange, red", self.memory.render())
        self.frame((50, 0.), (30, .14))
        self.review.ambiguous.discard(30)
        self.update()
        self.assertNotIn("blue, orange, red", self.memory.render())

    def test_disputed_color_does_not_settle_a_missing_id(self):
        self.appearance((43, 43, 43), (20, 20, 220), (230, 20, 20))
        self.frame((10, -.2), (20, 0.), (31, .2))
        self.appearance((43, 43, 43), (20, 20, 220), (20, 220, 20))
        self.update(missing={30})
        self.motion.last_release = dict(source=31, target=20, xy=(0., .1), seq=self.host.snap.seq)
        self.review.new_release(self.motion.last_release)
        self.frame((40, 0.), (10, -.2))
        self.update(missing={30})
        self.assertEqual(self.memory.unresolved({30}), {30})
        self.assertNotIn("Pre-move RGB colors", self.memory.render())
