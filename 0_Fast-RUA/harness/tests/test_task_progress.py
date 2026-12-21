"""Progress comes from the same measurements the policy can see."""

from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

from rua_harness.robot.results import Thing
from rua_harness.runtime.context_manager.task_progress import TaskProgressManager
from rua_harness.xpl.scene_review import SceneReview


class TaskProgressTests(TestCase):
    def setUp(self):
        self.progress = TaskProgressManager()
        self.review = SceneReview()
        self.snap = SimpleNamespace(seq=1, step=0)
        self.objects = []
        self.host = SimpleNamespace(snap=self.snap, _things=lambda: self.objects)
        self.motion = SimpleNamespace(last_release=None, carries={})
        self.session = SimpleNamespace(host=self.host, manipulation=self.motion)

    def part(self, key, x, top=.84, **kwargs):
        obj = Thing(key, "untrusted model text", True, (x, .2, top - .04), top, (.08, .06, .08),
                    seq=self.snap.seq, step=self.snap.step)
        return replace(obj, **kwargs)

    def update(self, name="find_objects", args=None, error=None):
        self.progress.update(name, args or {}, error, self.session, self.review)
        return self.progress.render()

    def release(self, source, target, x=.0):
        self.snap.seq += 1
        self.snap.step += 1
        self.motion.last_release = dict(source=source, target=target, xy=(x, .2), seq=self.snap.seq)
        self.review.new_release(self.motion.last_release)

    def test_initial_inventory_does_not_assume_a_goal(self):
        self.objects = [self.part(19, .25), self.part(8, -.3), self.part(13, .01)]
        text = self.update()
        self.assertEqual(self.progress.visible_ids, (8, 13, 19))
        self.assertEqual(self.progress.remaining_ids, self.progress.visible_ids)
        self.assertIsNone(self.progress.support_id)
        self.assertNotIn("untrusted", text)
        for expected in ("#8 (left)", "#13 (center)", "#19 (right)"):
            self.assertIn(expected, text)
        self.assertEqual(TaskProgressManager().render(), "")

    def test_merged_outline_replaces_old_ids_and_review_updates_height(self):
        self.objects = [self.part(8, -.3), self.part(13, 0), self.part(19, .25)]
        self.update()
        self.release(8, 13)
        self.objects += [self.part(40, .004, .89), self.part(19, .25)]
        text = self.update("pick_and_place")
        self.assertEqual(self.progress.visible_ids, (19, 40))
        self.assertEqual(self.progress.remaining_ids, (19,))
        self.assertIn("destination_id=40", text)
        self.assertIn("historical IDs only", text)
        self.assertIn("Stability unconfirmed", text)
        self.assertFalse(self.progress.checked)
        self.update("verify_placement", {"destination_id": 19})
        self.update("verify_placement", {"destination_id": 40}, "NotFound")
        self.assertFalse(self.progress.checked)
        self.objects[-2] = self.part(40, .004, .91)
        text = self.update("verify_placement", {"destination_id": "40"})
        self.assertTrue(self.progress.checked)
        self.assertEqual(self.progress.support_top, .91)
        self.assertIn("top=0.9100 m (rechecked)", text)
        self.assertEqual(text.count("#8 to #13"), 1)
        self.snap.seq += 1
        text = self.update("observe_scene")
        self.assertEqual(self.progress.remaining_ids, ())
        self.assertIsNone(self.progress.support_id)
        self.assertIsNone(self.progress.support_top)
        self.assertFalse(self.progress.checked)
        self.assertNotIn(".9100", text)
        self.assertNotIn("destination_id=40", text)

    def test_a_local_detail_view_or_partial_scan_cannot_replace_the_final_survey(self):
        self.release(1, 2)
        self.objects = [self.part(3, 0), self.part(4, .28)]
        self.review.record_scan(self.host, [3, 4])
        self.update("scan_scene")
        self.assertFalse(self.progress.review_due)
        self.snap.seq += 1
        self.snap.step += 1
        self.objects[0] = self.part(3, 0)
        self.update("inspect_object")
        self.assertEqual(self.progress.visible_ids, (3,))
        self.assertFalse(self.progress.review_due)
        self.review.record_scan(self.host, [3], complete=False)
        self.update("scan_scene")
        self.assertFalse(self.progress.review_due)
        self.review.record_scan(self.host, [3])
        self.update("scan_scene")
        self.assertTrue(self.progress.review_due)

    def test_multiple_release_sites_stay_separate_from_unmoved_candidates(self):
        self.release(1, 2)
        self.objects = [self.part(9, 0)]
        self.update("place_object", error="Retreat interrupted")
        self.assertEqual(self.progress.support_id, 9)
        self.release(7, 6, x=-.3)
        self.objects = [self.part(9, 0), self.part(10, -.3), self.part(3, .25)]
        self.update("place_object")
        self.assertEqual(self.progress.support_id, 10)
        self.assertEqual(self.progress.remaining_ids, (3,))
        self.objects.append(self.part(20, -.31))
        self.assertIn("No unique current support", self.update())
        self.assertIsNone(self.progress.support_id)
        self.assertEqual(self.progress.remaining_ids, (3,))
        self.objects = [self.part(3, .25)]
        self.update()
        self.assertIsNone(self.progress.support_id)
        self.assertEqual(self.progress.remaining_ids, (3,))

    def test_visibility_must_be_current_unambiguous_and_not_held(self):
        self.objects = [self.part(4, .1), self.part(5, .2, on="held by left"), self.part(6, .3),
                        self.part(7, .4, found=False), self.part(8, .2, top=float("nan")),
                        self.part(9, .1, seq=0), self.part(10, .3, step=-1), self.part(11, .1),
                        self.part(12, .2), self.part(13, .4, masks={"head": SimpleNamespace(seq=0)})]
        self.review.ambiguous.add(6)
        self.motion.carries["right"] = SimpleNamespace(source=12)
        self.review.record_scan(self.host, [i for i in range(4, 14) if i != 11])
        self.update()
        self.assertEqual(self.progress.visible_ids, (4,))
        self.assertEqual(self.progress.remaining_ids, (4,))
        self.review.record_scan(self.host, [])
        self.assertEqual(self.update(), "")

    def test_local_recovery_never_infers_a_stable_new_support(self):
        self.release(7, None)
        self.objects = [self.part(8, 0)]
        text = self.update("recover", {"action": "release_here"})
        self.assertIn("in place", text)
        self.assertIsNone(self.progress.support_id)
        self.assertEqual(self.progress.remaining_ids, ())
        self.assertFalse(self.progress.checked)

    def test_same_frame_failed_measurements_exclude_old_host_records(self):
        self.release(7, 8)
        self.objects = [self.part(9, 0), self.part(12, .21)]
        self.update("place_object")
        self.assertEqual(self.progress.support_id, 9)
        self.progress.update("measure_object", {"object_id": 9}, "NotFound", self.session, self.review,
                             missing={9})
        self.assertIsNone(self.progress.support_id)
        self.assertEqual(self.progress.visible_ids, (12,))
        self.assertEqual(self.progress.remaining_ids, (12,))

    def test_no_motion_from_unknown_calls_empty_mocks_or_repeated_updates(self):
        self.progress.update("unknown", {}, "invalid", Mock(), self.review)
        self.assertEqual(self.progress.render(), "")
        self.update("pick_object", {"source_id": 2, "destination_id": 9}, "Blocked")
        self.assertEqual(self.progress.render(), "")
        for i in range(1, 11):
            self.release(i, 17)
            self.update("place_object")
        self.assertEqual(self.update().count("to #17"), 4)
        self.assertNotIn("#1 to", self.progress.render())
