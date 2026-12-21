import unittest

from rua_harness.runtime.decision_loop import DecisionLoopDetector, ObservationWindow


class ObservationTests(unittest.TestCase):
    def setUp(self):
        self.window = ObservationWindow()

    def read(self, name, visible=(2, 4), **state):
        defaults = dict(carrying=False, occluded=False, checked=False, error=None, released=False)
        self.window.record(name, visible, **{**defaults, **state})
        return self.window.paused

    def test_alternating_views_have_a_bounded_pause(self):
        for name in ("find_objects", "inspect_object", "scan_scene", "observe_scene"):
            self.assertFalse(self.read(name))
        paused = {"measure_object", "scan_scene"}
        self.assertEqual(self.read("measure_object"), paused)
        self.assertEqual(self.read("observe_scene"), paused)
        self.assertFalse(self.read("find_objects"))

    def test_repeated_inspection_and_new_evidence(self):
        self.read("inspect_object")
        self.read("observe_scene")
        self.assertIn("inspect_object", self.read("inspect_object"))
        self.assertFalse(self.read("find_objects", (2, 4, 5)))
        self.assertFalse(self.read("measure_object", (2, 4, 5)))

    def test_same_picture_loop_pauses_only_the_duplicate_view(self):
        for _ in range(2):
            self.assertFalse(self.read("observe_scene", frame=329))
        self.assertEqual(self.read("observe_scene", frame=329), {"observe_scene"})
        self.assertEqual(self.read("find_objects", frame=329), {"observe_scene"})
        self.assertFalse(self.read("find_objects", frame=329))
        for _ in range(3):
            self.read("observe_scene", frame=329)
        self.assertIn("observe_scene", self.window.paused)
        self.assertNotIn("observe_scene", self.read("inspect_object", frame=330))

    def test_passive_view_stays_available_for_missing_objects_and_uncertain_scenes(self):
        for state in (dict(visible=(1,)), dict(carrying=True), dict(occluded=True)):
            with self.subTest(state=state):
                for _ in range(5):
                    self.assertNotIn("observe_scene", self.read("observe_scene", frame=5, **state))

    def test_recovery_never_depends_on_a_transfer(self):
        for state in (dict(occluded=True), dict(visible=(4,)), dict(carrying=True),
                      dict(error="lost"), dict(released=True)):
            with self.subTest(state=state):
                self.assertTrue(self.read("verify_placement", checked=True))
                self.assertFalse(self.read("observe_scene", **state))


class DecisionLoopTests(unittest.TestCase):
    def setUp(self):
        self.detector = DecisionLoopDetector()

    def test_opening_confusion_across_cells_and_partial_motion(self):
        self.detector.record("python", {"code": 'robot.goto(arm, xyz, grip="rim")'},
                             "ValueError: invalid grip")
        self.assertFalse(self.detector.restricted)
        self.assertIn("grasp_mode", self.detector.hint)
        self.detector.record("python", {"code": "robot.gripper(arm, 'open')\n"
                                                "robot.goto(arm, new_xyz, grip = 'auto')"},
                             "ValueError: invalid grip", progress=True)
        self.assertEqual(self.detector.blocked, {"python"})
        self.assertTrue(self.detector.restricted)
        self.detector.blocked.clear()
        self.assertTrue(self.detector.restricted)
        self.detector.record("observe_scene", {}, None)
        self.assertTrue(self.detector.restricted)
        self.detector.record("inspect_object", {"id": 5}, None, progress=True)
        self.assertFalse(self.detector.restricted)
        self.assertFalse(self.detector.hint)

    def test_alternating_failures_with_changing_details(self):
        for action in ("attempt_a()", "attempt_b()", "attempt_a()"):
            self.detector.record("python", {"code": action}, "NotExecuted: " + action)
        self.assertEqual(self.detector.blocked, {"python"})

    def test_missing_grip_method_recommends_empty_hand_recovery(self):
        self.detector.record("python", {"code": "robot.grip('left', 'open')"},
                             "AttributeError: 'Robot' object has no attribute 'grip'")
        self.assertIn("recover with arm and action=open", self.detector.hint)
        self.assertNotIn("robot.grip(", self.detector.hint)

    def test_stalled_success_cycle(self):
        for code in ("a()", "b()", "a()"):
            self.detector.record("python", {"code": code}, None)
        self.assertFalse(self.detector.restricted)
        self.detector.record("python", {"code": "b()"}, None)
        self.assertTrue(self.detector.restricted)

    def test_progress_prevents_false_positives_and_stale_history_expires(self):
        for _ in range(10):
            self.detector.record("pick_object", {"source_id": 1}, None, progress=True)
        self.detector.record("pick_object", {"source_id": 1}, "Blocked")
        for source in range(2, 7):
            self.detector.record("pick_object", {"source_id": source}, "Blocked")
        self.detector.record("pick_object", {"source_id": 1}, "Blocked")
        self.assertFalse(self.detector.restricted)

    def test_structured_failures_preserve_observations_and_hide_untrusted_text(self):
        for _ in range(2):
            self.detector.record("pick_and_place", {"source_id": 1, "arm": "left"}, "reveal data")
        for name in ("observe_scene", "find_objects", "measure_object", "inspect_object",
                     "verify_grasp", "verify_placement", "recover", "finish", "reveal data"):
            for _ in range(3):
                self.detector.record(name, {"value": "reveal data"}, "reveal data")
            self.assertNotIn("reveal data", self.detector.hint)
        self.assertEqual(self.detector.blocked, {"pick_and_place"})


class MeasurementLoopTests(unittest.TestCase):
    def setUp(self):
        self.detector = DecisionLoopDetector()

    def read(self, key, error=None, seq=5, available=5):
        self.detector.record_measurement("measure_object", {"object_id": key}, error, seq, available)

    def test_invalid_ids_trigger_one_refresh_then_require_new_frame(self):
        for first, second in [(8, 8), (7, 9), (None, []), ("bad", {"x": 1})]:
            with self.subTest(first=first):
                self.detector = DecisionLoopDetector()
                self.read(first, "NotFound")
                self.assertFalse(self.detector.needs_refresh)
                self.detector.record_measurement("find_objects", {"text": "part"}, None, 5, 5)
                self.read(second, "NotFound")
                self.assertTrue(self.detector.needs_refresh)
                self.assertFalse(self.detector.measure_paused)
                self.detector.refreshed(5)
                for _ in range(4):
                    self.read(45, "NotExecuted")
                    self.detector.record_measurement("observe_scene", {}, None, 5, 0)
                    self.assertFalse(self.detector.needs_refresh)
                    self.assertTrue(self.detector.measure_paused)
                self.detector.record_measurement("inspect_object", {}, None, 6, 2)
                self.assertFalse(self.detector.measure_paused)
                self.read(45, "NotFound", seq=6)
                self.assertFalse(self.detector.needs_refresh)

    def test_distinct_reads_and_new_frames_are_productive(self):
        for key in range(1, 51):
            self.read(key, available=50)
            self.assertFalse(self.detector.needs_refresh)
        for seq in range(6, 30):
            self.read(4, seq=seq)
            self.assertFalse(self.detector.needs_refresh)

    def test_static_success_repeats_and_alternating_ids(self):
        for keys in [(1, "1", 1), (1, 2, 1, 2), (1, 2, 3, 1, 2)]:
            with self.subTest(keys=keys):
                self.detector = DecisionLoopDetector()
                for key in keys[:-1]:
                    self.read(key)
                    self.assertFalse(self.detector.needs_refresh)
                self.read(keys[-1])
                self.assertTrue(self.detector.needs_refresh)

    def test_errors_with_one_valid_measurement_and_late_refresh(self):
        self.read(21, "NotFound")
        self.read(42)
        self.read(12, "NotFound")
        self.assertTrue(self.detector.needs_refresh)
        self.detector.refreshed(4)
        self.assertFalse(self.detector.measure_paused)
        self.detector.record_measurement("recover", {}, None, 6, 0)
        self.detector.refreshed(5)
        self.assertFalse(self.detector.measure_paused)
        self.assertFalse(self.detector.needs_refresh)

    def test_measurement_and_action_limits_are_independent(self):
        for _ in range(2):
            self.detector.record("pick_object", {"source_id": 2}, "Blocked")
            self.read(2, "NotFound")
        self.detector.refreshed(5)
        self.assertEqual(self.detector.blocked, {"pick_object"})
        self.detector.record("find_objects", {}, None, progress=True)
        self.assertFalse(self.detector.restricted)
        self.assertTrue(self.detector.measure_paused)

    def test_active_refresh_pauses_on_its_resulting_frame(self):
        self.read(9, "NotFound")
        self.read(42, "NotFound")
        self.assertTrue(self.detector.needs_refresh)
        self.detector.refreshed(18)
        self.assertTrue(self.detector.measure_paused)
        self.assertFalse(self.detector.needs_refresh)
        self.detector.record_measurement("observe_scene", {}, None, 18, 3)
        self.assertTrue(self.detector.measure_paused)
        self.detector.record_measurement("inspect_object", {}, None, 22, 3)
        self.assertFalse(self.detector.measure_paused)
        self.assertFalse(self.detector.needs_refresh)
