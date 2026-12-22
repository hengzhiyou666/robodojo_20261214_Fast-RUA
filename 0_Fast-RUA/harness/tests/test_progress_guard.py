import unittest

from rua_harness.runtime.context_manager.progress_guard import ProgressGuard


class ProgressGuardTests(unittest.TestCase):
    def setUp(self):
        self.guard = ProgressGuard()
        self.tracks = (("track", 8), ("track", 19))
        self.read("find_objects")

    def read(self, name, args=None, error=None, **state):
        defaults = dict(carrying=False, released=False, evidence=self.tracks, checked=False)
        self.guard.record(name, args, error, **{**defaults, **state})

    def test_cross_tool_loop_and_temporary_occlusion(self):
        self.read("inspect_object", {"object_id": 8}, evidence=())
        self.read("scan_scene")
        self.assertFalse(self.guard.hint)
        self.read("measure_object", {"object_id": 19}, evidence=self.tracks[1:])
        self.assertIn("pick_and_place", self.guard.hint)
        self.assertFalse(self.guard.paused)
        self.read("scan_scene")
        self.assertEqual(self.guard.paused, {"scan_scene"})
        self.read("inspect_object", {"object_id": "8"})
        self.assertTrue(self.guard.reject("inspect_object", {"object_id": 8}))
        self.assertFalse(self.guard.reject("inspect_object", {"object_id": 8, "arm": "left"}))
        self.assertFalse(self.guard.reject("inspect_object", {"object_id": 19}))
        self.assertFalse(self.guard.should_stop)

    def test_recoveries_remain_available_and_pause_expires(self):
        for _ in range(2):
            self.read("observe_scene")
            self.read("measure_object", {"object_id": "019"})
        self.assertIn("observe_scene", self.guard.paused)
        self.assertTrue(self.guard.reject("measure_object", {"object_id": 19}))
        for name in ("verify_placement", "find_objects", "recover", "pick_and_place", "finish", "place_object"):
            self.assertFalse(self.guard.reject(name, {"object_id": 19}))
        for _ in range(6):
            self.read("measure_object", {"object_id": 19}, "NotExecuted: paused")
        self.assertFalse(self.guard.paused)
        self.assertFalse(self.guard.reject("measure_object", {"object_id": 19}))
        self.assertFalse(self.guard.should_stop)

    def test_first_check_and_new_evidence_reset_but_reappearance_does_not(self):
        for _ in range(5):
            self.read("scan_scene")
        self.read("verify_placement", checked=True)
        self.assertEqual(self.guard.stalled, 0)
        self.assertFalse(self.guard.paused)
        for _ in range(2):
            self.read("scan_scene", evidence=())
            self.read("verify_placement", checked=True)
        self.assertEqual(self.guard.stalled, 4)
        self.read("find_objects", evidence=(*self.tracks, ("track", 31)))
        self.assertFalse(self.guard.hint)
        self.assertFalse(self.guard.paused)
        self.assertEqual(self.guard.stalled, 0)

    def test_distinct_useful_observations_do_not_stall(self):
        for n in range(25):
            self.read("measure_object", {"object_id": n + 100}, evidence=[("track", n + 100)])
            self.assertFalse(self.guard.should_stop)
            self.assertFalse(self.guard.paused)

    def test_failed_motion_and_invalid_arguments_never_establish_progress(self):
        for n in range(self.guard.STOP_AFTER):
            self.assertFalse(self.guard.should_stop)
            if n % 2:
                self.read("pick_object", error="ValueError: path unavailable", evidence=[n])
            else:
                self.read("inspect_object", {"object_id": [], "arm": {}},
                          "Invalid arguments: untrusted", evidence=[n])
        self.assertTrue(self.guard.should_stop)
        self.assertIn("partial", self.guard.hint)
        self.assertNotIn("untrusted", self.guard.hint)
        self.guard.reset()
        self.assertFalse(self.guard.should_stop)
        self.assertFalse(self.guard.hint)

    def test_grasp_or_release_starts_new_phase_even_on_retreat_failure(self):
        for state in (dict(carrying=True), dict(released=True)):
            with self.subTest(state=state):
                for _ in range(self.guard.STOP_AFTER):
                    self.read("scan_scene")
                self.assertTrue(self.guard.should_stop)
                self.read("pick_and_place", error="Retreat failed", **state)
                self.assertEqual(self.guard.stalled, 0)
                self.assertFalse(self.guard.paused)
                self.assertFalse(self.guard.should_stop)
        for _ in range(self.guard.STOP_AFTER * 2):
            self.read("verify_grasp", carrying=True)
        self.assertFalse(self.guard.should_stop)
