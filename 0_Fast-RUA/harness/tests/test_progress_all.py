"""Synthetic public observations and worker responses. No model or environment."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

from rua_harness.kernel.host import CallFailed
from rua_harness.robot.results import Move, Thing
from rua_harness.runtime.episode import Episode
from rua_harness.runtime.managed_actions import ManagedActions


class AllTaskProgressTests(TestCase):
    def setUp(self):
        self.snap = SimpleNamespace(seq=0, step=0)
        self.objects = []
        self.loads = dict(left=False, right=False)
        host = SimpleNamespace(snap=self.snap, _things=lambda: self.objects,
                               rig=SimpleNamespace(arms=tuple(self.loads)),
                               driver=SimpleNamespace(holding=self.loads.get))
        self.session = SimpleNamespace(host=host, step=0, first=SimpleNamespace(step=0), over=False,
                                       manipulation=SimpleNamespace(carries={}, last_release=None),
                                       private_terminal_feedback=False, instruction="Rearrange the parts.")
        self.turn = 0
        self.dispatch = Mock()
        self.actions = ManagedActions(self.session, self.dispatch, {}, Mock())
        self.guard = self.actions.guard

    def frame(self, identifier=1, x=.15, views=("head",), warning=None):
        self.snap.seq += 1
        self.snap.step += 1
        self.session.step = self.snap.step
        self.objects = [Thing(identifier, "part", True, (x, 0, .8), .81, (.06, .04, .02),
                              views=list(views), warning=warning, step=self.snap.step, seq=self.snap.seq)]

    def feedback(self, name, error=None, **args):
        self.turn += 1
        self.actions.feedback(name, args, error, self.turn, max(self.snap.step - 1, 0), True)

    def test_repeated_oblique_views_before_first_release_ignore_motion_and_id_changes(self):
        self.frame()
        self.feedback("find_objects", text="part")
        for n in range(self.guard.PAUSE_AFTER):
            self.frame(identifier=10 + n, x=.15 + n * .001)
            self.feedback("inspect_object", object_id=10 + n, arm="right")
        self.assertFalse(self.actions.memory.active)
        self.assertIn("change", self.actions.guidance)
        item = self.objects[0]
        _, error = self.actions.run("inspect_object", dict(object_id=item.id, arm="right"))
        self.assertIn("Repeated view", error)
        with self.actions.python_scope(), self.assertRaises(CallFailed):
            self.actions.worker_dispatch("side_view", ("right", item), {})
        self.dispatch.assert_not_called()
        self.assertFalse(self.guard.reject("inspect_object", dict(object_id=item.id, arm="left")))
        self.assertFalse(self.guard.reject("inspect_object", dict(object_id=64, arm="right")))
        for n in range(self.guard.STOP_AFTER - self.guard.PAUSE_AFTER):
            self.frame(identifier=40 + n)
            self.feedback("find_objects", text=f"part {n}")
        self.assertTrue(self.actions.stalled)

    def test_failed_grasp_pause_is_specific_to_target_strategy_and_support(self):
        pick = dict(source_id=1, arm="left", grasp_mode="pinch", destination_id=2)
        for _ in range(self.guard.PAUSE_AFTER):
            self.frame()
            self.feedback("pick_and_place", "NotExecuted: no suitable path", **pick)
        self.assertNotIn("pick_and_place", self.actions.paused)
        _, error = self.actions.run("pick_and_place", pick)
        self.assertIn("Repeated grasp", error)
        self.dispatch.assert_not_called()
        for field, value in (("arm", "right"), ("source_id", 9), ("destination_id", 3), ("grasp_mode", "auto")):
            self.assertFalse(self.guard.reject("pick_and_place", {**pick, field: value}))
        for _ in range(self.guard.STOP_AFTER - self.guard.PAUSE_AFTER):
            self.feedback("pick_object", "Blocked: unreachable", source_id=1)
        self.assertTrue(self.actions.stalled)

    def test_initial_invalid_calls_preserve_scene_and_do_not_home(self):
        self.session.instruction = "Return both arms home."
        self.actions = ManagedActions(self.session, self.dispatch, {}, Mock())
        for _ in range(self.guard.STOP_AFTER):
            self.feedback("inspect_object", "Invalid arguments: secret", object_id=[], arm={})
        self.assertTrue(self.actions.stalled)
        self.assertNotIn("secret", self.actions.guidance)
        ep = Episode.__new__(Episode)
        ep.actions, ep.session = self.actions, self.session
        ep.s = SimpleNamespace(nudges=0, max_turns=100, budget_s=90)
        ep._agent_seconds, ep.deadline = lambda: 0, float("inf")
        ep.turns, ep.rec, ep._posture_checked_step = self.turn, Mock(), None
        ep._final_posture = Mock()
        ep._loop()
        self.assertEqual(ep.end, "no_progress")
        self.assertEqual(ep.finish["status"], "keep_partial")
        ep._final_posture.assert_not_called()
        self.dispatch.assert_not_called()

    def test_correcting_lift_uses_a_new_plan_but_reformatting_does_not(self):
        self.frame()
        self.feedback("find_objects", text="part")
        args = dict(source_id=1, arm="right", lift_height_m="0.10")
        for _ in range(self.guard.PAUSE_AFTER):
            self.feedback("pick_object", "Blocked: clearance", **args)
        with self.actions.python_scope():
            with self.assertRaises(CallFailed):
                self.actions.worker_dispatch("pick_object", ("right", self.objects[0]), {"lift_height_m": .1})
            self.actions.worker_dispatch("pick_object", ("right", self.objects[0]), {"lift_height_m": .12})
        self.dispatch.assert_called_once()

    def test_new_measurements_and_distinct_physical_targets_support_long_tasks(self):
        self.frame(warning="uncertain")
        self.feedback("find_objects", text="part")
        for views in (("head",), ("head", "right_wrist"), ("head", "left_wrist")):
            for _ in range(4):
                self.feedback("observe_scene")
            self.frame(views=views)
            self.feedback("measure_object", object_id=1)
            self.assertEqual(self.guard.stalled, 0)
        for n in range(self.guard.STOP_AFTER + 1):
            self.frame(identifier=n + 2, x=-.48 + n * .04)
            self.feedback("inspect_object", object_id=n + 2, arm="left")
            self.assertFalse(self.actions.stalled)
            self.assertNotIn("inspect_object", self.actions.paused)
        self.assertEqual(self.guard.stalled, 0)

    def test_python_aliases_share_cooldown_and_bound_repeated_requests_per_cell(self):
        self.frame()
        self.feedback("find_objects", text="part")
        item = self.objects[0]
        for n in range(self.guard.PAUSE_AFTER):
            with self.actions.python_scope():
                self.actions.worker_dispatch("side_view", ("left", item), {})
                self.feedback("python", code=f"saved_method(left, item) # {n}")
        self.assertTrue(self.guard.reject("inspect_object", dict(arm="left", object_id=1)))
        with self.actions.python_scope():
            with self.assertRaises(CallFailed):
                self.actions.worker_dispatch("side_view", ("left", item), {})
            for _ in range(2):
                self.actions.worker_dispatch("side_view", ("right", item), {})
            with self.assertRaises(CallFailed):
                self.actions.worker_dispatch("side_view", ("right", item), {})
        with self.actions.python_scope():
            self.actions.worker_dispatch("side_view", ("right", item), {})

    def test_python_manual_path_advances_but_dry_runs_and_repeated_endpoints_stall(self):
        angles = (90., 0., 0.)
        for n in range(self.guard.STOP_AFTER + 1):
            pos = (.005 * n, .1, .9)
            self.dispatch.return_value = Move("left", True, True, pos, angles, pos, angles)
            with self.actions.python_scope("contact"):
                self.actions.worker_dispatch("goto", ("left", pos), {})
                self.feedback("python", code="move_next()")
                self.assertNotIn("python", self.actions.paused)
                self.assertEqual(self.guard.stalled, 0)
        for n in range(self.guard.STOP_AFTER):
            with self.actions.python_scope("contact"):
                self.actions.worker_dispatch("goto", ("left", pos), {})
                self.dispatch.return_value = Move("left", True, True, pos, angles, (n, .1, .9), angles,
                                                  dry_run=True)
                self.actions.worker_dispatch("goto", ("left", pos), {"dry_run": True})
                self.feedback("python", code=f"test_path({n})")
        self.assertTrue(self.actions.stalled)

    def test_identical_python_can_inspect_distinct_targets(self):
        for n in range(self.guard.STOP_AFTER + 1):
            self.frame(identifier=n + 1, x=-.45 + n * .055)
            with self.actions.python_scope():
                self.actions.worker_dispatch("side_view", ("left", self.objects[0]), {})
                self.feedback("python", code="inspect_next()")
            self.assertFalse(self.actions.stalled)
            self.assertNotIn("python", self.actions.paused)

    def test_saved_manual_uncertain_load_and_handoff_prevent_automatic_stop(self):
        for _ in range(self.guard.STOP_AFTER):
            self.feedback("python", "ValueError: no action", code="err()")
        self.assertTrue(self.actions.stalled)
        self.session.manipulation.carries["left"] = SimpleNamespace(source=1)
        self.assertFalse(self.actions.stalled)
        self.session.manipulation.carries.clear()
        for value in (True, None):
            self.loads["right"] = value
            self.assertFalse(self.actions.stalled)
        self.loads["right"] = False
        self.session.instruction = "Return both arms home between turns."
        self.actions = ManagedActions(self.session, self.dispatch, {}, Mock())
        for _ in range(self.guard.STOP_AFTER):
            self.feedback("observe_scene")
        self.assertTrue(self.actions.guard.should_stop)
        self.assertFalse(self.actions.stalled)
