"""Public tool decisions over synthetic remeasurements. No benchmark or model."""
from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

import numpy as np

from rua_harness.kernel.host import CallFailed
from rua_harness.robot.results import Mask, Thing
from rua_harness.runtime.context_manager.progress_guard import ProgressGuard, same_outline
from rua_harness.runtime.managed_actions import ManagedActions
from rua_harness.runtime.tool_feedback import correction
from rua_harness.xpl.object_tools import ObjectTools


def part(ident, x, z=.8, *, views=("head",)):
    return Thing(ident, "part", True, (x, .1, z), z + .03, (.06, .05, .06),
                 views=list(views), step=0, seq=1)


class OutlineTests(TestCase):
    def setUp(self):
        self.mask = Mask(11, "head", "part", .9, np.eye(5, dtype=bool), (0, 0, 4, 4),
                         (2., 2.), 5, seq=1, frame_id="head-one")
        self.wrist = replace(self.mask, id=12, cam="left_wrist", frame_id="wrist-one")
        self.source = replace(part(91, -.2), masks={"head": self.mask, "left_wrist": self.wrist})

    def test_mask_and_thing_use_the_matching_camera_not_object_id(self):
        self.assertTrue(same_outline(self.source, self.mask))
        self.assertTrue(same_outline(self.wrist, self.source))
        self.assertTrue(same_outline(self.mask, replace(self.mask, id=16, pixels=self.mask.pixels.copy())))
        different = replace(self.mask, id=self.source.id, pixels=np.fliplr(self.mask.pixels))
        for other in (different, replace(self.mask, seq=2), replace(self.mask, frame_id="head-two"),
                      replace(self.mask, cam="right_wrist"), (0., .1, .8), None):
            self.assertFalse(same_outline(self.source, other))
        empty = replace(self.mask, pixels=np.zeros_like(self.mask.pixels), area=0)
        self.assertFalse(same_outline(empty, replace(empty, id=30)))

    def test_shared_head_mask_does_not_merge_different_wrist_observations(self):
        self.assertTrue(same_outline(self.source, replace(self.source, id=99)))
        different = replace(self.wrist, id=13, pixels=np.fliplr(self.wrist.pixels))
        for other in (replace(self.source, masks={"head": self.mask, "left_wrist": different}),
                      replace(self.source, masks={"head": self.mask}), replace(self.source, seq=2),
                      replace(self.source, found=False), part(81, -.2)):
            self.assertFalse(same_outline(self.source, other))

    def test_aliased_outlines_block_both_call_paths_before_motion(self):
        alias = replace(self.source, id=93)
        host = SimpleNamespace(_things=lambda: [self.source, alias], snap=SimpleNamespace(step=0, seq=1))
        session = SimpleNamespace(host=host, instruction="Move one part onto another.",
                                  manipulation=SimpleNamespace(carries={}, last_release=None))
        dispatch = Mock()
        actions = ManagedActions(session, dispatch, {}, Mock())
        args = dict(source_id=91, destination_id=93, arm="left")
        for name in ("pick_object", "pick_and_place"):
            _, error = actions.run(name, args)
            self.assertIn("distinct", error)
            actions.guard.record(name, args, error, carrying=False, released=False, evidence=[], checked=False)
            with actions.python_scope(), self.assertRaisesRegex(CallFailed, "distinct"):
                actions.worker_dispatch(name, ("left", self.source, self.mask), {})
        dispatch.assert_not_called()
        self.assertIn("outlines", actions.guard.transfer_hint((91, 93)))
        self.assertFalse(actions.guard.reject("pick_object", args))
        # A real camera can assign the same number to an unrelated mask.
        other = replace(self.mask, id=self.source.id, pixels=np.fliplr(self.mask.pixels))
        with actions.python_scope():
            actions.worker_dispatch("pick_and_place", ("left", self.source, other), {})
        dispatch.assert_called_once()


class TransferPairsTests(TestCase):
    def setUp(self):
        self.guard = ProgressGuard()
        self.objects = [part(17, -.2), part(43, .12)]
        self.pair = dict(source_id="017", destination_id="43", arm="left", grasp_mode="pinch")
        self.observe(self.objects)

    def observe(self, objects):
        self.evidence = self.guard.observations(objects, [o.id for o in objects])
        self.record("find_objects", {}, None)

    def record(self, name="pick_object", args=None, error="Blocked: path", **state):
        defaults = dict(carrying=False, released=False, evidence=self.evidence, checked=False)
        self.guard.record(name, args if args is not None else self.pair, error, **{**defaults, **state})

    def test_self_target_refused_without_motion_in_both_interfaces(self):
        host = SimpleNamespace(_things=lambda: self.objects, snap=SimpleNamespace(step=0, seq=1))
        session = SimpleNamespace(host=host, instruction="Move one part onto another.",
                                  manipulation=SimpleNamespace(carries={}, last_release=None))
        dispatch = Mock()
        actions = ManagedActions(session, dispatch, {}, Mock())
        args = dict(self.pair, destination_id=17)
        for name in ("pick_object", "pick_and_place"):
            self.assertIn("distinct", actions.run(name, args)[1])
            self.assertIn("distinct", actions.guard.reject(name, args))
        for name in ("pick_object", "pick_and_place", "rim_pick"):
            with actions.python_scope(), self.assertRaisesRegex(CallFailed, "distinct"):
                actions.worker_dispatch(name, ("left", self.objects[0], self.objects[0]), {})
        dispatch.assert_not_called()

    def test_self_target_feedback_survives_same_read_but_never_contains_generated_ids(self):
        args = dict(source_id="09020", destination_id=9020)
        reason = correction("pick_object", args, ObjectTools.schemas())
        self.assertIn("distinct", reason)
        self.assertNotIn("9020", reason)
        self.record("pick_object", args, "Invalid arguments: " + reason)
        self.observe(self.objects)
        self.assertIn("missing", self.guard.transfer_hint((17,)))
        hint = self.guard.transfer_hint((17, 43))
        self.assertIn("different", hint)
        self.assertNotIn("9020", hint)
        self.assertNotIn("43", hint)
        self.assertFalse(self.guard.reject("pick_object", self.pair))
        self.observe([*self.objects, part(91, .32)])
        self.assertFalse(self.guard.transfer_hint((17, 43, 91)))

    def test_failed_pair_shared_across_tools_and_resegmentation_only_for_same_plan(self):
        self.record()
        self.assertFalse(self.guard.reject("pick_and_place", self.pair))
        self.observe([part(18, -.201), part(45, .121)])
        current = dict(self.pair, source_id=18, destination_id="045", relation="on", orientation="auto")
        self.record("pick_and_place", current)
        self.assertIn("twice", self.guard.transfer_hint((18, 45)))
        for name in ("pick_object", "pick_and_place"):
            self.assertIn("Repeated grasp", self.guard.reject(name, current))
            self.assertNotIn(name, self.guard.paused)
            for change in (dict(arm="right"), dict(grasp_mode="rim"), dict(relation="inside"),
                           dict(orientation="upright"), dict(source_id=9), dict(destination_id=66),
                           dict(source_id=45, destination_id=18)):
                self.assertFalse(self.guard.reject(name, {**current, **change}))
        self.assertFalse(self.guard.reject("pick_object", dict(current, lift_height_m=.14)))
        self.assertFalse(self.guard.reject("pick_object", dict(source_id=18)))
        self.observe([part(18, -.201, views=("head", "right_wrist")), part(45, .121)])
        self.assertFalse(self.guard.reject("pick_and_place", current))
        self.assertFalse(self.guard.transfer_hint())

    def test_two_layers_are_distinct_even_at_same_horizontal_position(self):
        self.observe([part(17, -.2), part(43, -.2, z=.86), part(51, -.2, z=.92)])
        self.assertFalse(self.guard.reject("pick_object", self.pair))
        self.record()
        self.record()
        self.assertTrue(self.guard.reject("pick_object", self.pair))
        self.assertFalse(self.guard.reject("pick_object", dict(self.pair, source_id=43, destination_id=17)))
        self.assertFalse(self.guard.reject("pick_object", dict(self.pair, source_id=51)))

    def test_rejected_or_successful_calls_cannot_create_or_extend_failure_pause(self):
        for error in (None, "Invalid arguments: missing", "Invalid call: unknown"):
            self.record(error=error)
            self.record(error=error)
        self.assertFalse(self.guard.reject("pick_and_place", self.pair))
        self.record()
        self.record()
        self.assertTrue(self.guard.reject("pick_and_place", self.pair))
        for _ in range(5):
            self.record(error="NotExecuted: Repeated grasp paused.")
        self.assertFalse(self.guard.reject("pick_and_place", self.pair))
        self.assertFalse(self.guard.transfer_hint())

    def test_worker_and_public_calls_share_failure_state_until_a_physical_transition(self):
        for state in (dict(carrying=True), dict(released=True)):
            with self.subTest(state=state):
                key = self.guard.attempt("pick_object", self.pair)
                self.record("python", {}, attempts=[key, key])
                self.assertFalse(self.guard.reject("pick_and_place", self.pair))
                self.record("pick_and_place")
                self.assertTrue(self.guard.reject("pick_object", self.pair))
                self.record("python", {}, "Retreat failed", **state)
                self.assertFalse(self.guard.reject("pick_object", self.pair))
                self.assertFalse(self.guard.transfer_hint())

    def test_malformed_arguments_do_not_create_a_plan_or_leak_into_hints(self):
        for change in (dict(relation=["unsafe"]), dict(orientation={"unsafe": 1}),
                       dict(grasp_mode=None), dict(source_id=True), dict(arm=[]), dict(destination_id={})):
            args = {**self.pair, **change}
            self.assertIsNone(self.guard.attempt("pick_object", args))
            self.record("pick_object", args, "Invalid arguments: unsafe")
        self.assertFalse(self.guard.transfer_hint())
        self.assertFalse(self.guard.reject("pick_object", self.pair))
