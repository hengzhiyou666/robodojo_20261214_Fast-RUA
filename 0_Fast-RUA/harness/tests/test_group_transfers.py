"""Synthetic public observations through the managed tool and release-review paths."""
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

from rua_harness.kernel.host import CallFailed
from rua_harness.robot.results import Thing
from rua_harness.runtime.context_manager import ContextManager
from rua_harness.runtime.episode import Episode, TOOLS
from rua_harness.runtime.managed_actions import ManagedActions
from rua_harness.xpl.object_tools import ObjectTools


class GroupTransferTests(TestCase):
    def start(self, instruction="Nest all cups into one stable stack."):
        self.calls, self.events, self.turn = [], [], 0
        self.snap = SimpleNamespace(step=0, seq=0)
        host = SimpleNamespace(snap=self.snap, _things=lambda: self.objects, log=self.events.append)
        self.motion = SimpleNamespace(last_release=None, carries={})
        self.session = SimpleNamespace(host=host, step=0, over=False, instruction=instruction,
                                       manipulation=self.motion)
        self.frame((11, -.24), (14, .01), (19, .24))
        self.actions = ManagedActions(self.session, self.dispatch, {}, self.events.append,
                                      context=ContextManager())
        self.act("find_objects", text="cup")

    def frame(self, *positions):
        self.snap.seq += 1
        self.snap.step += 1
        self.session.step = self.snap.step
        self.objects = [Thing(i, "cup", True, (x, .1, .82), .86, (.1, .1, .08),
                              views=["head"], step=self.snap.step, seq=self.snap.seq)
                        for i, x in positions]

    def dispatch(self, name, args, kwargs):
        self.calls.append(name)
        if name == "find":
            return list(self.objects)
        if name == "measure":
            return next(o for o in self.objects if o.id == args[0].id)
        if name == "look":
            return None
        if name == "pick_and_place":
            if self.motion.last_release:
                raise CallFailed("NotExecuted", "No reachable oblique wrist view.")
            arm, source, target = args
            self.frame((14, .01), (33, .015), (19, .24))
            self.motion.last_release = dict(source=source.id, target=target.id,
                                            xy=target.center[:2], seq=self.snap.seq)
            return dict(arm=arm, status="released_unverified", source=source.id, target=target.id)
        self.fail(f"Unexpected dispatch of {name}")

    def offered(self):
        return {item["function"]["name"]: item["function"]["parameters"]["properties"]
                for item in self.actions.tools(TOOLS)}

    def act(self, name, **args):
        self.assertIn(name, self.offered())
        before = self.session.step
        _, error = self.actions.run(name, args)
        self.assertIsNone(error)
        self.turn += 1
        self.actions.feedback(name, args, error, self.turn, before, True)

    def transfer(self):
        self.act("pick_and_place", arm="left", source_id=11, destination_id=14)
        self.assertTrue(any(e["kind"] == "scene_refresh" for e in self.events))
        self.act("verify_placement", destination_id="14")

    def last_release(self, instruction="Nest all three cups into one stable stack."):
        self.start(instruction)
        self.transfer()
        self.frame((44, .012))
        self.motion.last_release = dict(source=19, target=14, xy=(.01, .1), seq=self.snap.seq - 1)
        self.turn += 1
        self.actions.feedback("place_object", {"arm": "right"}, None, self.turn, self.session.step - 1, True)
        self.assertEqual(self.actions.memory.member_count, 3)

    def assert_complete_refused(self):
        self.assertNotIn("complete", self.offered()["finish"]["status"]["enum"])
        # Exercise the actual terminal call handler even if a model ignores the schema.
        episode = Episode.__new__(Episode)
        episode.actions, episode.session, episode.finish = self.actions, self.session, None
        self.turn += 1
        episode.turns, episode.turn_pictures = self.turn, []
        episode._final_posture = Mock()
        response = episode._answer_inner({"function": {
            "name": "finish", "arguments": '{"status":"complete","summary":"All done."}'}})
        self.assertIn("Invalid arguments:", response)
        episode._final_posture.assert_not_called()
        self.assertIsNone(episode.finish)

    def test_last_release_needs_review_before_finish_has_priority(self):
        self.last_release()
        self.assertEqual(next(iter(self.offered())), "verify_placement")
        self.assert_complete_refused()
        self.act("verify_placement", destination_id=44)
        choices = self.offered()
        self.assertEqual(next(iter(choices)), "finish")
        self.assertIn("complete", choices["finish"]["status"]["enum"])
        self.assertFalse(self.actions.argument_error("finish", dict(status="complete", summary="Checked.")))
        self.assertNotIn("verify_grasp", choices)
        self.calls.clear()
        self.assertTrue(self.actions.run("verify_grasp", {"arm": "right"})[1])
        self.assertFalse(self.calls)

    def test_reviewed_group_reopens_only_for_explicit_correction(self):
        self.last_release()
        self.act("verify_placement", destination_id=44)
        self.assertEqual(self.offered()["verify_placement"]["needs_correction"]["enum"], [True])
        self.calls.clear()
        for options in ({}, {"needs_correction": False}):
            _, error = self.actions.run("verify_placement", dict(destination_id=44, **options))
            self.assertIn("needs_correction", error)
            self.turn += 1
            self.actions.feedback("verify_placement", dict(destination_id=44, **options), error,
                                  self.turn, self.session.step, False)
            self.assertTrue(self.actions.final_review)
            self.assertNotIn("verify_grasp", self.offered())
        self.assertFalse(self.calls)
        self.act("verify_placement", destination_id=44, needs_correction="true")
        self.assertTrue(self.actions.memory.repair)
        self.assertIn("pick_and_place", self.offered())
        self.assert_complete_refused()

    def test_final_review_cannot_compensate_for_missing_count_or_order(self):
        for instruction in ("Nest all four cups into one stable stack.",
                            "Stack all cups into one tower. Follow the required color order."):
            with self.subTest(instruction=instruction):
                self.last_release(instruction)
                self.act("verify_placement", destination_id=44)
                self.assertTrue(self.actions.progress.group_reviewed)
                self.assertFalse(self.actions.final_review)
                self.assert_complete_refused()

    def test_first_pick_requires_support_even_before_group_exists(self):
        self.start()
        self.assertFalse(self.actions.memory.active)
        self.calls.clear()
        params = {f["function"]["name"]: f["function"]["parameters"] for f in self.actions.tools(TOOLS)}
        self.assertIn("destination_id", params["pick_object"]["required"])
        self.assertNotIn("enum", params["pick_object"]["properties"]["destination_id"])
        for arm in ("left", "right", "auto"):
            args = dict(source_id=11, arm=arm, grasp_mode="rim")
            self.assertIn("destination_id", self.actions.run("pick_object", args)[1])
            for target in (14, 19):
                self.assertFalse(self.actions.argument_error("pick_object", dict(args, destination_id=target)))
        for name in ("rim_pick", "pick_object", "pick_and_place"):
            for args in (("left", self.objects[0]), ("left", self.objects[0], None)):
                with self.assertRaisesRegex(CallFailed, "destination"):
                    self.actions.worker_dispatch(name, args, {})
        self.assertFalse(self.calls)
        self.assertEqual(self.actions.functions, ObjectTools.schemas())

    def test_hold_only_keeps_destination_optional_for_both_interfaces(self):
        self.start("Lift one cup and finish holding it.")
        self.offered()
        self.assertFalse(self.actions.argument_error("pick_object", dict(source_id=11)))
        self.actions._dispatch = lambda name, args, kwargs: name
        self.assertEqual(self.actions.worker_dispatch("rim_pick", ("left", self.objects[0], None), {}), "rim_pick")

    def test_verified_group_restricts_pick_schema_and_rejects_wrong_ids_before_dispatch(self):
        self.start()
        baseline = deepcopy(self.offered())
        self.transfer()
        current = self.offered()
        self.calls.clear()
        self.assertCountEqual(current["verify_placement"]["destination_id"]["enum"], [14, 33])
        self.assertEqual(current["inspect_object"]["object_id"]["enum"], [19])
        self.assertTrue(self.actions.argument_error("pick_object", {"source_id": 19}))
        for name in ("pick_object", "pick_and_place"):
            fields = current[name]
            self.assertEqual(fields["source_id"]["enum"], [19])
            self.assertEqual(fields["destination_id"]["enum"], [14])
            self.assertCountEqual(fields["arm"]["enum"], ["auto", "right"])
            valid = dict(arm="auto", source_id="19", destination_id="14")
            self.assertFalse(self.actions.argument_error(name, valid))
            for wrong in (dict(source_id=33), dict(source_id="14"), dict(destination_id=33), dict(arm="left")):
                self.assertTrue(self.actions.run(name, {**valid, **wrong})[1])
            self.assertNotIn("enum", baseline[name]["source_id"])
        self.assertEqual(self.calls, [])
        self.assertEqual(self.actions.functions, ObjectTools.schemas())

    def test_python_alias_cannot_pick_the_group_or_a_stale_object(self):
        self.start()
        old_source = self.objects[2]
        self.transfer()
        self.offered()
        self.calls.clear()
        forged = replace(self.objects[2], center_xyz=self.objects[0].center_xyz)
        for source in (old_source, self.objects[1], forged):
            for name in ("rim_pick", "pick_object", "pick_and_place"):
                with self.assertRaises(CallFailed):
                    self.actions.worker_dispatch(name, ("right", source, self.objects[0]), {})
        self.assertEqual(self.calls, [])

    def test_python_cell_must_wait_for_scene_review_after_release(self):
        self.start()
        self.offered()
        with self.actions.python_scope():
            self.actions.worker_dispatch("pick_and_place", ("left", self.objects[0], self.objects[1]), {})
            self.calls.clear()
            with self.assertRaises(CallFailed):
                self.actions.worker_dispatch("rim_pick", ("right", self.objects[1], self.objects[0]), {})
        self.assertEqual(self.calls, [])

    def test_path_failure_reopens_the_other_arm_without_forgetting_the_source(self):
        self.start()
        self.transfer()
        self.offered()
        args = dict(source_id=19, destination_id=14, arm="right")
        _, error = self.actions.run("pick_and_place", args)
        self.assertIn("No reachable", error)
        self.actions.feedback("pick_and_place", args, error, self.turn + 1, self.session.step, True)
        fields = self.offered()["pick_and_place"]
        self.assertIn("left", fields["arm"]["enum"])
        self.assertEqual(fields["source_id"]["enum"], [19])
        self.assertEqual(fields["destination_id"]["enum"], [14])

    def test_review_can_explicitly_reopen_the_group_for_correction(self):
        self.start()
        self.transfer()
        self.act("verify_placement", destination_id=14, needs_correction="true")
        self.assertNotIn("enum", self.offered()["pick_object"]["source_id"])
        self.assertFalse(self.actions.review_due)
        self.assertNotIn("complete", self.offered()["finish"]["status"]["enum"])

    def test_a_carry_uses_its_planned_goal_when_support_is_not_visible(self):
        self.start()
        self.transfer()
        self.motion.carries["right"] = SimpleNamespace(source=19, target=14)
        self.frame()
        self.act("observe_scene")
        current = self.offered()
        self.assertNotIn("pick_object", current)
        self.assertNotIn("destination_id", current["place_object"])
        self.assertTrue(self.actions.argument_error("place_object", dict(arm="right", destination_id=14)))
        self.assertFalse(self.actions.argument_error("place_object", dict(arm="right")))
        self.assertFalse(self.actions.stalled)

    def test_cross_tool_stall_stops_partial_only_with_no_carry(self):
        self.start()
        self.transfer()
        for n in range(self.actions.guard.STOP_AFTER):
            self.frame((14, .01), (19 + n, .24))
            self.act("find_objects", text="cup")
        self.assertTrue(self.actions.stalled)
        self.motion.carries["right"] = SimpleNamespace(source=19)
        self.assertFalse(self.actions.stalled)

    def test_local_view_preserves_restrictions_and_new_outline_ids_replace_stale_ones(self):
        self.start()
        self.transfer()
        self.frame((19, .24))
        self.act("observe_scene")
        limited = self.offered()
        self.assertNotIn("pick_and_place", limited)
        self.assertNotIn("pick_object", limited)
        self.assertFalse(self.actions.review_due)
        self.frame((44, .012), (29, .241))
        self.act("find_objects", text="cup")
        self.act("verify_placement", destination_id=44)
        current = self.offered()["pick_and_place"]
        self.assertEqual(current["source_id"]["enum"], [29])
        self.assertEqual(current["destination_id"]["enum"], [44])

    def test_missing_source_is_not_completion_but_final_review_allows_it(self):
        self.start()
        self.transfer()
        self.frame((14, .01))
        self.act("find_objects", text="cup")
        decisions = self.offered()
        self.assertNotIn("pick_and_place", decisions)
        self.assertNotIn("complete", decisions["finish"]["status"]["enum"])
        self.assertIn("keep_partial", decisions["finish"]["status"]["enum"])
        self.assertFalse(self.actions.review_due)
        self.frame((14, .01), (19, .24))
        self.act("find_objects", text="cup")
        self.frame((44, .012))
        # The survey must observe a fresh frame after opening and retreat.
        self.motion.last_release = dict(source=19, target=14, xy=(.01, .1), seq=self.snap.seq - 1)
        self.actions.feedback("place_object", {"arm": "right"}, None, self.turn + 1,
                              self.session.step - 1, True)
        self.turn += 1
        self.act("verify_placement", destination_id=44)
        self.assertTrue(self.actions.review_due)
        self.assertIn("complete", self.offered()["finish"]["status"]["enum"])
        self.assertIsNone(self.actions.completion.last)

    def test_generic_rearrangement_keeps_original_choices(self):
        self.start("Rearrange the cups and then separate them again.")
        original = self.offered()["pick_and_place"]
        self.transfer()
        self.assertEqual(self.offered()["pick_and_place"], original)

    def test_missing_explicit_order_also_blocks_non_group_completion(self):
        self.start("Stack the pieces following the required color order.")
        self.assertFalse(self.actions.memory.enabled)
        self.assert_complete_refused()
        self.assertIn("unknown", self.actions.review_hint)
