"""Synthetic public observations through the managed tool and release-review paths."""
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase

from rua_harness.kernel.host import CallFailed
from rua_harness.robot.results import Thing
from rua_harness.runtime.context_manager import ContextManager
from rua_harness.runtime.episode import TOOLS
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
        self.motion.last_release = dict(source=19, target=14, xy=(.01, .1), seq=self.snap.seq)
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
