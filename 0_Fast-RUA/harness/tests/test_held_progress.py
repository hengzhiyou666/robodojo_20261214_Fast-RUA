"""Exercise managed arm choices and repeated feedback without a motion backend."""
import os
from dataclasses import replace
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

from rua_harness.kernel.host import CallFailed
from rua_harness.robot.results import Thing
from rua_harness.runtime.episode import TOOLS
from rua_harness.runtime.managed_actions import ManagedActions


class HeldProgressTests(TestCase):
    def setUp(self):
        self.calls, self.events, self.objects = [], [], []
        self.hands = {arm: NS(holding=False, goal=1., gripper=1., at=(0., 0., .9),
                              home_dist_m=.12, home_turn_deg=10.) for arm in ("left", "right")}
        self.snap = NS(seq=1, step=1, arms=self.hands)
        host = NS(snap=self.snap, rig=NS(arms=tuple(self.hands)), _things=lambda: self.objects,
                  _state=lambda: NS(arms=self.hands),
                  driver=NS(holding=lambda arm: self.hands[arm].holding))
        self.carries = {}
        self.session = NS(host=host, step=1, over=False, instruction="Manipulate the parts.",
                          manipulation=NS(carries=self.carries, last_release=None))
        self.actions = ManagedActions(self.session, self.dispatch, {}, self.events.append)
        self.turn = 0

    def dispatch(self, name, args, kwargs):
        self.calls.append(name)
        if name == "state":
            return NS(arms=self.hands)
        if name != "look":
            self.fail(f"Unexpected action {name}")

    def hold(self, arm="right", source=8):
        self.carries[arm] = NS(source=source, opening=False, status="holding", payload=object())
        self.hands[arm].holding = True
        self.hands[arm].gripper = .13
        self.hands[arm].goal = 0.

    def scene(self):
        obj = Thing(8, "part", True, (.1, .1, .81), .82, (.06, .04, .02),
                    views=["head"], seq=self.snap.seq, step=self.snap.step)
        self.objects[:] = [obj, replace(obj, id=13, center_xyz=(-.2, .1, .81))]

    def offered(self):
        return {f["name"]: f["parameters"]["properties"]
                for item in self.actions.tools(TOOLS) if (f := item["function"])}

    def feedback(self, name, args, error=None, before=1):
        self.turn += 1
        self.actions.feedback(name, args, error, self.turn, before, True)

    def check(self, arm="right"):
        self.offered()
        args = dict(arm=arm)
        _, error = self.actions.run("verify_grasp", args)
        self.assertIsNone(error)
        self.feedback("verify_grasp", args)

    def test_saved_arm_only_and_live_recheck_on_both_paths(self):
        self.hold()
        tools = self.offered()
        for name in ("verify_grasp", "place_object"):
            self.assertEqual(tools[name]["arm"]["enum"], ["right"])
            self.assertIn("Invalid arm", self.actions.run(name, dict(arm="left"))[1])
        self.assertEqual(tools["recover"]["arm"]["enum"], ["left", "right"])
        self.carries["right"].opening = True
        self.assertIn("NotExecuted", self.actions.run("place_object", dict(arm="right"))[1])
        self.assertNotIn("place_object", self.offered())
        with self.assertRaises(CallFailed):
            self.actions.worker_dispatch("place", ("right",), {})
        self.assertFalse(self.calls)

    def test_manual_and_uncertain_load_can_check_without_saved_placement(self):
        for value in (True, None):
            self.hands["left"].holding = value
            tools = self.offered()
            self.assertEqual(tools["verify_grasp"]["arm"]["enum"], ["left"])
            self.assertNotIn("place_object", tools)
            self.assertIn("recover", tools)
        self.hold()
        self.hands["right"].holding = None
        self.assertNotIn("place_object", self.offered())
        self.assertEqual(self.offered()["verify_grasp"]["arm"]["enum"], ["left", "right"])

    def test_repeated_wrong_arm_does_not_disable_the_saved_arm(self):
        self.hold()
        args = dict(arm="left")
        for _ in range(3):
            self.offered()
            _, error = self.actions.run("place_object", args)
            self.assertIn("Invalid arm", error)
            self.feedback("place_object", args, error)
        self.assertEqual(self.offered()["place_object"]["arm"]["enum"], ["right"])
        self.assertFalse(self.calls)

    def test_duplicate_read_has_a_bounded_pause_and_inspection_remains_available(self):
        self.hold()
        self.check()
        self.check()
        self.assertEqual(self.actions.guard.stalled, 1)
        tools = self.offered()
        self.assertNotIn("verify_grasp", tools)
        self.assertIn("place_object", tools)
        self.assertIn("recover", tools)
        self.assertIn("action=inspect", self.actions.guidance)
        args = dict(arm="right")
        _, error = self.actions.run("verify_grasp", args)
        self.assertIn("paused", error)
        self.assertEqual(self.calls, ["look", "state"] * 2)
        self.feedback("verify_grasp", args, error)
        self.assertNotIn("verify_grasp", self.offered())
        self.feedback("observe_scene", {})
        self.assertIn("verify_grasp", self.offered())
        self.check()
        self.check()
        args["action"] = "inspect"
        self.assertIsNone(self.actions.run("recover", args)[1])
        self.feedback("recover", args)
        self.assertIn("verify_grasp", self.offered())
        self.assertGreater(self.actions.guard.stalled, 3)

    def test_arm_load_feedback_and_frame_changes_reopen_checks(self):
        self.hold()
        self.hold("left", 9)
        self.check()
        self.check()
        self.assertEqual(self.offered()["verify_grasp"]["arm"]["enum"], ["left"])
        self.assertEqual(self.offered()["place_object"]["arm"]["enum"], ["left", "right"])
        self.snap.seq += 1
        self.check()
        self.hands["right"].gripper = .10
        self.check()
        self.assertEqual(self.actions.guard.stalled, 0)
        self.check()
        self.assertEqual(self.offered()["verify_grasp"]["arm"]["enum"], ["left"])
        self.carries["right"].source = 19
        self.check()
        self.assertEqual(self.actions.guard.stalled, 0)

    def test_held_failures_stall_without_automatic_stop_or_release(self):
        self.hold()
        guard = self.actions.guard
        self.feedback("pick_object", dict(arm="right", source_id=8), "Blocked: retreat interrupted")
        self.assertEqual(guard.stalled, 0)
        for _ in range(guard.STOP_AFTER):
            self.feedback("verify_grasp", dict(arm="right"), "Invalid arguments: wrong field")
        self.assertEqual(guard.stalled, guard.STOP_AFTER)
        self.assertIn("load", guard.hint)
        self.assertFalse(self.actions.stalled)
        self.assertFalse(self.calls)
        self.assertIn("verify_grasp", self.offered())
        self.carries.clear()
        self.hands["right"].holding = False
        self.feedback("observe_scene", {})
        self.assertEqual(guard.stalled, 0)
        self.assertNotIn("place_object", self.offered())

    def test_contact_requires_empty_hands_open_selected_hand_and_live_ids(self):
        self.assertNotIn("contact_move", self.offered())
        self.scene()
        self.hands["left"].gripper = .97
        self.actions.api.review.ambiguous.add(8)
        tools = self.offered()
        self.assertEqual(tools["contact_move"]["target_id"]["enum"], [13])
        self.assertEqual(tools["contact_move"]["arm"]["enum"], ["right"])
        self.assertNotIn("align_and_insert", tools)
        self.hands["left"].holding = None
        self.assertNotIn("contact_move", self.offered())
        self.hands["left"].holding = False
        self.hands["left"].goal = 0.
        self.assertNotIn("contact_move", self.offered())
        self.hands["left"].goal = 1.
        self.snap.seq += 1
        self.assertNotIn("contact_move", self.offered())
        self.assertFalse(self.calls)

    def test_insert_requires_payload_and_separate_visible_destination(self):
        self.scene()
        self.hold()
        tools = self.offered()
        self.assertNotIn("contact_move", tools)
        self.assertEqual(tools["align_and_insert"]["arm"]["enum"], ["right"])
        self.assertEqual(tools["align_and_insert"]["destination_id"]["enum"], [13])
        self.carries["right"].payload = None
        self.assertNotIn("align_and_insert", self.offered())
        self.assertIn("place_object", self.offered())
        self.hold()
        self.objects.pop()
        self.assertNotIn("align_and_insert", self.offered())
        self.assertFalse(self.calls)

    def test_insert_uses_place_once_and_rechecks_even_after_the_tool_is_listed(self):
        self.scene()
        self.hold()
        self.offered()
        args = dict(arm="right", destination_id="13")
        with patch.object(self.actions, "_dispatch", return_value={"status": "released_unverified"}) as call:
            _, error = self.actions.run("align_and_insert", args)
            self.assertIsNone(error)
            call.assert_called_once_with("place", ("right", self.objects[1]), {"relation": "slot"})
            self.actions.api.review.ambiguous.add(13)
            _, error = self.actions.run("align_and_insert", args)
            self.assertIn("NotExecuted", error)
            self.assertEqual(self.actions.counts, {"place": 1})

    def test_stopped_contact_is_an_unsuccessful_decision_even_after_motion(self):
        self.scene()
        self.offered()
        args = dict(arm="left", mode="push", direction="x+", distance_m=.02, target_id=8)
        with patch.object(self.actions.api, "call", return_value='{"status":"stopped"}'):
            answer, error = self.actions.run("contact_move", args)
        self.assertIn("stopped", answer)
        self.assertIn("Blocked", error)
        self.session.step += 1
        self.feedback("contact_move", args, error)
        self.assertEqual(self.actions.guard.stalled, 1)
        self.assertEqual(self.events[-1]["name"], "contact_move")
        self.assertEqual(self.events[-1]["error"], error)

    def test_completed_contact_counts_each_reached_position_once(self):
        self.scene()
        self.offered()
        self.feedback("find_objects", {"text": "part"})
        args = dict(arm="left", mode="push", direction="x+", distance_m=.02, target_id=8)
        report = '{"status":"motion_complete","stroke_at_m":[0.1,0.2,0.85],"effect":"unverified"}'
        with patch.object(self.actions.api, "call", return_value=report):
            for stalled in (0, 1):
                before = self.session.step
                _, error = self.actions.run("contact_move", args)
                self.assertIsNone(error)
                self.session.step += 1
                self.feedback("contact_move", args, before=before)
                self.assertEqual(self.actions.guard.stalled, stalled)
                self.assertFalse(self.actions.progress.checked)

    def test_hang_requires_enabled_backend_except_for_verification(self):
        self.hold()
        args = dict(arm="right", destination_id=13, relation="hang")
        with patch.dict(os.environ, RUA_ANYPLACE_ENABLED="1"):
            self.assertIn("hang", self.offered()["place_object"]["relation"]["enum"])
        with patch.dict(os.environ, RUA_ANYPLACE_ENABLED="0"):
            self.assertIn("NotExecuted", self.actions.run("place_object", args)[1])
            tools = self.offered()
            for name in ("pick_object", "pick_and_place", "place_object"):
                self.assertNotIn("hang", tools[name]["relation"]["enum"])
            self.assertIn("hang", tools["verify_placement"]["relation"]["enum"])
            with self.assertRaises(CallFailed):
                self.actions.worker_dispatch("place", ("right",), {"relation": "hang"})
        self.assertFalse(self.calls)

    def test_single_stack_has_only_on_relation_from_first_move(self):
        self.session.instruction = "Stack all parts together into a single tower."
        self.actions = ManagedActions(self.session, self.dispatch, {}, self.events.append)
        self.scene()
        self.hold()
        with patch.dict(os.environ, RUA_ANYPLACE_ENABLED="1"):
            tools = self.offered()
            for name in ("pick_object", "pick_and_place", "place_object", "verify_placement"):
                self.assertEqual(tools[name]["relation"]["enum"], ["on"])
            self.assertNotIn("align_and_insert", tools)
            self.assertIn("Invalid relation", self.actions.run(
                "place_object", dict(arm="right", destination_id=13, relation="slot"))[1])
        self.assertFalse(self.calls)

    def test_old_registry_keeps_its_tools_and_has_no_phantom_pauses(self):
        omitted = {"contact_move", "align_and_insert"}
        self.actions.functions = [t for t in self.actions.functions if t["function"]["name"] not in omitted]
        self.hold()
        self.assertFalse(omitted & self.actions.paused)
        self.assertFalse(omitted & self.offered().keys())
        self.check()
