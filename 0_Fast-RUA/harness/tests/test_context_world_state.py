"""Public-policy observations only, with no simulator, model, or SAM service."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from rua_harness.kernel.host import CallFailed, CellResult
from rua_harness.robot.results import ArmStatus, Grip, Move, Status, Thing
from rua_harness.runtime.context_manager import ContextManager
from rua_harness.runtime.context_manager.world_state import RobotContext
from rua_harness.runtime.conversation import Conversation


class RobotContextTests(unittest.TestCase):
    def setUp(self):
        self.arm = ArmStatus("left", (-0.1256, 0.0, 0.82), (80, 45, 0), 0.8, 0.0, None, (), 0.1, 10)
        self.state = Status(5, 800, {"left": self.arm})
        self.thing = Thing(7, "bowl", True, (0.1, -0.2, 0.7987), top=0.8231, size=(0.14, 0.14, 0.05),
                           seq=12, step=5, views=["head", "left_wrist"])
        self.host = SimpleNamespace(snap=SimpleNamespace(seq=12, step=5, pictures_behind=0),
                                    _state=lambda: self.state, _things=lambda: [self.thing])
        self.session = SimpleNamespace(bench="robodojo", host=self.host, private_terminal_feedback=False,
                                       verdict={"success": True}, info={"private": "forbidden"})
        self.ctx = RobotContext()
        self.dispatch = Mock()
        self.turn = 1
        self.tracked = self.ctx.track(self.dispatch, lambda: self.turn)

    def snapshot(self, result=None):
        self.ctx.observe(self.turn, self.session, result)
        return self.ctx.render()

    def with_carry(self, **changes):
        self.arm.holding = True
        item = dict(arm="left", status="holding", source=7, target=9, goal=(.1, .05, .83),
                    offset=(.03, -.02, .04), angles=(75., 30., -90.))
        item.update(changes)
        snapshot = dict(carries=[item], failures=[])
        self.session.manipulation = SimpleNamespace(context_state=Mock(return_value=snapshot))
        return snapshot

    def test_live_tool_rules_by_arm_and_recovery_without_transcript_mutation(self):
        from dataclasses import replace
        self.state.arms["right"] = replace(self.arm, arm="right", holding=False)
        snapshot = self.with_carry()
        right = dict(arm="right", status="restricted", misses=2, blocked=1, last_xyz=[.2, .1, .88])
        snapshot["tools"] = [dict(arm="left", status="holding"), right]
        manager = ContextManager()
        conversation = Conversation("rules")
        conversation.user("goal")

        def prompt():
            manager.robot.observe(1, self.session)
            messages = manager.for_prompt(conversation)
            self.assertEqual(conversation.messages[0]["content"], "rules")
            self.assertEqual(messages[0]["role"], "system")
            self.assertEqual(manager.stats["estimated"], manager.budget.estimate(messages, ()))
            return messages[0]["content"], messages[-1]["content"]

        system, latest = prompt()
        self.assertIn("left (holding)", system)
        self.assertIn("place_object", system)
        self.assertIn("right (restricted)", system)
        self.assertIn("inspect_object", system)
        self.assertNotIn("0.8800", system)
        self.assertIn("right manual grasp misses=2 blocked poses=1 last miss=(0.2000,0.1000,0.8800)", latest)
        self.assertIn("place_object('left')", latest)
        for status, hint in (("miss", "measure_object"), ("empty", "other hand's load"),
                             ("manual_load", "No saved offset"), ("uncertain", "verify_grasp"),
                             ("recovery", "recover")):
            right.update(status=status, misses=1, blocked=0)
            system, latest = prompt()
            self.assertIn(hint, system.split("- right")[1])
            self.assertNotIn("restricted", system)
            self.assertEqual("last miss=" in latest, status == "miss")
        self.session.private_terminal_feedback = True
        self.assertEqual(prompt(), ("rules", "goal"))

    def test_empty_hand_open_advice_requires_feedback_not_just_a_close_command(self):
        self.arm.holding = False
        snapshot = dict(tools=[dict(arm="left", status="empty")], carries=[], failures=[])
        self.session.manipulation = SimpleNamespace(context_state=lambda: snapshot)
        self.arm.goal, self.arm.gripper = 0., .8
        self.assertNotIn("action=open", self.snapshot() + self.ctx.tool_prompt)
        self.assertIn("pick_and_place", self.ctx.tool_prompt)
        self.arm.gripper = .01
        self.assertIn("action=open", self.snapshot())
        self.assertIn("action=open", self.ctx.tool_prompt)
        self.assertNotIn("pick_and_place", self.ctx.tool_prompt)

    def test_high_level_retry_limit_promotes_fallback_only_while_empty(self):
        snapshot = self.with_carry()
        snapshot["carries"].clear()
        self.arm.holding = False
        snapshot["tools"] = [dict(arm="left", status="empty")]
        snapshot["failures"] = [dict(arm="left", count=2, reason="blocked", name="rim_pick")]
        self.snapshot()
        self.assertIn("safe python fallback", self.ctx.tool_prompt)
        self.assertNotIn("pick_and_place", self.ctx.tool_prompt)
        snapshot["tools"][0].update(status="manual_load")
        self.arm.holding = True
        self.snapshot()
        self.assertNotIn("inspect_object", self.ctx.tool_prompt)

    def test_tool_rules_exclude_arbitrary_text_and_nonfinite_data(self):
        snapshot = self.with_carry()
        snapshot["carries"].clear()
        item = dict(arm="left", status="miss", last_xyz=[.1, .2, float("inf")],
                    misses=1, blocked=0, label="forbidden")
        snapshot["tools"] = [item]
        self.assertNotIn("last miss", self.snapshot())
        self.assertNotIn("forbidden", self.ctx.tool_prompt)
        item.update(status="forbidden")
        self.assertNotIn("forbidden", self.snapshot())
        self.assertEqual(self.ctx.tool_prompt, "")

    def test_active_transfer_persists_across_archiving_and_worker_reset(self):
        snapshot = self.with_carry()
        manager = ContextManager(3200, 500)
        conversation = Conversation("rules")
        conversation.user("goal")
        for i in range(15):
            conversation.assistant("", [{"id": str(i), "function": {"name": "python", "arguments": "{}"}}])
            conversation.tool(str(i), "abcd" * 300)
        manager.robot.observe(15, self.session, CellResult("", None, restarted=True))
        messages = manager.for_prompt(conversation)
        self.assertGreater(manager.forgotten, 0)
        self.assertLessEqual(manager.stats["estimated"], manager.budget.input_limit)
        prompt = messages[-1]["content"]
        for field in ("left active rim grasp (holding)", "source=#7 target=#9", "place_object('left')",
                      "planned bottom=(0.1000,0.0500,0.8300)", "offset=(0.0300,-0.0200,0.0400)",
                      "angles=(75.0000,30.0000,-90.0000)", "variables lost"):
            self.assertIn(field, prompt)
        snapshot["carries"].clear()
        self.assertEqual(manager.robot.render(), prompt)
        manager.robot.observe(16, self.session)
        self.assertNotIn("active rim grasp", manager.robot.render())
        self.assertNotIn("place_object", manager.robot.render())

    def test_uncertain_load_missing_goal_and_recovery(self):
        snapshot = self.with_carry(goal=None, target=None)
        output = self.snapshot()
        self.assertIn("place_object('left', destination_id)", output)
        self.assertNotIn("release_here", output)
        for status, holding in (("interrupted", True), ("uncertain", None), ("holding", False)):
            snapshot["carries"][0]["status"] = status
            self.arm.holding = holding
            prompt = self.snapshot()
            self.assertIn("observe_scene", prompt)
            self.assertIn("verify_grasp", prompt)
            self.assertIn("recover('left', action='release_here', confirm=True)", prompt)
            self.assertNotIn("grasp (holding)", prompt)

    def test_repeated_failure_never_requests_inspect_object_with_loaded_arm(self):
        snapshot = self.with_carry()
        failure = dict(name="place", arm="left", count=2, reason="placement")
        snapshot["failures"].append(failure)
        prompt = self.snapshot()
        self.assertIn("place_object failure x2 (placement)", prompt)
        self.assertIn("measure_object on the support", prompt)
        self.assertNotIn("inspect_object", prompt)
        snapshot["carries"].clear()
        self.arm.holding = False
        failure.update(name="pick_and_place", reason="view_disagreement")
        self.assertIn("inspect_object", self.snapshot())
        failure["count"] = 1
        self.assertNotIn("inspect_object", self.snapshot())

    def test_partial_release_invalidates_old_offset_in_live_snapshot(self):
        from rua_harness.xpl.grasp_state import Carry, GraspStateManager

        manager = GraspStateManager()
        manager.carries["left"] = Carry(offset=(.031, -.02, .04), goal=(.1, .05, .83),
                                        height=.91, retreat=.05, angles=(75., 30., -90.),
                                        source=7, target=9)
        self.session.manipulation = SimpleNamespace(context_state=manager.snapshot)
        self.arm.holding = True
        self.assertIn("place_object('left')", self.snapshot())
        manager.carries["left"].opening = True
        output = self.snapshot()
        self.assertIn("release uncertain", output)
        self.assertNotIn("0.0310", output)
        self.assertNotIn("place_object", output)
        self.assertIn("recover('left', action='release_here', confirm=True)", output)

    def test_carry_projection_filters_metadata_and_invalid_measurements(self):
        snapshot = self.with_carry(goal=(.1, float("nan"), 0.), source="forbidden", label="forbidden")
        snapshot["failures"].append(dict(arm="left", name="place", count=2, reason="forbidden"))
        prompt = self.snapshot()
        self.assertNotIn("forbidden", prompt)
        self.assertNotIn("nan", prompt)
        self.assertIn("place_object('left', destination_id)", prompt)
        self.session.private_terminal_feedback = True
        self.session.manipulation.context_state.reset_mock()
        self.assertEqual(self.snapshot(), "")
        self.session.manipulation.context_state.assert_not_called()

    def test_combined_transfer_and_deliberate_release_feedback(self):
        for name, public in (("pick_and_place", "pick_and_place"), ("release_here", "recover")):
            self.dispatch.return_value = dict(status="released_unverified", arm="left")
            self.tracked(name, ("left",), {})
            self.assertIn(f"left {public} released_unverified", self.snapshot())
            self.assertIn("verify_placement", self.ctx.render())
        self.turn = 9
        output = self.snapshot(CellResult("", None, calls=[dict(name="pick_and_place", error="Blocked: details")]))
        self.assertIn("pick_and_place Blocked", output)
        self.assertNotIn("details", output)
        self.assertNotIn("released_unverified", output)

    def test_public_tool_names_in_live_feedback(self):
        snapshot = self.with_carry()
        snapshot["tools"] = [dict(arm="left", status="holding")]
        self.dispatch.return_value = dict(status="holding", arm="left")
        self.tracked("pick_object", ("left",), {})
        output = self.snapshot(CellResult("", None, calls=[
            dict(name="side_view", error="Blocked: details"),
            dict(name="place", error="NotExecuted: details"),
        ]))
        self.assertIn("left pick_object holding", output)
        self.assertIn("inspect_object Blocked", output)
        self.assertIn("place_object NotExecuted", output)
        self.assertNotIn("robot.", output + self.ctx.tool_prompt)
        self.assertNotIn("side_view", output)

    def test_public_state_and_uncertainty(self):
        self.assertEqual(self.ctx.render(), "")
        output = self.snapshot()
        self.assertIn("turn 1, step 5/800", output)
        self.assertIn("world m, deg", output)
        self.assertIn("grasp=(-0.1256,0.0000,0.8200)", output)
        self.assertIn("holding estimate=None", output)
        self.assertIn("object_id=7 center=(0.1000,-0.2000,0.7987)", output)
        self.assertIn("top=0.8231 views=2", output)
        self.assertNotIn("success", output)
        self.assertNotIn("forbidden", output)
        self.arm.holding = True
        self.thing.views = ["head"]
        self.host.snap.pictures_behind = 1
        self.assertEqual(output, self.ctx.render())  # immutable projection
        self.assertIn("holding estimate=True", self.snapshot())
        self.assertIn("views=1 uncertain", self.ctx.render())
        self.assertIn("lag by 1", self.ctx.render())

    def test_stale_objects_and_unavailable_state(self):
        self.host.snap.seq += 1
        self.assertIn("stale", self.snapshot())
        self.assertNotIn("0.7987", self.ctx.render())
        self.thing.seq += 1
        self.thing.masks["head"] = SimpleNamespace(seq=12)
        self.assertNotIn("0.7987", self.snapshot())
        self.thing.masks.clear()
        self.assertIn("0.7987", self.snapshot())
        self.host.snap.step += 1
        self.assertNotIn("0.7987", self.snapshot())
        self.session.host = None
        self.assertEqual(self.snapshot(), "")

    def test_failed_remeasurement_does_not_resurrect_cached_geometry(self):
        self.dispatch.return_value = Thing(7, "bowl", False)
        self.tracked("measure", (), {})
        self.assertNotIn("0.7987", self.snapshot())
        self.assertIn("object_id=7 not found", self.ctx.render())
        self.dispatch.return_value = self.thing
        self.tracked("measure", (), {})
        self.assertIn("0.7987", self.snapshot())

    def test_track_is_transparent_and_ignores_dry_runs(self):
        move = Move("left", False, True, (1, 2, 3), (0, 0, 0), (0, 0, 0), (0, 0, 0),
                    dry_run=True, dropped=True)
        self.dispatch.return_value = move
        self.assertIs(self.tracked("goto", ("left",), {}), move)
        self.dispatch.assert_called_once_with("goto", ("left",), {})
        self.assertNotIn("dropped", self.snapshot())
        move.dry_run = False
        self.tracked("goto", ("left",), {"dry_run": True})
        self.assertNotIn("dropped", self.snapshot())
        self.tracked("goto", ("left",), {})
        self.assertIn("left dropped", self.snapshot())
        self.dispatch.side_effect = CallFailed("Blocked", "details")
        with self.assertRaises(CallFailed):
            self.tracked("goto", ("left",), {})

    def test_closing_readings_expire_and_do_not_imply_success(self):
        self.dispatch.return_value = Grip("right", 0.99, 0.088, False, goal=1)
        self.tracked("gripper", (), {})
        self.assertNotIn("miss", self.snapshot())
        self.dispatch.return_value = Grip("right", 0.0, 0.0, False, goal=0)
        for self.turn in range(1, 5):
            self.tracked("gripper", (), {})
        self.assertIn("turn 4 right fully closed, possible miss x4", self.snapshot())
        self.dispatch.return_value = Grip("right", 0.98, 0.087, None, goal=0)
        self.tracked("gripper", (), {})
        self.assertIn("right close obstructed", self.snapshot())
        self.turn = 11
        self.assertNotIn("Recent feedback", self.snapshot())

    def test_transfer_is_feedback_only(self):
        self.dispatch.return_value = {"status": "released_unverified", "arm": "left", "target": (0, 0, 0)}
        self.tracked("place", (), {})
        self.assertIn("left place_object released_unverified", self.snapshot())
        self.assertNotIn("success", self.ctx.render())
        self.dispatch.return_value.update(source=7, target=2)
        self.tracked("place", (), {})
        self.assertIn("#7->#2 released_unverified", self.snapshot())

    def test_nonfinite_readings_and_event_limit(self):
        self.arm.gripper = float("nan")
        self.thing.center_xyz = (float("inf"), 0, 0)
        calls = [{"name": name, "error": "NotExecuted: details"}
                 for name in ("goto", "home", "find", "gripper")]
        output = self.snapshot(CellResult("", None, calls=calls))
        self.assertNotIn("left grasp", output)
        self.assertNotIn("center=", output)
        self.assertNotIn("goto", output)
        self.assertEqual(output.count("NotExecuted"), 3)

    def test_untrusted_text_and_raw_error_are_excluded(self):
        self.thing.label = "arbitrary text"
        self.thing.warning = "arbitrary text"
        calls = [{"name": "goto", "error": "NotExecuted: arbitrary text"}]
        output = self.snapshot(CellResult("arbitrary text", "arbitrary text", calls=calls, restarted=True))
        self.assertIn("python motion NotExecuted", output)
        self.assertIn("variables lost", output)
        self.assertNotIn("arbitrary text", output)

    def test_private_or_stopped_episodes_do_not_read_host(self):
        self.host._state = Mock(side_effect=AssertionError("unexpected state read"))
        self.assertEqual(self.snapshot(CellResult("", None, stopped=True)), "")
        self.session.private_terminal_feedback = True
        self.assertEqual(self.snapshot(), "")
        self.session.private_terminal_feedback = False
        self.session.bench = "robolab"
        self.assertEqual(self.snapshot(), "")


if __name__ == "__main__":
    unittest.main()
