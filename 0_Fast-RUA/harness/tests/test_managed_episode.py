"""Two synthetic turns through the real Python worker. No simulator or model process."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from rua_harness.kernel.host import CallFailed
from rua_harness.runtime.episode import Episode, Settings
from rua_harness.runtime.llm import Reply
from rua_harness.xpl.bridge import Bridge
from rua_harness.xpl.policy_input import policy_observation
from rua_harness.xpl.session import RoboDojoSession


class EpisodeTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        state = {f"{arm}_ee_pose": [0., 0., 1., 1., 0., 0., 0.] for arm in ("left", "right")}
        self.bridge = Bridge()
        self.bridge.offer_obs(policy_observation({
            "state": state, "instruction": "unwanted-short-instruction",
            "extra_info": {"detailed_instruction": "Observe the work surface."},
            "vision": {"cam_head": {"color": np.zeros((480, 640, 3), np.uint8)}},
            "additional_info": {"rua_harness": {"task_name": "unwanted-label"}},
        }, step=0))
        settings = Settings(managed_context=True, ladder=False, api_key_file="", max_turns=3)
        self.ep = Episode(RoboDojoSession(self.bridge, {}), settings, Path(root.name))

    def scripted(self, replies):
        """Run synthetic decisions with the real worker and no simulator actions."""
        prompts = []
        self.ep.s.max_turns = len(replies)
        gripper = Mock(return_value=None)

        def ask(messages, tools, **kwargs):
            self.ep.session.host._gripper = gripper
            commands = replies[len(prompts)]
            prompts.append(messages)
            calls = [dict(id="test", function=dict(name=name, arguments=args)) for name, args in commands]
            return Reply("", calls, "tool_calls", {"prompt": 1900})

        with (patch("rua_harness.runtime.episode.Gateway") as gateway,
              patch.object(Settings, "api_key", return_value="local"),
              patch.object(self.bridge, "act", side_effect=AssertionError("must not move")) as act,
              patch.object(self.bridge, "wait_verdict", return_value={"step": 0, "success": False})):
            gateway.return_value.ask.side_effect = ask
            gateway.return_value.lost_s = 0.
            gateway.return_value.settings.return_value = {}
            self.ep.run()
        act.assert_not_called()
        self.assertFalse(self.ep.errors, self.ep.errors)
        self.assertEqual(len(prompts), len(replies))
        return prompts, gripper

    def _end_from_parking(self, status, *, stalled=False):
        from dataclasses import replace
        from math import radians
        from rua_harness.motion.chain import arm_chain
        from rua_harness.state import ArmReading

        _, obs = self.bridge.latest()
        # The generic test fixture puts both hands at the same point. Here
        # use the two distinct X5 flanges at zero joints, facing along +Y.
        for arm in ("left", "right"):
            flange = arm_chain(arm).flange(np.zeros(6))
            half = np.arctan2(flange[1, 0], flange[0, 0]) / 2
            obs["state"][arm + "_ee_pose"] = [*flange[:3, 3], np.cos(half), 0., 0., np.sin(half)]
        obs["instruction"] = "Fully open both grippers and return both arms to their initial poses."
        self.ep.s.max_turns = 2 if stalled else 1
        steps = []

        def reading(arm, q):
            return ArmReading(np.array(q), arm_chain(arm).flange(q), 1.)

        def ask(messages, tools, **kwargs):
            host = self.ep.session.host
            parked = {arm: reading(arm, [radians(yaw), 0., .4, 0., 0., 0.])
                      for arm, yaw in (("left", 35), ("right", -35))}
            host.driver.command = {a: hand.joints.copy() for a, hand in parked.items()}
            host.snap = host.driver.now = replace(host.snap, seq=2, step=1, arms=parked)

            def advance(command):
                steps.append(command)
                arms = {a: reading(a, command[a + "_arm_joint_state"]) for a in parked}
                host.snap = replace(host.snap, seq=host.snap.seq + 1, step=host.snap.step + 1, arms=arms)
                return host.snap

            host.act = advance
            function = (dict(name="finish", arguments={"status": status, "summary": "Reviewed."})
                        if status else dict(name="observe_scene", arguments={}))
            return Reply("", [{"function": function}], "tool_calls", {})

        from unittest.mock import PropertyMock
        with (patch("rua_harness.runtime.managed_actions.ManagedActions.stalled",
                    new_callable=PropertyMock, side_effect=[False, stalled]),
              patch("rua_harness.runtime.episode.Gateway") as gateway,
              patch.object(Settings, "api_key", return_value="local"),
              patch.object(self.bridge, "wait_verdict", return_value={"success": False})):
            gateway.return_value.ask.side_effect = ask
            gateway.return_value.lost_s = 0.
            gateway.return_value.settings.return_value = {}
            self.ep.run()
        self.assertFalse(self.ep.errors, self.ep.errors)
        result = json.loads((self.ep.rec.dir / "result.json").read_text())
        self.assertFalse(result["success"])
        fallback = "no_progress" if stalled else "turn_limit"
        self.assertEqual(result["end"], "finish" if status else fallback)
        if stalled:
            self.assertEqual(result["finish"]["status"], "keep_partial")
        posture = result["final_posture"]
        self.assertEqual(posture["trigger"], status or fallback)
        self.assertEqual(posture["status"], "posture_verified", posture)
        self.assertEqual(posture["returned"], ["left", "right"])
        self.assertTrue(steps)
        events = [json.loads(line)["kind"] for line in (self.ep.rec.dir / "events.jsonl").read_text().splitlines()]
        self.assertEqual(events.count("final_posture"), 1)
        if status:
            self.assertLess(events.index("final_posture"), events.index("finish"))

    def test_complete_returns_both_parked_arms_before_finishing(self):
        self._end_from_parking("complete")

    def test_stuck_does_not_skip_requested_posture(self):
        self._end_from_parking("stuck")

    def test_return_when_decision_budget_runs_out(self):
        self._end_from_parking(None)

    def test_empty_arms_return_on_semantic_stall_before_turn_limit(self):
        self._end_from_parking(None, stalled=True)

    def test_complete_rejection_allows_recovery_and_a_deliberate_stop(self):
        _, obs = self.bridge.latest()
        obs["instruction"] = "Fully open both grippers and return both arms home."
        with patch("rua_harness.runtime.completion.CompletionManager._hands",
                   side_effect=CallFailed("NotExecuted", "Uncertain grip.")):
            prompts, gripper = self.scripted([
                [("finish", {"status": "complete", "summary": "Reviewed."})],
                [("finish", {"status": "keep_partial", "summary": "Hold position."})],
            ])
        self.assertIn("Uncertain grip.", json.dumps(prompts[1]))
        self.assertEqual(self.ep.finish["status"], "keep_partial")
        self.assertEqual(self.ep.actions.completion.last["status"], "blocked")
        gripper.assert_not_called()

    def test_explicit_hold_finish_never_moves_or_returns(self):
        _, obs = self.bridge.latest()
        obs["instruction"] = ("Finish with the target still held. "
                              "Returning both arms to their initial poses is not required.")
        with patch("rua_harness.runtime.completion.return_arm_home") as home:
            _, gripper = self.scripted([[("finish", {"status": "complete", "summary": "Lift checked."})]])
        gripper.assert_not_called()
        home.assert_not_called()
        self.assertEqual(self.ep.actions.completion.last["status"], "preserved")
        self.assertEqual(self.ep.robot_calls, {})

    def test_unknown_open_requires_an_explicit_new_decision(self):
        prompts, gripper = self.scripted([
            [("robot", {"action": "open"})],
            [("recover", {"action": "open"})],
            [("recover", {"action": "open", "arm": "right"})],
            [("finish", {"status": "keep_partial", "summary": "Test complete."})],
        ])
        gripper.assert_called_once_with("right", "open")
        for turn in (1, 2):
            self.assertIn("If intended, use <function=recover>", prompts[turn][0]["content"])
            self.assertIn("Missing arm (left or right)", prompts[turn][0]["content"])
            self.assertFalse(any(m.get("tool_calls") for m in prompts[turn]))
        self.assertNotIn("Missing arm", prompts[3][0]["content"])
        self.assertEqual(self.ep.end, "finish")
        raw = json.loads((self.ep.rec.dir / "transcript.json").read_text())
        self.assertEqual(raw[2]["tool_calls"][0]["function"]["name"], "robot")
        events = [json.loads(line) for line in (self.ep.rec.dir / "events.jsonl").read_text().splitlines()]
        offered = [e["available_tools"] for e in events if e["kind"] == "context"]
        self.assertEqual([e["replies_left"] for e in events if e["kind"] == "context"], [4, 3, 2, 1])
        self.assertIn("replies left, including this one: 1", prompts[-1][-1]["content"])
        self.assertEqual(len(offered), len(prompts))
        self.assertTrue(all(len(names) == 12 and "recover" in names and "robot" not in names
                            and "place_object" not in names for names in offered))

    def test_invalid_batches_and_finish_never_execute(self):
        prompts, gripper = self.scripted([
            [("recover", {"action": "open", "arm": "right"}), ("python", {"code": "robot.look()"})],
            [("finish", {"status": "stuck"})],
            [("measure_object", "invalid")],
            [("measure_object", {"object_id": []})],
            [("scan_scene", [])],
            [("finish", {"status": "keep_partial", "summary": "Stopped."})],
        ])
        gripper.assert_not_called()
        self.assertEqual(self.ep.robot_calls, {})
        self.assertEqual(self.ep.cells, 0)
        self.assertIn("exactly one listed tool", prompts[1][0]["content"])
        self.assertIn("Missing summary", prompts[2][0]["content"])
        self.assertIn("Invalid object_id", prompts[4][0]["content"])
        self.assertEqual(self.ep.finish["status"], "keep_partial")
        self.assertFalse(self.ep.actions.loop.measure_paused)

    def test_motion_does_not_survive_a_python_cell_or_a_method_alias(self):
        prompts, gripper = self.scripted([
            [("python", {"code": "saved = robot.gripper; saved('left', 'open')", "motion": "contact"})],
            [("python", {"code": "saved('right', 'open')"})],
            [("python", {"code": "robot.home('left')", "motion": "free_space"})],
            [("python", {"code": "robot.gripper('right','close')", "motion": "transfer"})],
            [("finish", {"status": "stuck", "summary": "Stopped."})],
        ])
        gripper.assert_called_once_with("left", "open")
        self.assertIn("gripper was refused", json.dumps(prompts[2]))
        self.assertIn("Use recover with arm", json.dumps(prompts[3]))
        self.assertIn("Invalid motion", prompts[4][0]["content"])
        self.assertEqual(self.ep.cells, 3)
        self.assertIsNone(self.ep.actions.motion)

    def test_complete_turn_and_reset(self):
        calls = []
        def ask(messages, *args, **kwargs):
            calls.append(messages)
            fn = ({"name": "python", "arguments": {"code":
                   "print(robot.task); print(robot.state()); robot.look(); help(robot.rim_pick); help(robot.pick_and_place); print(robot)"}}
                  if len(calls) == 1 else {"name": "finish", "arguments": {"status": "keep_partial", "summary": "Synthetic stop."}})
            return Reply("", [{"function": fn}], "tool_calls", {"prompt": 1900})
        with patch("rua_harness.runtime.episode.Gateway") as gateway, patch.object(Settings, "api_key", return_value="local"):
            gateway.return_value.ask.side_effect = ask
            gateway.return_value.lost_s = 0.
            gateway.return_value.settings.return_value = {}
            with patch.object(self.bridge, "wait_verdict", return_value={"step": 0, "success": False}):
                self.ep.run()
        self.assertFalse(self.ep.errors, self.ep.errors)
        self.assertEqual(self.ep.end, "finish")
        self.assertEqual(len(calls), 2)
        prompt = json.dumps(calls[1])
        self.assertNotIn("unwanted", prompt)
        self.assertIn("Observe the work surface.", prompt)
        self.assertIn("Robot state after turn 1", prompt)
        self.assertIn("Observe and lift", prompt)
        self.assertIn("Transfer one compact object", prompt)
        self.assertIn("robot: pick_and_place, rim_pick, place", prompt)
        self.assertIn("call pick_and_place.", prompt)
        self.assertIn("numeric ID of its stationary support as destination_id", prompt)
        self.assertNotIn("of None", prompt)
        self.assertNotIn("Traceback", prompt)
        saved = json.loads((self.ep.rec.dir / "transcript.json").read_text())
        self.assertNotIn("Robot state after turn", json.dumps(saved))
        self.assertEqual(saved[1]["content"][-1]["type"], "picture")

    def test_live_carry_survives_low_level_tool_through_real_worker(self):
        from rua_harness.xpl.grasp_state import Carry
        calls = []
        def ask(messages, *args, **kwargs):
            calls.append(messages)
            if len(calls) == 1:
                session = self.ep.session
                session.host.driver.grip_goal["right"] = 0.
                session.host.snap.arms["right"].gripper = .2
                session.manipulation.carries["right"] = Carry(
                    (.03, -.04, .025), (.05, .08, .83), .96, .07, (78., 20., 90.), 7, 9)
                fn = {"name": "python", "arguments": {"motion": "free_space", "code": "robot.goto('right', (.05, .08, .83))"}}
            else:
                fn = {"name": "finish", "arguments": {"status": "keep_partial", "summary": "Synthetic stop."}}
            return Reply("", [{"function": fn}], "tool_calls", {"prompt": 1900})
        with (patch("rua_harness.runtime.episode.Gateway") as gateway,
              patch.object(Settings, "api_key", return_value="local"),
              patch.object(self.bridge, "act", side_effect=AssertionError("must not move")) as act,
              patch.object(self.bridge, "wait_verdict", return_value={"step": 0, "success": False})):
            gateway.return_value.ask.side_effect = ask
            gateway.return_value.lost_s = 0.
            gateway.return_value.settings.return_value = {}
            self.ep.run()
        act.assert_not_called()
        self.assertFalse(self.ep.errors, self.ep.errors)
        self.assertEqual(len(calls), 2)
        self.assertIn("goto was refused", json.dumps(calls[-1]))
        snapshot = calls[-1][-1]["content"]
        self.assertIn("right active rim grasp (holding)", snapshot)
        self.assertIn("place_object('right')", snapshot)
        self.assertIn("offset=(0.0300,-0.0400,0.0250)", snapshot)

    def test_rejects_task_recipes(self):
        self.ep.s.skills = True
        with self.assertRaisesRegex(ValueError, "task notes"):
            self.ep._setup()
        self.ep.rec.close()

    def test_scan_scene_shared_by_python_and_function_calls(self):
        from rua_harness.robot.proxy import Robot as BaselineRobot
        from rua_harness.robot.results import Mask, Thing

        self.assertFalse(hasattr(BaselineRobot, "scan_scene"))
        self.assertNotIn("scan_scene", [t["function"]["name"] for t in self.ep.session.tools()])
        calls, searches, things = [], [], []

        def find(cam, text, **kwargs):
            searches.append((cam, text))
            pixels = np.zeros((480, 640), dtype=bool)
            pixels[100:140, 200:240] = True
            return [Mask(3, cam, text, .95, pixels, (200, 100, 239, 139), (219.5, 119.5), 1600,
                         seq=self.ep.session.host.snap.seq)]

        def measure(mask, **kwargs):
            snap = self.ep.session.host.snap
            part = Thing(17, "part", True, (.13, -.2, .81), .855, (.05, .04, .09),
                         seq=snap.seq, step=snap.step, views=["head"], masks={"head": mask})
            things[:] = [part]
            return part

        def ask(messages, tools, **kwargs):
            calls.append((messages, [s["function"]["name"] for s in tools]))
            if len(calls) == 1:
                fn = dict(name="python", arguments={"code": "print(robot.scan_scene('part')['visible_ids'])"})
            elif len(calls) == 2:
                fn = dict(name="scan_scene", arguments={})
            else:
                fn = dict(name="finish", arguments={"status": "keep_partial", "summary": "Synthetic stop."})
            return Reply("", [{"function": fn}], "tool_calls", {"prompt": 2100})

        with (patch("rua_harness.runtime.episode.Gateway") as gateway,
              patch.object(Settings, "api_key", return_value="local"),
              patch.object(self.ep.session, "_scene") as scene,
              patch("rua_harness.xpl.scene_scan.clear_view", return_value={"moved_arms": [], "skipped_arms": {}}),
              patch.object(self.bridge, "act", side_effect=AssertionError("must not move")) as act,
              patch.object(self.bridge, "wait_verdict", return_value={"step": 0, "success": False})):
            scene.return_value.find.side_effect = find
            scene.return_value.measure.side_effect = measure
            scene.return_value.things.return_value = things
            gateway.return_value.ask.side_effect = ask
            gateway.return_value.lost_s = 0.
            gateway.return_value.settings.return_value = {}
            self.ep.run()
        act.assert_not_called()
        self.assertFalse(self.ep.errors, self.ep.errors)
        self.assertEqual(self.ep.end, "finish")
        self.assertEqual(searches, [("head", "part"), ("head", "part")])
        self.assertIn("scan_scene", calls[1][1])
        for messages, _ in calls[1:]:
            # Check the latest turn only. The initial head photo is always pinned.
            last = max(i for i, m in enumerate(messages) if m["role"] == "tool")
            self.assertIn("object_id=17", messages[-1]["content"])
            pictures = [p for m in messages[last + 1:] if isinstance(m["content"], list) for p in m["content"]]
            self.assertTrue(any(p["type"] == "image_url" for p in pictures))
            self.assertTrue(any("look: head" in p.get("text", "") for p in pictures))
        python_output = next(m["content"] for m in calls[1][0] if m["role"] == "tool")
        self.assertIn("[17]", python_output)
        result = json.loads(next(m["content"] for m in reversed(calls[2][0]) if m["role"] == "tool"))
        self.assertEqual(result["visible_ids"], [17])
        self.assertEqual([obj["object_id"] for obj in result["objects"]], [17])

    def test_empty_close_loop_in_worker_updates_system_and_stops_before_driver(self):
        from types import SimpleNamespace
        calls = []
        driver_calls = []

        def ask(messages, *args, **kwargs):
            calls.append(messages)
            if len(calls) == 1:
                host = self.ep.session.host
                def close(arm, opening):
                    driver_calls.append(arm)
                    return SimpleNamespace(holding=False)
                host._gripper = close
                fn = {"name": "python", "arguments": {
                    "motion": "contact", "code": "for _ in range(3): robot.gripper('right', 'close')"}}
            else:
                fn = {"name": "finish", "arguments": {"status": "keep_partial", "summary": "Synthetic stop."}}
            return Reply("", [{"function": fn}], "tool_calls", {"prompt": 1900})

        with (patch("rua_harness.runtime.episode.Gateway") as gateway,
              patch.object(Settings, "api_key", return_value="local"),
              patch.object(self.bridge, "wait_verdict", return_value={"step": 0, "success": False})):
            gateway.return_value.ask.side_effect = ask
            gateway.return_value.lost_s = 0.
            gateway.return_value.settings.return_value = {}
            self.ep.run()
        self.assertFalse(self.ep.errors, self.ep.errors)
        self.assertEqual(driver_calls, ["right", "right"])
        self.assertIn("right (empty)", calls[0][0]["content"])
        self.assertIn("right (restricted)", calls[1][0]["content"])
        self.assertIn("left (empty)", calls[1][0]["content"])
        self.assertIn("two empty closes", json.dumps(calls[1]))

    def test_object_functions_and_recovery_after_wrong_parameters(self):
        calls = []
        self.ep.s.max_turns = 6
        operations = [
            ("python", {"code": "robot.goto('left', (0,0,1), grip='rim')"}),
            ("python", {"code": "robot.goto('left', (0,0,1), grip='auto')"}),
            ("python", {"code": "print('must never execute')"}),
            ("observe_scene", {}),
            ("verify_grasp", {"arm": "left"}),
            ("finish", {"status": "keep_partial", "summary": "Synthetic stop."}),
        ]
        def ask(messages, tools, **kwargs):
            name, arguments = operations[len(calls)]
            calls.append((messages, {s["function"]["name"] for s in tools}))
            return Reply("", [{"function": dict(name=name, arguments=arguments)}], "tool_calls", {"prompt": 1800})
        with (patch("rua_harness.runtime.episode.Gateway") as gateway,
              patch.object(Settings, "api_key", return_value="local"),
              patch.object(self.bridge, "act", side_effect=AssertionError("must not move")) as act,
              patch.object(self.bridge, "wait_verdict", return_value={"step": 0, "success": False})):
            gateway.return_value.ask.side_effect = ask
            gateway.return_value.lost_s = 0.
            gateway.return_value.settings.return_value = {}
            self.ep.run()
        act.assert_not_called()
        self.assertFalse(self.ep.errors, self.ep.errors)
        self.assertEqual(self.ep.cells, 2)
        self.assertEqual(self.ep.robot_calls["look"], 3)
        self.assertIn("pick_object", calls[0][1])
        self.assertIn("pick_and_place", calls[0][1])
        self.assertIn("grasp_mode", calls[1][0][0]["content"])
        self.assertNotIn("python", calls[2][1])
        self.assertIn("Repeated decision paused", json.dumps(calls[3][0]))
        self.assertIn("views_attached", json.dumps(calls[4][0]))
        self.assertIn("holding_estimate", json.dumps(calls[5][0]))

    def test_generic_wrapper_can_search_but_cannot_move(self):
        from rua_harness.robot.results import Thing
        calls = []
        def ask(messages, tools, **kwargs):
            calls.append(messages)
            if len(calls) == 1:
                host = self.ep.session.host
                part = Thing(17, "part", True, (.13, -.2, .81), .855, (.05, .04, .09),
                             seq=host.snap.seq, step=host.snap.step)
                host._find = lambda cam, text: [object()]
                host._measure = lambda mask: part
                fn = dict(name="function", arguments={"text": "part"})
            elif len(calls) == 2:
                fn = dict(name="functions", arguments={"arm":"left", "source_id":17})
            else:
                fn = dict(name="finish", arguments={"status": "keep_partial", "summary": "Synthetic stop."})
            return Reply("", [{"function":fn}], "tool_calls", {"prompt": 2100})
        with (patch("rua_harness.runtime.episode.Gateway") as gateway,
              patch.object(Settings, "api_key", return_value="local"),
              patch.object(self.bridge, "act", side_effect=AssertionError("must not move")) as act,
              patch.object(self.bridge, "wait_verdict", return_value={"step":0, "success":False})):
            gateway.return_value.ask.side_effect = ask
            gateway.return_value.lost_s = 0.
            gateway.return_value.settings.return_value = {}
            self.ep.run()
        act.assert_not_called()
        self.assertFalse(self.ep.errors, self.ep.errors)
        self.assertEqual(self.ep.robot_calls["find"], 1)
        self.assertEqual(self.ep.robot_calls["measure"], 1)
        self.assertNotIn("pick_object", self.ep.robot_calls)
        result = next(x for x in calls[1] if x["role"] == "tool")
        self.assertEqual(json.loads(result["content"])["objects"][0]["object_id"], 17)
        self.assertNotIn("functions", [c["function"]["name"] for m in calls[2] for c in m.get("tool_calls", [])])
        self.assertIn("If intended, use <function=pick_object>", calls[2][0]["content"])
        self.assertIn("<function=find_objects>", calls[0][0]["content"])
