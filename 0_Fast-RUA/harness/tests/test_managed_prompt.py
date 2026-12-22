"""Managed RGB policy instructions, tested without a robot or a model."""

import re
from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from rua_harness.runtime import card
from rua_harness.runtime.context_manager import ContextManager
from rua_harness.runtime.context_manager.world_state import RobotContext
from rua_harness.runtime.conversation import Conversation
from rua_harness.runtime.episode import TOOLS
from rua_harness.runtime.managed_actions import ManagedActions
from rua_harness.state import parse_obs
from rua_harness.xpl.object_tools import ObjectTools
from rua_harness.xpl.session import RoboDojoSession


class ManagedPromptTests(unittest.TestCase):
    def test_paused_transfer_example_and_priority_return_only_after_progress(self):
        session = SimpleNamespace(manipulation=SimpleNamespace(carries={}), host=SimpleNamespace(_things=list))
        actions = ManagedActions(session, None, {}, None)
        context = ContextManager()
        context.robot.tool_prompt = "- left (empty) Prefer pick_and_place for transfers."
        c = Conversation(card.system_prompt("managed"))
        c.user("Move a part.")
        for _ in range(2):
            actions.loop.record("pick_and_place", {"source_id": 1}, "failed")
        active = actions.tools(TOOLS)
        system = context.for_prompt(c, active, paused=actions.paused)[0]["content"]
        self.assertNotIn("pick_and_place", system)
        self.assertNotIn("Prefer pick_and_place", system)
        self.assertIn("<function=pick_object>", system)
        self.assertIn("This turn choose only from " + ", ".join(t["function"]["name"] for t in active), system)
        self.assertIn("<function=pick_and_place>", c.messages[0]["content"])
        actions.loop.record("inspect_object", {}, None, progress=True)
        resumed = context.for_prompt(c, actions.tools(TOOLS), paused=actions.paused)[0]["content"]
        self.assertIn("<function=pick_and_place>", resumed)
        self.assertIn("Prefer pick_and_place", resumed)
        self.assertNotIn("motion", TOOLS[0]["function"]["parameters"]["properties"])

    def test_system_tracks_actual_grip_and_does_not_expose_unavailable_tools(self):
        carries = {}
        session = SimpleNamespace(manipulation=SimpleNamespace(carries=carries), host=SimpleNamespace(_things=list))
        actions = ManagedActions(session, None, {}, None)
        ctx = ContextManager()
        c = Conversation(card.system_prompt("managed"))
        c.user("Move a part.")
        original = deepcopy(c.messages)
        with patch.dict("os.environ", RUA_ANYPLACE_ENABLED="0"):
            for status in ("empty", "uncertain", "holding", "empty"):
                with self.subTest(status=status):
                    carries.clear()
                    if status != "empty":
                        carries["left"] = SimpleNamespace(status=status)
                    tools, messages = ctx.for_decision(c, actions, TOOLS)
                    names = {t["function"]["name"] for t in tools}
                    text = messages[0]["content"]
                    self.assertEqual("place_object" in text, status == "holding")
                    self.assertEqual("place_object" in names, status == "holding")
                    self.assertNotIn("align_and_insert", text)
                    self.assertNotIn("contact_move", text)
                    self.assertNotIn("needs_correction", text)
                    self.assertNotIn("<!--", text)
                    # Checking a hang is allowed even when executing one isn't.
                    self.assertNotRegex(text, r"\bhang\b")
                    self.assertIn("Prefer structured tools", text)
                    self.assertIn("motion='articulation'", text)
        with patch.dict("os.environ", RUA_ANYPLACE_ENABLED="1"):
            self.assertIn("Use hang", ctx.for_decision(c, actions, TOOLS)[1][0]["content"])
        self.assertEqual(c.messages, original)

    def test_restricted_finish_and_recovery_hints_follow_schema(self):
        ctx = ContextManager()
        c = Conversation(card.system_prompt("managed"))
        c.user("One object remains.")
        ctx.robot.tool_prompt = "- left (empty) Prefer pick_and_place. Check the scene."
        tools = [t for t in TOOLS if t["function"]["name"] == "finish"]
        message = ctx.for_prompt(c, tools, recovery="Use scan_scene. Check for missed objects. "
                                 "Call finish with status=complete.")[0]["content"]
        self.assertIn("- left (empty) Check the scene.", message)
        self.assertIn("Check for missed objects.", message)
        self.assertIn("failure status", message)
        for excluded in ("pick_and_place", "scan_scene", "status=complete", "python",
                         "robot.goto", "motion=", "## Independent examples", "<tool_call>", "<!--"):
            self.assertNotIn(excluded, message)

    def test_examples_are_complete_and_accepted_by_object_tools(self):
        prompt = card.system_prompt("managed")
        calls = re.findall(r"<tool_call>\n(.*?)\n</tool_call>", prompt, re.S)
        self.assertEqual(len(calls), prompt.count("<tool_call>"))
        self.assertEqual(len(calls), prompt.count("</tool_call>"))
        self.assertEqual(len(calls), prompt.count("<function="))
        self.assertEqual(len(calls), len(prompt.split("\n### ")) - 1)
        examples = {}
        for call in calls:
            with self.subTest(call=call):
                fn = re.fullmatch(r"<function=(\w+)>\n(.*)</function>", call, re.S)
                self.assertIsNotNone(fn)
                name, body = fn.groups()
                fields = re.compile(r"<parameter=(\w+)>\n([^<>\n]+)\n</parameter>\n")
                self.assertEqual(fields.sub("", body), "")
                pairs = fields.findall(body)
                self.assertEqual(len(pairs), len(dict(pairs)))
                args = dict(pairs)
                self.assertIn(name, ObjectTools.matching_names(args))
                examples[name] = args
        self.assertTrue({"find_objects", "pick_and_place", "pick_object", "verify_grasp",
                         "place_object", "recover"} <= examples.keys())
        for name in ("pick_and_place", "pick_object"):
            self.assertEqual(examples[name]["arm"], "auto")
        self.assertEqual(examples["verify_grasp"]["arm"], examples["place_object"]["arm"])
        self.assertEqual({examples[n]["arm"] for n in ("place_object", "recover")}, {"left", "right"})

    def test_arm_choice_matches_managed_tool_signatures(self):
        prompt = " ".join(card.system_prompt("managed").split())
        self.assertIn("Prefer arm=auto", prompt)
        self.assertIn("Use the actual left or right arm for required arm fields", prompt)
        for name, args in (("inspect_object", {"object_id": 1}),
                           ("pick_object", {"source_id": 1}),
                           ("pick_and_place", {"source_id": 1, "destination_id": 2}),
                           ("verify_grasp", {}), ("place_object", {}), ("recover", {"action": "inspect"})):
            with self.subTest(name=name):
                auto = name in ("inspect_object", "pick_object", "pick_and_place")
                self.assertEqual(name in ObjectTools.matching_names(args), auto)
                self.assertEqual(name in ObjectTools.matching_names(dict(args, arm="auto")), auto)
                for arm in ("left", "right"):
                    self.assertIn(name, ObjectTools.matching_names(dict(args, arm=arm)))

    def test_distinct_python_and_object_interfaces(self):
        prompt = " ".join(card.system_prompt("managed").split())
        session = SimpleNamespace(manipulation=SimpleNamespace(carries={}), host=SimpleNamespace(_things=list))
        actions = ManagedActions(session, None, {}, None)
        tools = {item["function"]["name"]: item["function"]["parameters"] for item in actions.tools(TOOLS)}
        for name in tools:
            self.assertRegex(prompt, rf"\b{name}\b")
        motions = tools["python"]["properties"]["motion"]["enum"]
        self.assertCountEqual(re.findall(r"motion='(\w+)'", prompt), motions)
        for field in tools["finish"]["required"]:
            self.assertIn(field, prompt)
        for phrase in ("grip is a keyword of robot.goto", "robot.gripper(arm, opening)", "alongside code",
                       "action=home", "action=open"):
            self.assertIn(phrase, prompt)
        for invalid in ("robot.grip(", "robot.home(", "<function=robot>", "<function=goto>"):
            self.assertNotIn(invalid, prompt)

    def test_managed_prompt_distinguishes_parking_placement_and_finishing(self):
        prompt = " ".join(card.system_prompt("managed").split())
        for phrase in ("parking pose is temporary", "Empty hands have no place_object tool",
                       "keep holding it", "call finish with status=complete and a summary"):
            self.assertIn(phrase, prompt)

    def test_only_managed_task_card_uses_requested_final_posture(self):
        session = RoboDojoSession(None, {})
        session.first = parse_obs({"instruction": "Fully open both grippers and return both arms home."}, 0)
        settings = SimpleNamespace(ladder=False, skills=False)
        baseline = card.task_card(session.first, with_ladder=False, with_skill=False)
        self.assertEqual(session.card(settings), baseline)
        self.assertIn("robot.home()", baseline[0])
        self.assertNotIn("status=complete", baseline[0])
        session.manipulation = object()
        managed, used = session.card(settings)
        self.assertEqual(used, baseline[1])
        self.assertIn(session.first.instruction, managed)
        self.assertIn("call finish with status=complete and summary", managed)
        self.assertIn("fully open both grippers and return both arms to their initial poses", managed)
        self.assertNotIn("action=home", managed)
        self.assertNotIn("robot.home", managed)

    def test_hold_and_unspecified_endings_preserve_the_requested_grasp(self):
        for instruction in ("Keep holding the item. Returning both arms home is not required.",
                            "Lift the part."):
            with self.subTest(instruction=instruction):
                first = parse_obs({"instruction": instruction}, 0)
                managed, _ = card.task_card(first, with_ladder=False, with_skill=False, managed=True)
                self.assertIn("Preserve the requested final posture and any required grasp", managed)
                self.assertNotIn("action=home", managed)
                self.assertNotIn("The executor will", managed)
                self.assertEqual("No final homing is required" in managed, "not required" in instruction)

    def test_intermediate_handoff_and_final_open_only(self):
        instruction = ("Return both arms home to hand over the turn. Leave both grippers fully open. "
                       "Returning both arms home is not required after the final placement.")
        first = parse_obs({"instruction": instruction}, 0)
        managed, _ = card.task_card(first, with_ladder=False, with_skill=False, managed=True)
        self.assertIn("For intermediate handoffs", managed)
        self.assertIn("recover with arm and action=home", managed)
        self.assertIn("The executor will fully open both grippers. No final homing is required.", managed)

    def test_interrupted_release_never_suggests_empty_hand_open(self):
        arm = SimpleNamespace(at=(0., 0., .8), angles=(0., 0., 0.), gripper=0., goal=0., holding=False)
        state = SimpleNamespace(arms={"left": arm}, step=0, step_limit=None)
        host = SimpleNamespace(_state=lambda: state, _things=list, snap=SimpleNamespace(pictures_behind=0))
        snapshot = dict(carries=[], failures=[])
        session = SimpleNamespace(bench="robodojo", private_terminal_feedback=False, host=host,
                                  manipulation=SimpleNamespace(context_state=lambda: snapshot))
        ctx = RobotContext()
        ctx.observe(1, session)
        self.assertIn("recover with arm=left and action=open", ctx.render())
        snapshot["carries"].append(dict(arm="left", status="uncertain", opening=True))
        ctx.observe(2, session)
        self.assertNotIn("action=open", ctx.render())
        self.assertIn("release_here", ctx.render())
