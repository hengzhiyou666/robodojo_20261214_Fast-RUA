"""Both decision models must use the same robot contract and independent per-run state."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import PropertyMock, patch

from rua_harness.runtime import card
from rua_harness.runtime.context_manager import ContextManager
from rua_harness.runtime.context_manager.world_state import _manipulation_lines
from rua_harness.runtime.conversation import Conversation
from rua_harness.runtime.decision_policy import DecisionProfile
from rua_harness.runtime.episode import Settings, TOOLS
from rua_harness.runtime.managed_actions import ManagedActions


def setup(profile, carries=None, instruction="Move the visible parts."):
    session = SimpleNamespace(manipulation=SimpleNamespace(carries=carries or {}),
                              instruction=instruction, host=SimpleNamespace(_things=list, snap=SimpleNamespace(seq=1, step=0)))
    context = ContextManager(profile=profile)
    actions = ManagedActions(session, None, {}, None, context=context)
    conversation = Conversation(card.system_prompt("managed", context.profile.prompt_variant))
    conversation.user(instruction)
    return context, actions, conversation


def decision(profile, carries=None):
    context, actions, chat = setup(profile, carries)
    tools, request = context.for_decision(chat, actions, TOOLS, remaining_turns=5)
    return {t["function"]["name"]: t for t in tools}, request


class DecisionProfileTests(TestCase):
    def test_default_and_bad_settings(self):
        self.assertEqual(ContextManager().profile, DecisionProfile.GUIDED)
        with patch.dict("os.environ", RUA_HARNESS_DECISION_PROFILE="lean"):
            self.assertEqual(Settings.from_config({}).decision_profile, "lean")
            self.assertTrue(ContextManager().profile.guided)
        with self.assertRaises(ValueError):
            ContextManager(profile="unknown")

    def test_lean_has_identical_authorizations_despite_different_advice(self):
        for status in ("empty", "uncertain", "holding"):
            carry = {} if status == "empty" else {"left": SimpleNamespace(status=status)}
            normal, guided = decision("guided", carry)
            optional, lean = decision("lean", carry)
            self.assertEqual(normal, optional)
            self.assertEqual(status == "holding", "place_object" in optional)
            self.assertNotIn("contact_move", optional)
            self.assertEqual(lean[1:], guided[1:])
            self.assertIn("replies left, including this one: 5", lean[-1]["content"])
            self.assertNotIn("<function=", lean[0]["content"])
            self.assertLess(len(lean[0]["content"]), len(guided[0]["content"]))
            if status == "holding":
                self.assertNotEqual(list(normal), list(optional))
                self.assertEqual(optional["place_object"]["function"]["parameters"]["properties"]["arm"]["enum"],
                                 ["left"])

    def test_advice_does_not_leak_into_lean_request(self):
        ctx, actions, chat = setup("lean")
        ctx.robot.tool_prompt = "UNWANTED"
        with patch.object(ManagedActions, "next_step", new_callable=PropertyMock,
                          side_effect=AssertionError("No prescribed next step")):
            tools, prompt = ctx.for_decision(chat, actions, TOOLS)
        self.assertNotIn("UNWANTED", str(prompt))
        actions.protocol_hint = "Missing required parameter."
        _, prompt = ctx.for_decision(chat, actions, TOOLS)
        self.assertIn(actions.protocol_hint, prompt[0]["content"])
        self.assertNotIn(actions.protocol_hint, chat.messages[0]["content"])

    def test_load_facts_and_invalid_offset_survive(self):
        item = dict(arm="right", source=5, target=7, status="holding", offset=(0.012, 0., .03))
        snapshot = dict(carries=[item], failures=[])
        hands = {"right": SimpleNamespace(holding=True)}
        text = " ".join(_manipulation_lines(snapshot, hands, advice=False))
        self.assertIn("source=#5 target=#7", text)
        self.assertIn("0.0120", text)
        self.assertNotIn("Use ", text)
        item["opening"] = True
        text = " ".join(_manipulation_lines(snapshot, hands, advice=False))
        self.assertIn("offset is invalid", text)
        self.assertNotIn("0.0120", text)

    def test_cannot_claim_completion_or_pick_without_support(self):
        for profile in ("guided", "lean"):
            ctx, actions, chat = setup(profile, instruction="Stack all three cups into one stable stack.")
            ctx.for_decision(chat, actions, TOOLS)
            self.assertIn("Group not verified", actions.argument_error("finish", {"status": "complete"}))
            self.assertIn("destination_id", actions.argument_error("pick_object", {"source_id": 3}))
