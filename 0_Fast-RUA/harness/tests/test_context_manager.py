import unittest
from copy import deepcopy

from rua_harness.runtime.context_manager import ContextManager, ContextOverflow
from rua_harness.runtime.context_manager.history import turn_starts
from rua_harness.runtime.conversation import Conversation


def episode(n):
    c = Conversation("rules")
    c.user("goal")
    for i in range(n):
        c.assistant("", [{"id": str(i), "function": {"name": "python", "arguments": "{}"}}])
        c.tool(str(i), "a" * 1500 + f" feedback {i}")
    return c


class ManagerTests(unittest.TestCase):
    def test_unregistered_calls_stay_out_of_recent_and_archived_history(self):
        c = episode(0)
        mgr = ContextManager(keep_turns=3)
        tools = [{"type": "function", "function": {"name": "recover"}}]
        for i in range(90):
            c.assistant("<tool_call>\n<function=rogue_action>", [
                {"id": str(i), "function": {"name": "rogue_action", "arguments": '{"action":"open"}'}}])
            c.tool(str(i), "ValueError: Unknown function name.")
            prompt = mgr.for_prompt(c, tools, recovery="Choose recover with arm and action.")
            self.assertNotIn("rogue_action", str(prompt))
            self.assertNotIn("tool_calls", str(prompt))
            self.assertEqual(str(prompt).count("Unrecognized tool"), 1)
            self.assertIn("Choose recover", prompt[0]["content"])
        self.assertEqual(mgr.forgotten, 87)
        self.assertEqual(len(turn_starts(c.messages)), 90)
        self.assertIn("rogue_action", str(c.for_record()))

    def test_registry_distinguishes_paused_tools_from_unknown(self):
        c = episode(1)
        c.assistant("", [{"id": "z", "function": {"name": "python", "arguments": "{}"}}])
        c.tool("z", "NotExecuted: Repeated decision paused.")
        c.assistant("", [{"id": "y", "function": {"name": "invalid_tool", "arguments": "{}"}}])
        c.tool("y", "ValueError: Unknown function name.")
        original = deepcopy(c.messages)
        tools = [{"type": "function", "function": {"name": "find_objects"}}]
        implicit = ContextManager().for_prompt(c, tools, paused={"python"})
        explicit = ContextManager().for_prompt(c, tools, paused={"python"}, registered={"python", "find_objects"})
        self.assertEqual(explicit, implicit)
        self.assertIn("feedback 0", str(explicit))
        self.assertIn("Repeated decision paused", str(explicit))
        self.assertNotIn("invalid_tool", str(explicit))
        self.assertEqual(len(turn_starts(explicit)), 1)
        self.assertEqual(c.messages, original)
        self.assertEqual(ContextManager().for_prompt(c), c.wire())

    def test_paused_rejections_do_not_become_examples(self):
        c = episode(0)
        for i in range(4):
            c.assistant("", [{"id": str(i), "function": {"name": "measure_object", "arguments": "{}"}}])
            c.tool(str(i), "NotExecuted: Measurement paused on this frame.")
        c.user("New observation")
        original = deepcopy(c.messages)
        mgr = ContextManager()
        prompt = mgr.for_prompt(c, recovery="Inspect the scene", paused={"measure_object"})
        self.assertNotIn("measure_object", str(prompt))
        self.assertEqual(str(prompt).count("Repeated decision paused"), 1)
        self.assertEqual(prompt[-1]["content"], "New observation")
        self.assertEqual(c.messages, original)
        self.assertEqual(len(turn_starts(mgr.for_prompt(c))), 3)

    def test_preserve_external_evidence_and_mixed_tool_groups(self):
        c = episode(0)
        measure = {"id": "a", "function": {"name": "measure_object", "arguments": "{}"}}
        c.assistant("", [measure])
        c.tool("a", "NotFound: No measurement.\nFresh scene: {}")
        c.assistant("", [dict(measure, id="b"), {"id": "c", "function": {"name": "find_objects"}}])
        c.tool("b", "NotExecuted: Measurement paused on this frame.")
        c.tool("c", "objects")
        sent = ContextManager().for_prompt(c, paused={"measure_object"})
        self.assertEqual(sent, c.wire())
        self.assertEqual(len(turn_starts(sent)), 2)

    def test_archive(self):
        c = episode(25)
        original = deepcopy(c.messages)
        mgr = ContextManager(2400, 500)
        prompt = mgr.for_prompt(c)
        self.assertGreater(mgr.forgotten, 0)
        self.assertEqual(c.messages, original)
        self.assertEqual(prompt[:2], original[:2])
        self.assertTrue(prompt[-1]["content"].endswith("feedback 24"))
        self.assertLessEqual(mgr.stats["estimated"], 1900)
        self.assertGreaterEqual(len(turn_starts(prompt)), 3)
        self.assertEqual(mgr.for_prompt(c), prompt)
        self.assertEqual(mgr.stats["newly_archived"], 0)

    def test_no_implicit_memory_across_episodes(self):
        self.assertEqual(ContextManager().for_prompt(episode(2)), episode(2).wire())
        self.assertEqual(ContextManager().for_prompt(episode(0)), episode(0).wire())

    def test_protected_overflow(self):
        with self.assertRaises(ContextOverflow):
            ContextManager(300, 100).for_prompt(episode(1))

    def test_shortening_and_feedback(self):
        c = episode(4)
        c.messages[3]["content"] = "x" * 50000 + " important exception"
        mgr = ContextManager(3300, 500)
        prompt = mgr.for_prompt(c)
        self.assertEqual(mgr.forgotten, 0)
        self.assertIn("shortened", prompt[3]["content"])
        self.assertTrue(prompt[3]["content"].endswith("important exception"))
        self.assertEqual(prompt[-6:], c.wire()[-6:])
        mgr.update_token_info({"prompt": mgr.stats["estimated"]})
        self.assertEqual(mgr.for_prompt(c), prompt)

    def test_long_session_remains_bounded(self):
        c = episode(0)
        manager = ContextManager(4096, 1024)
        archived = 0
        for i in range(100):
            c.assistant("", [{"id": str(i), "function": {"name": "python", "arguments": "{}"}}])
            c.tool(str(i), ("0123456789 " * 80) + f"newest {i}")
            sent = manager.for_prompt(c)
            self.assertTrue(sent[-1]["content"].endswith(f"newest {i}"))
            self.assertLessEqual(manager.stats["estimated"], 3072)
            self.assertGreaterEqual(manager.forgotten, archived)
            archived = manager.forgotten
            turn_starts(sent)
        self.assertGreater(archived, 0)
        self.assertEqual(len(c.messages), 202)
