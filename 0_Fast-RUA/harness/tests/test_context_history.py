import unittest
from copy import deepcopy

import numpy as np

from rua_harness.runtime.conversation import Conversation
from rua_harness.runtime.context_manager.history import omit_rejected_calls, project, turn_starts


class HistoryTests(unittest.TestCase):
    def test_xml_is_not_repeated_when_structured_call_is_present(self):
        c = Conversation("rules")
        c.user("task")
        c.assistant("Inspect first.\n<tool_call>\n<function=observe_scene>\n</function>\n</tool_call>",
                    [{"id": "x", "function": {"name": "observe_scene", "arguments": "{}"}}])
        c.tool("x", "views attached")
        sent = omit_rejected_calls(c.wire(), set(), {"observe_scene"})
        self.assertEqual(sent[2]["content"], "Inspect first.")
        self.assertEqual(sent[2]["tool_calls"], c.messages[2]["tool_calls"])
        self.assertIn("<tool_call>", c.messages[2]["content"])

    def test_mixed_rejections_preserve_real_calls_out_of_order_and_images(self):
        c = Conversation("system")
        c.user("task")
        calls = [{"id": key, "function": {"name": name, "arguments": "{}"}} for key, name in (
            ("a", "unlisted"), ("b", "inspect"), ("c", "measure"), ("d", "find"), ("e", "recover"))]
        c.assistant("<tool_call><function=unlisted>", calls, reasoning="unlisted")
        c.tool("e", "Invalid arguments: missing arm")
        c.tool("c", 'NotExecuted: paused.\nFresh scene: {"visible_ids":[3]}')
        c.tool("d", "objects found")
        c.tool("a", "ValueError: unknown tool")
        c.tool("b", "Blocked: some motion executed")
        c.user("new camera view", [c.picture(np.zeros((24, 24, 3), np.uint8), "head")])
        c.assistant("", [dict(calls[1], id="a")])  # IDs can repeat across turns.
        c.tool("a", "NotFound: target missing")
        original = deepcopy(c.messages)
        wire = project(c, 0, set()).messages
        sent = omit_rejected_calls(wire, {"measure"}, {"inspect", "find", "measure", "recover"})
        self.assertEqual([call["id"] for call in sent[2]["tool_calls"]], ["b", "d"])
        self.assertEqual([m["tool_call_id"] for m in sent if m["role"] == "tool"], ["d", "b", "a"])
        self.assertEqual(sent[3:5], [wire[5], wire[7]])
        self.assertEqual(sent[-3:], wire[-3:])
        self.assertNotIn("unlisted", str(sent))
        self.assertIn('Fresh scene: {"visible_ids":[3]}', str(sent))
        self.assertEqual(len(turn_starts(sent)), 2)
        self.assertEqual(c.messages, original)

    def test_protocol_errors_only_not_physical_failures(self):
        c = Conversation("rules")
        c.user("task")
        for i, error in enumerate(("Invalid arguments: incomplete", "ValueError: placement failed",
                                   "NotExecuted: cannot open before checking the support")):
            c.assistant("", [{"id": str(i), "function": {"name": "place", "arguments": f"args{i}"}}])
            c.tool(str(i), error)
        c.assistant("<tool_call>\n<function=bad_tag>", [])
        c.user("Please retry")
        sent = omit_rejected_calls(c.wire(), set(), {"place"})
        self.assertNotIn("args0", str(sent))
        self.assertNotIn("bad_tag", str(sent))
        self.assertIn("args1", str(sent))
        self.assertIn("args2", str(sent))
        self.assertEqual(sent[-1]["content"], "Please retry")
        self.assertIn("bad_tag", str(c.messages))
        # A later pause must not erase the actual reason for an earlier failure.
        paused = omit_rejected_calls(c.wire(), {"place"}, {"place"})
        self.assertIn("cannot open before checking the support", str(paused))

    def test_entire_rejected_batch_collapses_to_one_notice(self):
        c = Conversation("rules")
        c.user("task")
        c.assistant("<function=attempt>", [
            {"id": name, "function": {"name": name, "arguments": "{}"}} for name in ("find", "inspect")])
        for key in ("find", "inspect"):
            c.tool(key, "Invalid call: use a single tool")
        c.user("latest observation")
        sent = omit_rejected_calls(c.wire(), set(), {"find", "inspect"})
        self.assertFalse(turn_starts(sent))
        self.assertNotIn("tool_calls", str(sent))
        self.assertNotIn("attempt", str(sent))
        self.assertEqual(str(sent).count("one listed tool"), 1)
        self.assertEqual(sent[-1]["content"], "latest observation")
        self.assertEqual(len(turn_starts(c.messages)), 1)

    def test_multicall_and_nudge(self):
        c = Conversation("sys")
        c.user("goal")
        c.assistant("", [{"id": "x"}, {"id": "y"}])
        c.tool("y", "a")
        c.tool("x", "b")
        c.user("pics")
        c.assistant("oops", [])
        c.user("continue")
        view = project(c, 1, set())
        self.assertEqual([m["content"] for m in view.messages], ["sys", "goal", "oops", "continue"])
        self.assertEqual(view.turns, [2])
        self.assertEqual(len(c.messages), 8)

    def test_bad_pairs(self):
        for messages in [
            [{"role": "tool", "tool_call_id": "x"}],
            [{"role": "assistant", "tool_calls": [{"id": "x"}]}],
            [{"role": "assistant", "tool_calls": [{"id": "x"}, {"id": "x"}]}],
            [{"role": "assistant", "tool_calls": [{"id": "x"}]}, {"role": "user"}],
        ]:
            with self.assertRaises(ValueError):
                turn_starts(messages)

    def test_picture_view(self):
        c = Conversation("sys", images_max=2, images_low=2)
        for i in range(3):
            if i:
                c.assistant("ok", [])
            c.user("observe", [c.picture(np.zeros((40, 40, 3), np.uint8), "view", pinned=i == 0)])
        original = deepcopy(c.for_record())
        v = project(c, 0, set())
        self.assertEqual((v.removed, v.images), ([2], [1, 3]))
        self.assertNotIn("_picture", str(v.messages))
        self.assertIn("Use observe_scene", str(v.messages))
        self.assertEqual(c.for_record(), original)
        self.assertEqual(c.live_counts()[0], 3)
        self.assertEqual(project(c, 0, {2}).removed, [])
        c.bytes_max = 10
        with self.assertRaises(ValueError):
            project(c, 0, set())
