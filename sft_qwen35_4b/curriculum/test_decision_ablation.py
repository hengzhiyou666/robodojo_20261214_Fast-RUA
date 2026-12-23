"""Sampling must be reproducible and balanced across tools."""
import unittest

from decision_ablation import sample, tool_contract
from rua_harness.xpl.object_tools import ObjectTools


def row(tool, uid):
    args = {"text": "part"} if tool == "find_objects" else {"query": "part"}
    return dict(id=uid, tools=ObjectTools.schemas(), meta=dict(episode=uid), messages=[
        dict(role="assistant", tool_calls=[dict(function=dict(name=tool, arguments=args))])])


class SamplingTests(unittest.TestCase):
    def test_one_scene_per_tool_in_any_input_order(self):
        rows = [row(name, name + suffix) for name in ("find_objects", "scan_scene") for suffix in ("1", "2")]
        self.assertEqual(sample(rows, 1), sample(reversed(rows), 1))
        self.assertEqual({r["id"][0] for r in sample(rows, 1)}, {"f", "s"})
        for invalid in ([], [rows[0], rows[0]], rows[:3]):
            with self.assertRaises(ValueError):
                sample(invalid, 2)

    def test_permissions_are_order_independent_and_unique(self):
        a, b = (dict(function=dict(name=name)) for name in ("find_objects", "inspect_object"))
        self.assertEqual(tool_contract(dict(tools=[a, b])), tool_contract(dict(tools=[b, a])))
        with self.assertRaises(ValueError):
            tool_contract(dict(tools=[a, a]))
