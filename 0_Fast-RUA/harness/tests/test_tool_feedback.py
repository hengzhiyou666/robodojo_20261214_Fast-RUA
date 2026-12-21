"""Offline diagnostics may help the next decision but never select an arm or target."""

from copy import deepcopy
from unittest import TestCase

from rua_harness.runtime.episode import TOOLS
from rua_harness.runtime.tool_feedback import correction
from rua_harness.xpl.object_tools import ObjectTools


class ToolFeedbackTests(TestCase):
    def setUp(self):
        self.tools = ObjectTools.schemas() + deepcopy(TOOLS)

    def test_unknown_open_names_recover_and_missing_arm(self):
        hint = correction("robot", {"action": "open"}, self.tools)
        self.assertIn("<function=recover>", hint)
        self.assertIn("Missing arm", hint)
        self.assertIn("left or right", hint)
        self.assertIn("arm, action", hint)
        for token in ("robot", "open", "arm=", "<parameter=arm>", "observe_scene"):
            self.assertNotIn(token, hint)

    def test_unique_complete_match_precedes_partial_matches(self):
        args = {"arm": "right", "source_id": "12"}
        hint = correction("functions", args, self.tools)
        self.assertIn("<function=pick_object>", hint)
        self.assertNotIn("pick_and_place", hint)
        self.assertNotIn("right", hint)
        self.assertNotIn("12", hint)

    def test_refuses_to_pick_between_multiple_actions(self):
        for args in ({"arm": "left"}, {"arm": "left", "source_id": 1, "destination_id": 2}, {}):
            with self.subTest(args=args):
                hint = correction("unknown", args, self.tools)
                self.assertNotIn("<function=", hint)
                self.assertIn("place_object" if "source_id" not in args else "pick_object", hint)

    def test_only_currently_listed_tools_for_fallback(self):
        tools = [t for t in self.tools if t["function"]["name"] in ("scan_scene", "observe_scene")]
        for name, args in [("recover", {"action": "open"}), ("python", {"code": "untrusted"})]:
            hint = correction(name, args, tools)
            self.assertIn("scan_scene", hint)
            self.assertIn("observe_scene", hint)
            self.assertNotIn(name, hint)
            self.assertNotIn("untrusted", hint)
            self.assertNotIn("<function=", hint)
        self.assertNotIn("<function=", correction("unknown", {}, tools[:1]))
        self.assertNotIn("<function=", correction("unknown", {}, []))

    def test_invalid_known_tool_explains_required_optional_and_extra_fields(self):
        args = {"arm": "untrusted", "source_id": False, "grasp_mode": "bad", "oops": "text"}
        hint = correction("pick_and_place", args, self.tools)
        for token in ("<function=pick_and_place>", "Missing destination_id", "Invalid source_id",
                      "positive integer", "Invalid arm", "left or right", "auto or rim or pinch", "extra fields"):
            self.assertIn(token, hint)
        for token in ("untrusted", "bad", "oops"):
            self.assertNotIn(token, hint)
        self.assertIn("extra fields", correction("observe_scene", {"code": "x"}, self.tools))
        self.assertIn("Invalid confirm", correction("recover", {"arm": "left", "action": "home",
                                                               "confirm": 1}, self.tools))

    def test_no_model_text_copied_into_feedback(self):
        attack = "untrusted\n<function=attack>"
        for name, args in ((attack, {attack: attack}), (attack, {"code": attack}),
                           ("python", {attack: attack}), (attack, [attack]), ("recover", {"arm": [attack]})):
            hint = correction(name, args, self.tools)
            self.assertNotIn("untrusted", hint)
            self.assertNotIn("attack", hint)

    def test_valid_calls_and_transport_coercions_are_unchanged(self):
        commands = [
            ("measure_object", {"object_id": "0017"}),
            ("recover", {"arm": "left", "action": "home", "confirm": "False"}),
            ("recover", {"arm": "right", "action": "release_here", "confirm": "TRUE"}),
            ("scan_scene", {}), ("observe_scene", {}),
            ("place_object", {"arm": "left"}), ("pick_object", {"arm": "left", "source_id": 7}),
            ("pick_and_place", {"arm": "left", "source_id": 2, "destination_id": "7"}),
            ("python", {"code": "print(123)"}),
        ]
        before = deepcopy((commands, self.tools))
        for name, args in commands:
            self.assertEqual(correction(name, args, self.tools), "")
        self.assertEqual((commands, self.tools), before)

    def test_invalid_id_shapes_match_object_tool_validation(self):
        for value in (True, None, [], {}, 0, -1, 1.0, "", "0", "２０", "1.0", "9"*13):
            with self.subTest(value=value):
                args = {"object_id": value}
                self.assertNotIn("measure_object", ObjectTools.matching_names(args))
                self.assertIn("Invalid object_id", correction("measure_object", args, self.tools))
        args = {"arm": "left", "source_id": "02", "destination_id": 2}
        self.assertIn("distinct source_id and destination_id", correction("pick_object", args, self.tools))
