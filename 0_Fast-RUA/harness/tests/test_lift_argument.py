"""Relative lift requests use the same validation for structured and worker calls."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

import numpy as np

from rua_harness.kernel.host import CallFailed
from rua_harness.robot.results import Thing
from rua_harness.runtime.tool_feedback import correction
from rua_harness.xpl.managed_proxy import Robot
from rua_harness.xpl.object_tools import ObjectTools, parse_lift_height


class LiftArgumentTests(TestCase):
    def setUp(self):
        self.item = Thing(8, "item", True, (.1, .1, .78), .795, (.04, .03, .03), seq=4, step=2)
        host = SimpleNamespace(snap=SimpleNamespace(seq=4, step=2), _things=lambda: [self.item])
        self.dispatch = Mock(return_value={})
        self.api = ObjectTools(SimpleNamespace(host=host, dispatch=self.dispatch))
        self.schemas = self.api.schemas()
        self.args = dict(arm="right", source_id=8, grasp_mode="pinch")

    def test_optional_and_specific_to_pick(self):
        for entry in self.schemas:
            spec = entry["function"]["parameters"]
            if entry["function"]["name"] == "pick_object":
                self.assertNotIn("lift_height_m", spec["required"])
                field = spec["properties"]["lift_height_m"]
                self.assertEqual(field["type"], "number")
                self.assertEqual(field["exclusiveMinimum"], 0)
            else:
                self.assertNotIn("lift_height_m", spec["properties"])
        self.api.call("pick_object", self.args)
        self.dispatch.assert_called_once_with("pick_object", ("right", self.item, None), {"grasp_mode": "pinch"})

    def test_decimal_transport_matches_feedback_and_dispatch(self):
        for value in (.12, "0.12", ".12", "12e-2", 1):
            with self.subTest(value=value):
                args = dict(self.args, lift_height_m=value)
                self.assertEqual(self.api.matching_names(args), ["pick_object"])
                self.assertEqual(correction("pick_object", args, self.schemas), "")
                self.api.call("pick_object", args)
                self.dispatch.assert_called_with("pick_object", ("right", self.item, None),
                                                 {"grasp_mode": "pinch", "lift_height_m": float(value)})
                self.assertEqual(args["lift_height_m"], value)

    def test_invalid_lift_cannot_trigger_observation_or_motion(self):
        for value in (None, True, False, np.bool_(True), -1, 0, 0., [], {}, float("nan"), float("inf"),
                      "1e309", "-.1", "0", "NaN", "０.２", "10 cm", "1_0", "1" * 128, 10 ** 400):
            with self.subTest(value=value):
                args = dict(self.args, lift_height_m=value)
                self.assertEqual(self.api.matching_names(args), [])
                hint = correction("pick_object", args, self.schemas)
                self.assertIn("Invalid lift_height_m", hint)
                self.assertIn("metres", hint)
                with self.assertRaisesRegex(CallFailed, "lift_height_m"):
                    self.api.call("pick_object", args)
                with self.assertRaisesRegex(ValueError, "lift_height_m"):
                    parse_lift_height(value)
        self.dispatch.assert_not_called()

    def test_python_proxy_only_sends_explicit_request(self):
        robot = Robot(self.dispatch)
        robot.pick_object("left", self.item)
        self.dispatch.assert_called_once_with("pick_object", ("left", self.item, None), {"grasp_mode": "auto"})
        robot.pick_object("left", self.item, grasp_mode="pinch", lift_height_m=.12)
        self.dispatch.assert_called_with("pick_object", ("left", self.item, None),
                                         {"grasp_mode": "pinch", "lift_height_m": .12})
