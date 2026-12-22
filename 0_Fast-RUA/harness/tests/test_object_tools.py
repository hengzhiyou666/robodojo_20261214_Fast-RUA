"""Object-level function calls dispatch against public scene records, never detector indices."""
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from rua_harness.kernel.host import CallFailed, Stop
from rua_harness.robot.results import Mask, Thing
from rua_harness.xpl.object_tools import ObjectTools


def test_model_server_can_read_tool_schemas_without_vision():
    source = Path(__file__).resolve().parents[1] / "src"
    subprocess.run([sys.executable, "-IB", "-c", """
import sys
sys.path.insert(0, sys.argv[1])
sys.modules["cv2"] = None
from rua_harness.xpl.object_tools import ObjectTools
assert ObjectTools.schemas()
""", str(source)], check=True)


class ObjectToolTests(TestCase):
    def setUp(self):
        self.src = Thing(17, "item", True, (-.13, .14, .815), .865, (.12, .12, .1),
                         seq=16, step=15, warning="partial outline", views=["head"])
        self.dst = replace(self.src, id=22, center_xyz=(.24, .11, .815), warning=None)
        self.things = [self.src, self.dst]
        self.snap = SimpleNamespace(seq=16, step=15)
        self.host = SimpleNamespace(snap=self.snap, _things=lambda: self.things)
        self.session = SimpleNamespace(host=self.host, dispatch=Mock(), manipulation=SimpleNamespace(carries={}))
        self.session.dispatch.side_effect = self.reply
        self.tools = ObjectTools(self.session)
        self.hand = SimpleNamespace(holding=False, gripper=1., home_dist_m=.1, home_turn_deg=2.)
        self.calls = []
        self.measured = None

    def reply(self, name, args, kw):
        self.calls.append((name, args, kw))
        if name == "find":
            return [Mask(1, "head", "item", .9, np.ones((8, 8), bool), (0, 0, 7, 7), (4., 4.), 64)]
        if name == "measure":
            if self.measured:
                return self.measured
            obj = args[0] if isinstance(args[0], Thing) else self.src
            return replace(obj, seq=self.snap.seq, step=self.snap.step)
        if name == "state":
            return SimpleNamespace(arms={"left": self.hand})
        if name == "side_view":
            self.snap.step += 1
            self.snap.seq += 1
        return {"status": "observed", "height": np.float32(.25)}

    def call(self, name, **kw):
        return json.loads(self.tools.call(name, kw))

    def names(self):
        return [c[0] for c in self.calls]

    def test_schema_and_rejection_before_motion(self):
        schemas = ObjectTools.schemas()
        names = {x["function"]["name"] for x in schemas}
        self.assertEqual(len(names), 13)
        self.assertTrue({"contact_move", "align_and_insert"} <= names)
        self.assertTrue(all(not x["function"]["parameters"]["additionalProperties"] for x in schemas))
        for name, args in [
            ("goto", {}), ("observe_scene", {"arm": "left"}),
            ("pick_object", dict(arm="both", source_id=17)),
            ("pick_and_place", dict(arm="left", source_id=17)),
            ("pick_and_place", dict(arm="left", source_id=17, destination_id="17")),
            ("pick_object", dict(arm="left", source_id=17, grip="rim")),
            ("pick_object", dict(arm="left", source_id=17, grasp_mode="close")),
            ("pick_object", dict(arm="left", source_id=True)),
            ("pick_object", dict(arm="left", source_id=1)),
            ("find_objects", dict(text="  ")),
        ]:
            with self.subTest(name=name, args=args), self.assertRaises(CallFailed):
                self.call(name, **args)
        self.assertFalse(self.calls)

    def test_find_uses_thing_ids_and_overlays(self):
        text = self.tools.call("find_objects", {"text": "  item  "})
        obj = json.loads(text)["objects"][0]
        self.assertEqual(obj["object_id"], 17)
        self.assertEqual(obj["warning"], self.src.warning)
        self.assertEqual(obj["size_m"], list(self.src.size))
        self.assertNotIn("pixels", text)
        self.assertEqual(self.calls[0], ("find", ("head", "item"), {}))
        self.assertEqual(self.calls[-1][2]["masks"][0].id, 17)
        self.measured = replace(self.src, found=False)
        self.assertEqual(self.call("find_objects", text="item"), {"objects": [], "unmeasured": 1})

    def test_preserves_selected_objects_and_mode(self):
        result = self.call("pick_and_place", arm="right", source_id="17", destination_id="22", grasp_mode="rim")
        self.assertEqual(result["height"], .25)
        self.assertEqual(self.calls, [("pick_and_place", ("right", self.src, self.dst), {"grasp_mode": "rim"})])
        self.call("pick_object", arm="left", source_id=17)
        self.assertEqual(self.calls[-1], ("pick_object", ("left", self.src, None), {"grasp_mode": "auto"}))
        self.call("place_object", arm="left")
        self.assertEqual(self.calls[-1], ("place", ("left", None), {}))
        self.call("place_object", arm="left", destination_id=22)
        self.assertEqual(self.calls[-1], ("place", ("left", self.dst), {}))

    def test_auto_arm_dispatch_uses_current_source_and_support(self):
        self.tools.selector = Mock()
        self.tools.selector.select.return_value = "right"
        self.call("pick_and_place", source_id=17, destination_id=22, grasp_mode="pinch")
        self.tools.selector.select.assert_called_once_with(self.src, self.dst, grasp_mode="pinch")
        self.assertEqual(self.calls[-1], ("pick_and_place", ("right", self.src, self.dst), {"grasp_mode": "pinch"}))
        self.call("pick_object", arm="auto", source_id=17)
        self.tools.selector.select.assert_called_with(self.src, None, grasp_mode="auto")
        self.call("inspect_object", arm="auto", object_id=17)
        self.tools.selector.select.assert_called_with(self.src, inspect=True)
        self.assertEqual(self.calls[-2], ("side_view", ("right", self.src), {}))

    def test_auto_arm_cannot_guess_a_hand_for_release_or_verification(self):
        for name, extra in (("recover", {"action": "open"}), ("verify_grasp", {}), ("place_object", {})):
            with self.subTest(name=name), self.assertRaises(CallFailed):
                self.call(name, arm="auto", **extra)
        self.tools.selector = Mock()
        self.tools.selector.select.side_effect = CallFailed("NotExecuted", "No suitable arm")
        with self.assertRaisesRegex(CallFailed, "No suitable arm"):
            self.call("pick_object", source_id=17)
        self.assertFalse(self.calls)

    def test_stale_ids_refreshed_and_wrong_instance_rejected(self):
        self.snap.seq += 1
        self.snap.step += 1
        self.call("pick_object", arm="left", source_id=17)
        self.assertEqual(self.names(), ["measure", "pick_object"])
        self.assertEqual(self.calls[-1][1][1].seq, 17)
        for obj in (self.src, self.dst, replace(self.src, seq=17, step=16, center_xyz=self.dst.center_xyz)):
            self.measured = obj
            with self.assertRaises(CallFailed):
                self.call("pick_object", arm="left", source_id=17)
        self.assertEqual(self.names().count("pick_object"), 1)

    def test_rejected_id_stays_blocked_until_fresh_distinct_search(self):
        # Scene._again can cache a neighbouring object's geometry under the old ID.
        self.measured = replace(self.src, center_xyz=self.dst.center_xyz)
        with self.assertRaisesRegex(CallFailed, "ambiguous"):
            self.call("measure_object", object_id=17)
        self.things[0] = self.measured
        self.measured = self.dst
        self.call("find_objects", text="other")
        with self.assertRaisesRegex(CallFailed, "Reselect"):
            self.call("pick_object", arm="left", source_id=17)
        self.assertNotIn("pick_object", self.names())
        self.measured = self.things[0]
        self.call("find_objects", text="item")
        self.call("pick_object", arm="left", source_id=17)
        self.assertEqual(self.names().count("pick_object"), 1)

    def test_duplicate_id_cannot_be_selected_before_disambiguation(self):
        def duplicates(name, args, kw):
            result = self.reply(name, args, kw)
            return result * 2 if name == "find" else result
        self.session.dispatch.side_effect = duplicates
        self.assertEqual(self.call("find_objects", text="item"), {"objects": [], "unmeasured": 2})
        with self.assertRaisesRegex(CallFailed, "Reselect"):
            self.call("pick_object", arm="left", source_id=17)
        self.session.dispatch.side_effect = self.reply
        self.call("find_objects", text="item")
        self.call("pick_object", arm="left", source_id=17)
        self.assertEqual(self.names().count("pick_object"), 1)

    def test_different_ids_resolving_to_one_outline_block_motion_after_remeasurement(self):
        self.snap.seq += 1
        self.snap.step += 1
        mask = Mask(1, "head", "item", .95, np.ones((8, 8), bool), (0, 0, 7, 7),
                    (4., 4.), 64, seq=self.snap.seq)

        def refresh(name, args, kwargs):
            self.assertEqual(name, "measure")
            return replace(self.reply(name, args, kwargs), masks={"head": replace(mask, id=args[0].id)})

        self.session.dispatch.side_effect = refresh
        self.tools.selector = Mock()
        for name in ("pick_object", "pick_and_place"):
            with self.assertRaisesRegex(CallFailed, "distinct source_id") as rejection:
                self.call(name, arm="auto", source_id=17, destination_id=22)
            self.assertEqual(rejection.exception.kind, "NotExecuted")
        self.assertEqual(self.names(), ["measure"] * 4)
        self.tools.selector.select.assert_not_called()

    def test_missing_current_id_requires_recovery_and_preserves_region_only(self):
        self.measured = replace(self.src, found=False, center_xyz=None)
        with self.assertRaisesRegex(CallFailed, "No current measurement"):
            self.call("measure_object", object_id=self.src.id)
        self.assertEqual(self.tools.review.missing_ids, {17})
        self.assertEqual(self.tools.review.inventory(self.host)["visible_ids"], [22])
        note = " ".join(self.tools.review.context(self.host))
        self.assertIn("#17 (last seen left)", note)
        self.assertNotIn("-0.13", note)
        with self.assertRaises(CallFailed):
            self.call("pick_and_place", arm="left", source_id=17, destination_id=22)
        self.assertEqual(self.names(), ["measure", "measure"])
        self.measured = replace(self.src, center_xyz=(-.132, .141, .815))
        self.call("pick_and_place", arm="left", source_id=17, destination_id=22)
        self.assertIs(self.calls[-1][1][1], self.measured)
        self.assertFalse(self.tools.review.missing_ids)

    def test_missing_id_with_placeholder_rejects_nearby_impostor(self):
        prior = self.src
        self.measured = replace(prior, found=False, center_xyz=None, size=None)
        with self.assertRaises(CallFailed):
            self.call("measure_object", object_id=prior.id)
        self.things[0] = self.measured
        self.measured = replace(prior, center_xyz=(-.052, .14, .815))
        with self.assertRaisesRegex(CallFailed, "ambiguous"):
            self.call("pick_object", arm="left", source_id=prior.id)
        self.assertNotIn("pick_object", self.names())
        self.assertFalse(self.call("find_objects", text="item")["objects"])
        self.measured = prior
        self.assertEqual(self.call("find_objects", text="item")["objects"][0]["object_id"], prior.id)
        self.assertFalse(self.tools.review.missing_ids)

    def test_observe_inspect_and_verify(self):
        self.call("observe_scene")
        self.assertEqual(self.calls[-1], ("look", ("all",), {"tile": True}))
        self.call("measure_object", object_id=17)
        self.call("inspect_object", arm="right", object_id=17)
        self.assertEqual(self.names(), ["look", "measure", "side_view", "measure"])
        result = self.call("verify_placement", destination_id=22)
        self.assertEqual(result["support"]["object_id"], 22)
        self.assertEqual(self.names()[-2:], ["look", "measure"])
        self.assertNotIn("success", result)
        self.assertFalse(self.call("verify_grasp", arm="left")["holding_estimate"])

    def test_recovery_checks_hand_and_confirmation(self):
        self.call("recover", arm="left", action="inspect")
        self.assertEqual(self.names(), ["look", "state"])
        for value in [True, None]:
            self.hand.holding = value
            with self.assertRaises(CallFailed):
                self.call("recover", arm="left", action="home")
        self.assertNotIn("home", self.names())
        self.hand.holding = False
        with patch("rua_harness.xpl.return_home.return_arm_home") as planned:
            self.call("recover", arm="left", action="home")
        planned.assert_called_once_with(self.session, self.tools.dispatch, "left")
        self.assertEqual(self.names()[-3:], ["state", "look", "state"])
        for value in (False, "false", 1, "yes"):
            with self.assertRaises(CallFailed):
                self.call("recover", arm="left", action="release_here", confirm=value)
        self.assertNotIn("release_here", self.names())
        self.call("recover", arm="left", action="release_here", confirm="true")
        self.assertEqual(self.calls[-1], ("release_here", ("left",), {"confirm": True}))

    def test_reopen_empty_hand_after_miss_only(self):
        self.hand.gripper = 0.
        for held in (True, None):
            self.hand.holding = held
            with self.assertRaises(CallFailed):
                self.call("recover", arm="left", action="open")
        self.assertNotIn("gripper", self.names())
        self.hand.holding = False
        self.call("recover", arm="left", action="open")
        self.assertEqual(self.names()[-4:], ["state", "gripper", "look", "state"])
        self.assertEqual(self.calls[-3], ("gripper", ("left", "open"), {}))

    def test_tracked_dispatch_preserves_episode_stop(self):
        tracked = Mock(side_effect=Stop("end"))
        with self.assertRaises(Stop):
            ObjectTools(self.session, dispatch=tracked).call("observe_scene", {})
        tracked.assert_called_once_with("look", ("all",), {"tile": True})
        self.session.dispatch.assert_not_called()

    def test_warning_does_not_direct_model_back_to_python(self):
        self.measured = replace(self.src, warning="partial outline - inspect with robot.side_view()",
                                err_mm=float("inf"))
        obj = self.call("find_objects", text="item")["objects"][0]
        self.assertIsNone(obj["err_mm"])
        self.assertIn("inspect_object", obj["warning"])
        self.assertIn("partial outline", obj["warning"])
        self.assertNotIn("robot.", obj["warning"])

    def test_transfer_reaches_managed_planner(self):
        from rua_harness.motion.rig import ROBODOJO
        from rua_harness.xpl.manipulation import Manipulation

        self.host.rig = ROBODOJO
        self.host.driver = SimpleNamespace(squeezing=lambda arm: False)
        self.host.log = Mock()
        m = Manipulation(self.host)
        m._support = Mock(return_value=(.24, .11, .865))
        m.planner.prepare = Mock(side_effect=ValueError("no available grasp"))
        tools = ObjectTools(self.session, dispatch=m.dispatch)
        with self.assertRaisesRegex(CallFailed, "no available grasp"):
            tools.call("pick_and_place", dict(arm="left", source_id=17, destination_id=22))
        m._support.assert_called_once_with(self.dst, inspect_arm="left")
        self.assertEqual(m.planner.prepare.call_args.args[:2], ("left", self.src))
        self.assertEqual(m.planner.prepare.call_args.kwargs["mode"], "auto")

    def test_generic_function_wrapper_is_only_recoverable_for_unique_reads(self):
        from rua_harness.runtime.managed_actions import ManagedActions
        events = []
        actions = ManagedActions(self.session, self.session.dispatch, {}, events.append)
        for alias in ("function", "functions"):
            accepted = actions.resolve_name(alias, '{"text":"tool part"}')
            self.assertEqual(accepted, "find_objects")
            answer, err = actions.run(accepted, {"text": "tool part"})
            self.assertIsNone(err)
            self.assertEqual(json.loads(answer)["objects"][0]["object_id"], 17)
        self.assertEqual(self.names(), ["find", "measure", "look"] * 2)
        self.assertEqual(len(events), 2)
        self.assertEqual(actions.resolve_name("functions", '{"object_id":17}'), "measure_object")
        for bad in ({}, {"text":""}, {"arm":"left"}, {"arm":"left","object_id":17},
                    {"arm":"left","source_id":17}, {"arm":"left","source_id":17,"destination_id":22},
                    {"arm":"left","action":"home"}, {"code":"pass"}):
            self.assertEqual(actions.resolve_name("function", json.dumps(bad)), "function")
        self.assertEqual(actions.resolve_name("function", "invalid"), "function")
        self.assertEqual(actions.resolve_name("other", '{"text":"item"}'), "other")
        self.assertEqual(len(self.calls), 6)
