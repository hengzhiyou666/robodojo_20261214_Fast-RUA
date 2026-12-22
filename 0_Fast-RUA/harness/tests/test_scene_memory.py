"""Public synthetic measurements only. No model, cameras or simulator."""
from copy import deepcopy
import json
from types import SimpleNamespace
import unittest

from rua_harness.kernel.host import CellResult
from rua_harness.robot.results import Thing
from rua_harness.runtime import card
from rua_harness.runtime.context_manager import ContextManager
from rua_harness.runtime.conversation import Conversation
from rua_harness.runtime.episode import Episode
from rua_harness.xpl.object_tools import ObjectTools
from rua_harness.xpl.scene_review import SceneReview


class SceneMemoryTests(unittest.TestCase):
    def setUp(self):
        self.manager = ContextManager()
        self.robot = self.manager.robot
        self.snap = SimpleNamespace(seq=4, step=5, pictures_behind=0)
        self.objects = [self.thing(1, -.1), self.thing(2, .1)]
        self.arm = SimpleNamespace(at=(.2, 0., .8), angles=(0., 0., 0.), holding=False, goal=1., gripper=1.)
        self.carries = []
        state = SimpleNamespace(step=5, step_limit=None, arms={"left": self.arm})
        host = SimpleNamespace(snap=self.snap, _things=lambda: self.objects, _state=lambda: state)
        self.review = SceneReview()
        manipulation = SimpleNamespace(context_state=lambda: dict(carries=self.carries, failures=[]))
        self.session = SimpleNamespace(bench="robodojo", private_terminal_feedback=False,
                                       host=host, scene_review=self.review, manipulation=manipulation)
        self.observe(0)

    def thing(self, key, x=.1):
        return Thing(key, "untrusted text", True, (x, 0., .88), size=(.11, .04, .03), top=.895,
                     views=["head", "left_wrist"], grip_yaw=45., seq=self.snap.seq, step=self.snap.step)

    def observe(self, turn, result=None):
        self.robot.observe(turn, self.session, result)
        return self.robot.render()

    def result(self, turn=1, name="verify_placement", error=None, **data):
        self.robot.scene.record_tool(turn, name, json.dumps(data), error, self.snap)
        return self.observe(turn)

    def test_first_and_latest_estimates_survive_chat_restart_but_no_replay_of_old_coordinates(self):
        self.objects[0].center_xyz = (.28, 0., .88)
        self.objects[0].grip_yaw = 90.
        output = self.observe(2, CellResult("", None, restarted=True))
        trace = self.robot.scene.objects[1]
        self.assertEqual((trace.first.turn, trace.first.center[0], trace.first.grip_yaw), (0, -.1, 45.))
        self.assertEqual((trace.last.turn, trace.last.center[0], trace.last.grip_yaw), (2, .28, 90.))
        self.assertIn("first seen [1, 2], now [2, 1]", output)
        self.assertIn("grip_yaw=90.0", output)
        self.assertEqual(self.robot.scene.objects[2].last.turn, 0)
        self.assertNotIn("-0.1000", output)
        self.assertNotIn("untrusted", output)
        self.objects[0].masks["head"] = SimpleNamespace(seq=3)
        self.assertNotIn("first seen", self.observe(3))
        self.assertEqual(self.robot.scene.objects[1].last.turn, 2)
        self.objects[0].masks["head"] = SimpleNamespace(seq=4, frame_id="old")
        self.objects[0].frame_ids = {"head": "new"}
        self.assertNotIn("object_id=1 center", self.observe(4))

    def test_lost_location_is_only_a_search_hint_and_never_a_current_pose(self):
        self.review.lost(self.objects.pop(0))
        output = self.observe(1)
        self.assertIn("#1 was last seen left of #2", output)
        self.assertNotIn("-0.1000", output)
        self.assertNotIn("object_id=1 center", output)
        self.objects.append(self.thing(21, -.099))
        self.assertIn("near #21", self.observe(2))
        self.review.accounted.add(1)
        self.assertNotIn("#1 was last seen", self.observe(3))
        self.assertIn(1, self.review.missing_ids)

    def test_missing_is_unknown_until_explicit_current_occlusion(self):
        self.objects.pop(0)
        self.observe(1)
        trace = self.robot.scene.objects[1]
        self.assertEqual(trace.visibility, "unknown")
        self.review.record_scan(self.session.host, [2])
        self.review.occlusion = dict(object_id=1, arm="left", can_home=True)
        self.assertIn("t2 #1 occluded", self.observe(2))
        self.assertEqual(trace.visibility, "occluded")
        self.snap.seq += 1
        self.observe(3)
        self.assertEqual(trace.visibility, "unknown")
        self.objects.append(self.thing(1))
        self.observe(4)
        self.assertEqual(self.robot.scene.objects[1].visibility, "visible")

    def test_holding_requires_live_signal_and_prevents_stale_occupancy(self):
        confirmed = dict(source=1, target=2, relation="slot", relation_verified=True)
        self.assertIn("verified, occupied", self.result(**confirmed))
        self.carries.append(dict(source=1, arm="left", status="holding"))
        self.assertNotIn("occupied", self.observe(2))
        self.assertEqual(self.robot.scene.loads, {"left": (1, False)})
        self.arm.holding = True
        self.observe(3)
        self.assertEqual(self.robot.scene.loads, {"left": (1, True)})
        self.carries[0]["opening"] = True
        self.observe(4)
        self.assertEqual(self.robot.scene.loads, {"left": (1, False)})
        self.carries.clear()
        self.assertNotIn("occupied", self.observe(5))
        self.assertFalse(self.robot.scene.loads)

    def test_unknown_and_negative_checks_are_never_occupancy(self):
        for name in ("place_object", "pick_and_place", "align_and_insert"):
            data = dict(source=1, target=2, relation="slot", relation_verified=None)
            self.assertIn("#1 slot #2 (pending)", self.result(name=name, **data))
            for value, expected in ((True, "verified, occupied"), (False, "check failed"), (None, "pending")):
                data["relation_verified"] = value
                text = self.result(**data)
                self.assertIn(f"#1 slot #2 ({expected})", text)
                self.assertEqual("occupied" in text, value is True)
                self.assertNotIn("success", text)
        for relation in ("beside", "aligned"):
            output = self.result(source=1, target=2, relation=relation, relation_verified=True)
            self.assertIn(f"#1 {relation} #2 (verified)", output)
            self.assertNotIn("occupied", output)

    def test_stale_confirmation_cannot_revive_after_same_id_or_frame_reuse(self):
        data = dict(source=1, target=2, relation="inside", relation_verified=True)
        self.assertIn("occupied", self.result(**data))
        self.review.ambiguous.add(1)
        self.assertNotIn("occupied", self.observe(2))
        self.review.ambiguous.clear()
        self.assertNotIn("occupied", self.observe(3))
        self.assertIn("occupied", self.result(4, **data))
        self.snap.seq += 1
        self.objects = [self.thing(1), self.thing(2)]
        self.assertIn("past match, recheck", self.observe(5))
        self.assertIn("occupied", self.result(6, **data))
        self.snap.pictures_behind = 1
        self.assertNotIn("occupied", self.observe(7))
        self.snap.pictures_behind = 0
        self.assertIn("occupied", self.result(8, **data))
        self.objects[0].center_xyz = (-.27, 0., .88)
        self.assertNotIn("occupied", self.observe(9))

    def test_contact_and_wait_use_measured_feedback_and_preserve_order(self):
        self.result(source=1, target=2, relation="on", relation_verified=True)
        output = self.result(2, "contact_move", target_id=2, mode="push", direction="x+",
                             requested_m=.025, hand_travel_from_surface_m=.011, detail="untrusted")
        self.assertIn("push #2 x+ hand 0.011m, effect unknown", output)
        self.assertNotIn("0.025", output)
        self.assertNotIn("occupied", output)
        output = self.result(3, "observe_scene", before_step=3, step=5)
        self.assertLess(output.index("t2 push"), output.index("t3 observed after 2 steps"))
        self.assertNotIn("untrusted", output)
        self.assertNotIn("t4 observed", self.result(4, "observe_scene", before_step=5, step=5))

    def test_episode_records_evidence_before_an_automatic_view_change(self):
        data = dict(source=1, target=2, relation="on", relation_verified=True)

        def refresh(*args):
            self.snap.seq += 1
            self.objects = [self.thing(1), self.thing(2)]
            return {"visible_ids": [1, 2]}

        self.session.step, self.session.over = self.snap.step, False
        actions = SimpleNamespace(run=lambda *_: (json.dumps(data), None), feedback=refresh)
        episode = SimpleNamespace(context=self.manager, actions=actions, turns=1, session=self.session,
                                  rec=SimpleNamespace(event=lambda event: None), turn_pictures=[])
        reply = Episode._managed_call(episode, "verify_placement", dict(destination_id=2))
        self.assertIn("fresh_scene", json.loads(reply))
        self.assertIn("past match, recheck", self.robot.render())
        self.assertNotIn("occupied", self.robot.render())

    def test_ignore_untrusted_fields_python_errors_and_missing_ids(self):
        data = dict(source=1, target=2, relation="on", relation_verified=True)
        for invalid in (dict(name="python"), dict(source=None), dict(source=True), dict(target=1),
                        dict(dry_run=True), dict(error="untrusted"), dict(relation="untrusted")):
            self.result(**{**data, **invalid})
        self.robot.scene.record_tool(2, "verify_placement", "untrusted", None, self.snap)
        self.assertFalse(self.robot.scene.relations)
        self.assertNotIn("occupied", self.result(**dict(data, relation_verified="true")))
        self.assertNotIn("untrusted", self.robot.render())

    def test_bounded_history_is_user_state_only_and_cleared_per_episode(self):
        self.objects = [self.thing(i) for i in range(1, 51)]
        for i in range(1, 25):
            self.result(i, "contact_move", mode="tap", target_id=i, hand_travel_from_surface_m=.002)
            self.result(i, source=i, target=i+1, relation="hang", relation_verified=None)
        self.assertEqual(len(self.robot.scene.objects), 32)
        self.assertEqual(len(self.robot.scene.relations), 12)
        self.assertEqual(len(self.robot.scene.events), 12)
        c = Conversation("rules")
        c.user("task")
        messages = self.manager.for_prompt(c)
        self.assertEqual(messages[0]["content"], "rules")
        self.assertEqual(messages[-1]["content"].count("effect unknown"), 3)
        self.assertEqual(messages[-1]["content"].count("(pending)"), 4)
        self.objects.clear()
        self.observe(0)
        self.assertFalse(self.robot.scene.objects or self.robot.scene.events or self.robot.scene.relations)
        self.session.private_terminal_feedback = True
        self.assertEqual(self.result(1, "contact_move", target_id=1, mode="tap"), "")
        self.assertFalse(self.robot.scene.events)


class DynamicExamplesTests(unittest.TestCase):
    def test_xml_examples_follow_live_arm_and_numeric_id_enums_even_without_paused_tools(self):
        manager = ContextManager()
        tools = [deepcopy(item) for item in ObjectTools.schemas()]
        fields = {t["function"]["name"]: t["function"]["parameters"]["properties"] for t in tools}
        c = Conversation(card.system_prompt("managed"))
        c.user("task")
        original = deepcopy(c.messages)
        initial = manager.for_prompt(c, tools)[0]["content"]
        self.assertNotIn("<!-- when", initial)
        self.assertNotIn("robot.goto", initial)
        self.assertNotIn("status=complete", initial)
        for name in ("verify_grasp", "place_object"):
            fields[name]["arm"]["enum"] = ["left"]
        fields["pick_and_place"]["source_id"]["enum"] = [1, 2]
        fields["pick_object"]["destination_id"]["enum"] = [52]
        filtered = manager.for_prompt(c, tools)[0]["content"]
        for name in ("verify_grasp", "place_object", "pick_and_place"):
            self.assertNotIn(f"<function={name}>", filtered)
        self.assertIn("<function=pick_object>", filtered)
        self.assertIn("<function=find_objects>", filtered)
        restored = manager.for_prompt(c, ObjectTools.schemas())[0]["content"]
        self.assertEqual(restored, initial)
        for name in ("verify_grasp", "place_object", "pick_and_place"):
            self.assertIn(f"<function={name}>", restored)
        self.assertEqual(c.messages, original)
