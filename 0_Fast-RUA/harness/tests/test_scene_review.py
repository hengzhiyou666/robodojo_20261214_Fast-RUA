"""Integration across scene refresh, object tools and the managed decision loop."""
from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase

from rua_harness.robot.results import Thing
from rua_harness.kernel.host import CallFailed
from rua_harness.runtime.episode import TOOLS
from rua_harness.runtime.managed_actions import ManagedActions


class SceneReviewTests(TestCase):
    def setUp(self):
        self.events, self.calls = [], []
        self.snap = SimpleNamespace(step=1, seq=2)
        self.host = SimpleNamespace(snap=self.snap, _things=lambda: self.things, log=self.events.append)
        self.session = SimpleNamespace(host=self.host, step=1, over=False,
                                       manipulation=SimpleNamespace(last_release=None, carries={}))
        self.hands = {arm: SimpleNamespace(holding=False, goal=1., gripper=1., at=(x, 0., 1.),
                                           home_dist_m=.13, home_turn_deg=15.)
                      for arm, x in [('left', -.3), ('right', .3)]}
        part = Thing(1, 'part', True, (-.2, .1, .81), .84, (.1, .1, .06), views=['head'], step=1, seq=2)
        self.things = [part, replace(part, id=2, center_xyz=(.1, .1, .83))]
        self.actions = ManagedActions(self.session, self.dispatch, {}, self.events.append)
        self.actions.run("find_objects", {"text": "part"})
        self.calls.clear()

    def dispatch(self, name, args, kwargs):
        self.calls.append((name, args, kwargs))
        if name == 'find':
            return [obj for obj in self.things if obj.seq == self.snap.seq]
        if name == 'measure':
            return next(o for o in self.things if o.id == args[0].id)
        if name == 'state':
            return SimpleNamespace(arms=self.hands)
        if name == 'side_view':
            self.snap.seq += 1
            self.snap.step += 1
            self.session.step = self.snap.step
            self.things = [replace(o, step=self.snap.step, seq=self.snap.seq) for o in self.things]
        elif name != 'look':
            self.fail(name)

    def stall(self, keys=("1", "1")):
        for turn, key in enumerate(keys):
            args = {"object_id": key}
            _, error = self.actions.run("measure_object", args)
            self.assertIn("NotFound", error)
            result = self.actions.feedback("measure_object", args, error, turn, self.session.step, False)
        return result

    def test_release_reselects_visible_ids_once(self):
        self.session.manipulation.last_release = dict(source=3, target=2, xy=(.1, .1), seq=2)
        inv = self.actions.feedback("place_object", {"arm": "right"}, None, 4, 0, False)
        self.assertEqual(inv, dict(visible_ids=[1, 2], near_release=[2], elsewhere=[1]))
        self.assertEqual(self.actions.api.review.ambiguous, {3})
        self.assertIsNone(self.actions.feedback("observe_scene", {}, None, 5, 1, True))
        self.assertEqual([c[0] for c in self.calls], ['find', 'measure', 'measure', 'look'])
        self.assertEqual(self.calls[0][1], ('head', 'part'))

    def test_empty_place_guard_and_live_worker_state(self):
        def offered():
            return {f["function"]["name"]: f["function"] for f in self.actions.tools(TOOLS)}

        names = offered()
        self.assertNotIn("place_object", names)
        self.assertIn("No saved grasp", self.actions.run("place_object", {"arm": "left"})[1])
        with self.assertRaisesRegex(CallFailed, "No saved grasp"):
            self.actions.worker_dispatch("place", ("left",), {})
        self.assertEqual(self.calls, [])
        self.session.manipulation.carries["left"] = object()
        self.assertIn("place_object", offered())
        del self.session.manipulation.carries["left"]
        self.assertNotIn("place_object", offered())
        statuses = names["finish"]["parameters"]["properties"]["status"]["enum"]
        self.assertEqual(statuses.count("complete"), 1)
        self.assertNotIn("complete", TOOLS[1]["function"]["parameters"]["properties"]["status"]["enum"])

    def test_overlapping_outlines_after_last_transfer_cue_review_without_ending(self):
        self.things[0] = replace(self.things[0], id=4, center_xyz=(.11, .1, .84))
        self.session.manipulation.last_release = dict(source=3, target=2, xy=(.1, .1), seq=2)
        self.actions.feedback("place_object", {"arm": "right"}, None, 4, 0, False)
        self.assertIsNone(self.actions.progress.support_id)
        self.assertTrue(self.actions.review_due)
        self.assertIn("status=complete", self.actions.review_hint)
        offered = [s["function"]["name"] for s in self.actions.tools(TOOLS)]
        self.assertIn("finish", offered[:3])
        self.assertIn("find_objects", offered)
        self.assertIsNone(self.actions.completion.last)
        self.assertFalse(self.session.over)
        self.things.append(replace(self.things[1], id=8, center_xyz=(.4, .1, .84)))
        self.actions.feedback("find_objects", {"text": "part"}, None, 5, 1, True)
        self.assertFalse(self.actions.review_due)
        self.assertIn("pick_and_place", self.actions.transfer_hint)

    def test_new_ids_and_verified_support_pause_only_redundant_tools(self):
        self.things[1] = replace(self.things[1], id=7)
        self.session.manipulation.last_release = dict(source=3, target=2, xy=(.1, .1), seq=2)
        self.actions.feedback("pick_and_place", {}, None, 5, 0, False)
        self.assertEqual(self.actions.progress.support_id, 7)
        self.assertEqual(self.actions.progress.remaining_ids, (1,))
        self.assertIn("arm=auto", self.actions.transfer_hint)
        self.assertFalse(self.actions.guidance)
        args = {"destination_id": 7}
        _, error = self.actions.run("verify_placement", args)
        self.assertIsNone(error)
        self.actions.feedback("verify_placement", args, error, 6, 1, True)
        names = {s["function"]["name"] for s in self.actions.tools([])}
        self.assertTrue({"find_objects", "observe_scene", "pick_and_place", "recover"} <= names)
        self.assertFalse({"scan_scene", "measure_object"} & names)
        self.assertIn("NotExecuted", self.actions.run("measure_object", {"object_id": 7})[1])
        self.assertEqual(self.actions.progress.support_id, 7)

    def test_pause_measuring_across_automatic_view_until_next_frame(self):
        # Direct measurement is ambiguous until a fresh search resolves it.
        self.actions.api.review.ambiguous.add(1)
        self.assertEqual(self.stall()["visible_ids"], [1, 2])
        self.assertEqual([c[2] for c in self.calls if c[0] == "side_view"], [{"alternate": True}])
        self.assertEqual([(c[1][0], c[1][1].id) for c in self.calls if c[0] == "side_view"], [("left", 1)])
        self.assertEqual(sum(c[0] == 'find' for c in self.calls), 2)
        self.actions.api.review.refresh(self.actions.api, "stalled measurements", "1")
        self.assertEqual(sum(c[0] == 'side_view' for c in self.calls), 1)
        self.assertTrue(self.actions.loop.measure_paused)
        names = {s["function"]["name"] for s in self.actions.tools([])}
        self.assertNotIn("measure_object", names)
        self.assertTrue({"find_objects", "inspect_object"} <= names)
        self.assertIn("NotExecuted", self.actions.run("measure_object", {"object_id": 1})[1])
        self.snap.seq += 1
        self.actions.feedback("inspect_object", {"arm": "left", "object_id": 1}, None, 3, 1, True)
        self.assertFalse(self.actions.loop.measure_paused)
        self.assertFalse(self.actions.api.review.inventory(self.host)["visible_ids"])

    def test_no_auto_motion_with_a_saved_load(self):
        self.actions.api.review.ambiguous.add(1)
        self.session.manipulation.carries["right"] = object()
        self.assertEqual(self.stall()["visible_ids"], [1, 2])
        self.assertFalse(any(c[0] == "side_view" for c in self.calls))

    def test_no_auto_motion_with_uncertain_hand(self):
        self.actions.api.review.ambiguous.add(1)
        self.hands["left"].holding = None
        self.assertEqual(self.stall()["visible_ids"], [1, 2])
        self.assertFalse(any(c[0] == "side_view" for c in self.calls))

    def test_missing_target_never_redirects_to_a_neighbour(self):
        inv = self.stall((19, "20"))
        self.assertEqual(inv["visible_ids"], [1, 2])
        self.assertNotIn("occlusion", inv)
        self.assertFalse(any(c[0] in ("side_view", "home") for c in self.calls))

    def test_occlusion_is_an_advisory_and_expires_with_the_observation(self):
        self.things[0] = replace(self.things[0], seq=1, step=0)
        self.host.scene = SimpleNamespace(head_occluder=lambda key: "left" if key == 1 else None)
        inv = self.stall()
        self.assertEqual(inv["visible_ids"], [2])
        self.assertEqual(inv["occlusion"], dict(object_id=1, arm="left", can_home=True))
        event = next(e for e in self.events if e["kind"] == "scene_refresh")
        self.assertEqual(event["occlusion"], inv["occlusion"])
        review = self.actions.api.review
        context = " ".join(review.context(self.host))
        for term in ("object_id=1", "left arm", "scan_scene", "inspect_object", "find_objects"):
            self.assertIn(term, context)
        self.assertNotIn("action=home", context)
        self.assertFalse(any(c[0] in ("side_view", "home") for c in self.calls))
        self.assertEqual(review.auto_views, 0)
        self.things[0] = replace(self.things[0], seq=2, step=1)
        self.assertNotIn("occlusion", review.inventory(self.host))
        self.assertNotIn("action=home", " ".join(review.context(self.host)))
        self.snap.seq += 1
        self.assertNotIn("occlusion", review.inventory(self.host))
        self.assertFalse(review.context(self.host))

    def test_no_home_advice_for_loaded_closed_uncertain_or_stationary_blocker(self):
        self.things[0] = replace(self.things[0], seq=1, step=0)
        self.host.scene = SimpleNamespace(head_occluder=lambda key: "right")
        original = self.hands["right"]
        review = self.actions.api.review
        for changes in (dict(holding=True), dict(holding=None), dict(goal=0.), dict(gripper=0.), dict(at=None),
                        dict(gripper=float("nan")), dict(home_turn_deg=None),
                        dict(home_dist_m=0., home_turn_deg=0.), dict(home_dist_m=float('nan'))):
            self.hands["right"] = SimpleNamespace(**{**vars(original), **changes})
            inv = review.refresh(self.actions.api, "stalled measurements", 1)
            self.assertFalse(inv["occlusion"]["can_home"])
            self.assertNotIn("action=home", " ".join(review.context(self.host)))
        self.assertFalse(any(c[0] in ("side_view", "home") for c in self.calls))

    def test_invalid_measurement_does_not_trigger_motion_or_enter_inventory(self):
        self.things[0] = replace(self.things[0], center_xyz=(float("nan"), .1, .8))
        inv = self.actions.api.review.refresh(self.actions.api, "stalled measurements", "1")
        self.assertEqual(inv["visible_ids"], [2])
        self.assertFalse(any(c[0] in ("side_view", "home") for c in self.calls))

    def test_ambiguous_or_invalid_id_produces_no_advice_or_motion(self):
        self.things[0] = replace(self.things[0], seq=1, step=0)
        self.host.scene = SimpleNamespace(head_occluder=lambda key: self.fail("unexpected lookup"))
        review = self.actions.api.review
        review.ambiguous.add(1)
        for key in (1, "01", None, -1, True, "1.0", "2" * 200, []):
            inv = review.refresh(self.actions.api, "stalled measurements", key)
            self.assertNotIn("occlusion", inv)
        self.assertFalse(any(c[0] in ("side_view", "home") for c in self.calls))
