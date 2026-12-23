"""Grounding checks for the procedural curriculum, without a model or simulator."""

from collections import Counter
from itertools import islice
from math import isclose
import unittest

from rua_harness.runtime.context_manager.object_memory import common_support_goal
from rua_harness.runtime.task_constraints import task_constraints
from rua_harness.xpl.object_tools import _validate

from .scenarios import episodes, observed_objects


class ScenarioTests(unittest.TestCase):
    def test_repeatable_scenes_with_disjoint_split_seeds(self):
        train = list(islice(episodes(42, "train"), 96))
        self.assertEqual(train, list(islice(episodes(42, "train"), 96)))
        val = list(islice(episodes(42, "val"), 96))
        self.assertTrue({episode.scene_seed for episode in train}.isdisjoint(
            {episode.scene_seed for episode in val}))
        self.assertEqual({ep.family for ep in train}, {ep.family for ep in val})

    def test_every_teacher_tool_is_legal_and_ids_are_grounded(self):
        tools = Counter()
        for episode in islice(episodes(42, "train"), 280):
            previous = episode.initial
            for decision in episode.decisions:
                self.assertEqual(previous, decision.before)
                previous = decision.after
                if not decision.supervise:
                    self.assertIsNotNone(decision.error)
                    continue
                tools[decision.tool] += 1
                if decision.tool == "finish":
                    continue
                self.assertEqual(_validate(decision.tool, decision.args), decision.args)
                for arg, value in decision.args.items():
                    if arg.endswith("_id"):
                        self.assertIn(value, decision.before.known)
                        self.assertNotIn(value, decision.before.missing)
                        if decision.tool not in ("inspect_object", "measure_object"):
                            self.assertNotIn(value, decision.before.stale)
                if decision.tool in ("place_object", "align_and_insert"):
                    self.assertEqual(decision.before.grip, "confirmed")
                    self.assertEqual(decision.args["arm"], decision.before.arm)
        self.assertEqual(set(tools), {
            "align_and_insert", "contact_move", "find_objects", "finish", "inspect_object",
            "measure_object", "observe_scene", "pick_and_place", "pick_object", "place_object",
            "recover", "scan_scene", "verify_grasp", "verify_placement",
        })

    def test_ordered_stack_contacts_and_final_review_match_instruction(self):
        for episode in islice(episodes(42, "train"), 280):
            if episode.family != "ordered_tower":
                continue
            constraints = task_constraints(episode.instruction)
            self.assertTrue(common_support_goal(episode.instruction))
            self.assertIsNotNone(constraints.top_first)
            finish = episode.decisions[-1]
            objects = {o.id: o for o in finish.before.objects}
            base, = observed_objects(finish.before)
            layer = objects[base.id]
            colors = [layer.color]
            self.assertEqual(layer.z, 0)
            while children := [obj for obj in objects.values() if obj.support == layer.id]:
                upper, = children
                self.assertTrue(isclose(upper.z, layer.top))
                self.assertEqual(upper.xy, layer.xy)
                layer = upper
                colors.append(layer.color)
            if constraints.top_first:
                colors.reverse()
            self.assertEqual(tuple(colors), constraints.color_order)
            self.assertTrue(finish.before.scan_complete and finish.before.placement_verified)
            self.assertLess(finish.before.last_release["seq"], finish.before.seq)
            self.assertTrue(finish.after.homed)
            self.assertIsNone(finish.after.held)

    def test_redetection_requires_new_measurement(self):
        count = 0
        for episode in islice(episodes(103, "val"), 210):
            for decision in episode.decisions:
                if (decision.tool != "scan_scene"
                        or decision.before.occluder not in decision.before.missing):
                    continue
                count += 1
                missing = decision.before.occluder
                old = next(obj for obj in decision.before.objects if obj.id == missing)
                self.assertNotIn(missing, {obj.id for obj in observed_objects(decision.before)})
                replacement, = [obj for obj in observed_objects(decision.after) if obj.xy == old.xy]
                self.assertNotEqual(replacement.id, old.id)
                self.assertEqual(replacement.color, old.color)
                self.assertNotIn(old.id, {obj.id for obj in observed_objects(decision.after)})
        self.assertGreater(count, 15)

    def test_lift_finish_preserves_verified_object_and_minimum_displacement(self):
        for episode in islice(episodes(42, "train"), 140):
            if episode.family != "lift":
                continue
            constraints = task_constraints(episode.instruction)
            finish = episode.decisions[-1]
            self.assertGreater(constraints.min_lift_m, 0)
            self.assertTrue(constraints.keep_holding)
            self.assertEqual(finish.before.held, finish.after.held)
            self.assertEqual(finish.after.grip, "confirmed")
            obj, = [o for o in finish.after.objects if o.id == finish.after.held]
            self.assertGreaterEqual(obj.z, constraints.min_lift_m)
            self.assertFalse(finish.after.homed)


if __name__ == "__main__":
    unittest.main()
