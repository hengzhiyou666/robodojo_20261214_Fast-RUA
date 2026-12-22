"""Synthetic identity, repair and task-scope checks, independent of simulator labels."""
from types import SimpleNamespace
from unittest import TestCase

from rua_harness.runtime.context_manager.object_memory import ObjectMemory, common_support_goal


class MemoryTests(TestCase):
    def setUp(self):
        self.memory = ObjectMemory()
        self.memory.enabled = True
        self.update({21: -.3, 13: .04, 35: .25})

    def update(self, positions, release=None, **kw):
        objects = {k: SimpleNamespace(center=(x, .1, .4), size=(.1, .1, .08)) for k, x in positions.items()}
        event = (SimpleNamespace(source=release[0], target=release[1], xy=(.04, .1)) if release else None)
        self.memory.update(objects, event, **kw)

    def test_goal_requires_explicit_common_support(self):
        for text in ("Nest all containers together into one complete, upright, stable stack.",
                     "Put the pieces in a single pile.", "Build one tower.", "Stack every part together."):
            self.assertTrue(common_support_goal(text), text)
        for text in (None, "Place one cube next to the stack.", "Nest the parts into two stacks.",
                     "Do not stack all items together.", "Do a handoff.\n## Scoring\nBuild one tower.",
                     "Place a part on the rack. Sort the other parts by color."):
            self.assertFalse(common_support_goal(text), text)

    def test_multiple_outlines_need_selection_and_a_disappearing_track_is_retained(self):
        self.update({41: .04, 42: .045, 35: .25}, (21, 13))
        self.assertIsNone(self.memory.destination)
        self.assertEqual(self.memory.sources, (35,))
        self.assertFalse(self.memory.rechecked)
        self.update({41: .04, 42: .045}, verified=42)
        self.assertEqual(self.memory.destination, 42)
        self.assertTrue(self.memory.pending)
        self.assertFalse(self.memory.sources)
        self.update({50: .04, 38: .251})
        self.assertEqual(self.memory.sources, (38,))
        self.assertEqual(self.memory.destination, 50)
        self.update({51: .04}, (38, 50))
        self.assertFalse(self.memory.pending)
        self.assertFalse(self.memory.rechecked)

    def test_same_site_repair_keeps_members_of_existing_group(self):
        self.update({13: .04, 48: .042, 35: .25}, (21, 13))
        self.update({13: .04, 48: .042, 35: .25}, verified=13, repair=True)
        self.assertFalse(self.memory.active)
        self.update({13: .04, 35: .25}, (48, 13))
        self.assertEqual(self.memory.sources, (35,))
        self.update({13: .04}, (35, 13))
        self.assertFalse(self.memory.pending)

    def test_displaced_measurement_waits_for_wide_reidentification(self):
        self.update({13: .04, 35: .25}, (21, 13))
        self.update({35: .31}, failed=True)
        self.assertEqual(self.memory.sources, ())
        self.assertTrue(self.memory.pending)
        self.update({13: .04, 35: .31}, survey=True)
        self.assertEqual(self.memory.sources, (35,))
        self.update({13: .04}, (35, 13))
        self.assertFalse(self.memory.pending)

    def test_a_displaced_group_member_can_be_retried(self):
        self.update({13: .04, 35: .25}, (21, 13))
        self.update({13: .04, 21: -.12}, (35, 13))
        self.assertTrue(self.memory.pending)
        self.assertEqual(self.memory.sources, (21,))

    def test_planning_failure_does_not_exchange_two_sources(self):
        self.update({13: .04, 35: .25, 63: -.4}, (21, 13))
        self.memory.select(35)
        self.update({13: .04, 63: -.4}, failed=True)
        self.assertFalse(self.memory.sources)
        self.update({13: .04, 56: .247, 63: -.4})
        self.assertEqual(self.memory.sources, (56,))
        self.assertIsNone(self.memory.side)
