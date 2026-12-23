"""Renderer checks with small independent geometric fixtures."""
from dataclasses import dataclass, replace
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from sft_qwen35_4b.curriculum.world import render


@dataclass
class Part:
    id: int
    color: str
    x: float
    y: float
    shape: str = "box"
    size: tuple = (.055, .054, .040)
    yaw: float = 0.
    z: float = 0.


def scene(*objects, held=None, occluder=None):
    return SimpleNamespace(objects=objects, held=held, occluder=occluder)


class TabletopRenderingTests(TestCase):
    def test_render_reflects_color_and_stack_and_masks_do_not_overlap(self):
        parts = [
            Part(11, "yellow", -.05, .29),
            Part(42, "red", -.05, .29, size=(.035, .035, .035), z=.04),
            Part(53, "blue", .15, .32, "sphere", size=(.043, .043, .043))
        ]
        state = scene(*parts)
        image, masks = render(state, 915, with_masks=True)
        self.assertEqual(image.shape, (252, 336, 3))
        self.assertEqual(image.dtype, np.uint8)
        self.assertTrue(all(m.dtype == bool and m.sum() > 60 for m in masks.values()))
        self.assertLessEqual(np.stack(list(masks.values())).sum(axis=0).max(), 1)
        red = np.median(image[masks[42]], axis=0)
        blue = np.median(image[masks[53]], axis=0)
        self.assertGreater(red[0], 2. * red[2])
        self.assertGreater(blue[2], 2. * blue[0])
        _, unstacked = render(scene(parts[0], replace(parts[1], x=.06, z=0.), parts[2]),
                              915, with_masks=True)
        self.assertGreater(unstacked[11].sum(), masks[11].sum())

    def test_occlusion_does_not_hide_nearby_part_and_reacquisition_has_no_id_overlay(self):
        target, neighbor = Part(7, "orange", -.15, .28), Part(17, "cyan", .16, .27)
        original, both = render(scene(target, neighbor), 174, with_masks=True)
        _, occluded = render(scene(target, neighbor, occluder=7), 174, with_masks=True)
        self.assertGreater(both[7].sum(), 100)
        self.assertLess(occluded[7].sum(), .12 * both[7].sum())
        self.assertGreater(occluded[17].sum(), .90 * both[17].sum())
        self.assertTrue(np.array_equal(original, render(scene(replace(target, id=19), neighbor), 174)))
        self.assertFalse(np.array_equal(original, render(scene(target, neighbor), 175)))

    def test_a_wrist_can_view_the_same_obstruction_from_another_angle(self):
        state = scene(Part(8, "red", 0., .275), occluder=8)
        _, head = render(state, 111, with_masks=True)
        image, side = render(state, 111, camera="left_wrist", focus_id=8, with_masks=True)
        self.assertGreater(side[8].sum(), 120)
        self.assertGreater(side[8].sum(), head[8].sum())
        self.assertTrue(np.array_equal(image, render(state, 111, camera="left_wrist", focus_id=8)))

    def test_held_object_is_drawn_above_table_with_gripper_and_hollow_shapes_have_floors(self):
        support = Part(12, "green", -.015, .275, "bowl", size=(.117, .108, .049))
        ball = Part(13, "yellow", -.015, .275, "sphere", size=(.034, .034, .034), z=.01)
        _, resting = render(scene(support, ball), 2604, camera="right_wrist", focus_id=12, with_masks=True)
        lifted = replace(ball, z=.11)
        with_jaws, grasped = render(scene(support, lifted, held=13), 2604,
                                    camera="right_wrist", focus_id=12, with_masks=True)
        floating = render(scene(support, lifted), 2604, camera="right_wrist", focus_id=12)
        self.assertFalse(np.array_equal(with_jaws, floating))
        self.assertGreater(resting[13].sum(), 60)
        self.assertGreater(grasped[13].sum(), 60)
        self.assertLess(np.nonzero(grasped[13])[0].mean(), np.nonzero(resting[13])[0].mean())

    def test_tool_category_profiles_are_distinct_and_missed_grip_leaves_item_on_table(self):
        part = Part(4, "blue", .05, .29, size=(.072, .046, .071))
        profiles = []
        for shape in ("bottle", "spool", "marker", "key"):
            state = scene(replace(part, shape=shape))
            _, masks = render(state, 205, camera="left_wrist", focus_id=4, with_masks=True)
            self.assertGreater(masks[4].sum(), 200)
            profiles.append(masks[4].tobytes())
        self.assertEqual(len(set(profiles)), 4)
        normal = scene(part)
        miss = scene(part)
        miss.grip, miss.focus_id, miss.arm = "miss", part.id, "left"
        normal_image, normal_mask = render(normal, 265, camera="left_wrist", focus_id=part.id, with_masks=True)
        miss_image, miss_mask = render(miss, 265, camera="left_wrist", with_masks=True)
        self.assertGreater(miss_mask[4].sum(), .65 * normal_mask[4].sum())
        self.assertFalse(np.array_equal(normal_image, miss_image))
