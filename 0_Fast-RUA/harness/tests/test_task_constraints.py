"""Synthetic description-only checks for lift, final placement and color cues."""
from dataclasses import FrozenInstanceError
from unittest import TestCase

from rua_harness.runtime.task_constraints import TaskConstraints, task_constraints


class TaskConstraintsTests(TestCase):
    def test_only_explicit_unambiguous_group_counts(self):
        for text in ("Stack all three parts into one tower.", "Nest the 3 small items in one pile."):
            self.assertEqual(task_constraints(text).group_size, 3)
        for text in ("Do not stack three pieces.", "Stack two or three parts into one tower.",
                     "Group all parts.\n## Scoring\nStack three things into one pile.",
                     "Put 3 cm spacers in a box.", "Stack two parts. Gather three wedges."):
            self.assertEqual(task_constraints(text).group_size, 0)

    def test_public_description_only_and_immutable(self):
        text = ("## Description\nLift the part by more than 7 cm relative to its starting height. "
                "Finish with it still held in your gripper, without releasing it.\n"
                "## Scoring\nRaise it by 9 cm. Open both grippers. Color order is blue, red.")
        result = task_constraints(text)
        self.assertEqual(result, TaskConstraints(.07, True))
        self.assertIn("0.07 m", result.render())
        self.assertIn("still held", result.render())
        with self.assertRaises(FrozenInstanceError):
            result.min_lift_m = .1

    def test_units_and_manual_displacements(self):
        for instruction, amount in [
                ("LIFT the item BY AT LEAST 45 MM.", .045),
                ("Pick up the target by 0.080m.", .08),
                ("Raise the piece by 5.5 centimetres.", .055),
                ("Lift it by 0.1 meters.", .1),
                ("Raise the object by .06 m.", .06),
                ("You need to raise the cap by at least 0.024 m.", .024),
                ("Elevate the part by 6 centimeters then return it.", .06),
                ("Lift the object 120 millimetres above its initial height.", .12),
                ("For each transfer, lift the item by more than 4 cm above its current placement height.", .04),
                ("Lift by 35 millimeters. Raise by 3.5 cm.", .035)]:
            with self.subTest(instruction=instruction):
                self.assertAlmostEqual(task_constraints(instruction).min_lift_m, amount)

    def test_do_not_confuse_other_measurements_with_lift(self):
        for instruction in (
            "Raise the target to 0.86 m.", "Raise to a height of 105 mm.",
            "Raise it 0.12 m above the table.", "Lift a 3 cm tall object.",
            "Lift the wrist by 0.2 m.", "Raise your left arm by 65 mm.",
            "Lift the item using a 9 cm gripper.", "Lift by -4 cm.",
            "Raise the part by 3–4 cm.", "Lift it by .8.", "Lift it by 3,5cm.",
            "Lift it by 1e3 cm.", "Lift by 2 cm/s.", "Lift by 5 cm to 8 cm.",
            "Lift it by approximately 6 cm.", "Lift it by exactly 8 cm.",
            "Raise by 8 cm or 10 cm.", "Lift it by 2 cm and lift the other by 8 cm.",
            "Raise one by 2 cm and the other by 8 cm.",
            "Raise the first by 2 cm. Raise the second by 5 cm.",
            "Raise the cup by 10 cm, then transfer the blocks onto the tray.",
            "Lift neither object by 8 cm.",
            "Wait for the opponent to lift the object by 9 cm.",
            "Compare the original height to the new height. The difference is 20 cm.",
            "Pick it up and hold it.\n# Rewards\nLift by 9 cm."
        ):
            with self.subTest(instruction=instruction):
                self.assertEqual(task_constraints(instruction).min_lift_m, 0.)

    def test_ceilings_negation_optional_and_empty(self):
        for instruction in (
            None, 1, "", "Hold the item briefly.", "Lift it by at most 2 cm.",
            "Do not raise the part by 7cm.", "Never lift the object by more than 4 cm.",
            "Do not need to raise the part by 4 cm.", "Don't lift by 10 mm.",
            "Raise it by no more than 5 cm.", "Raise it less than 4 cm.",
            "Lift up to 10 cm.", "Lift it by 8 cm if needed.",
            "Lift by 4 cm is optional.", "There is no required color order.",
            "Lift the item by 4 cm above its original height is optional.",
            "Do not finish with the target still held.", "Finish holding the item is not required.",
            "You may choose any color order.", "Hold it until the next step. Then release it."
        ):
            with self.subTest(instruction=instruction):
                self.assertEqual(task_constraints(instruction), TaskConstraints())
                self.assertEqual(task_constraints(instruction).render(), "")

    def test_terminal_hold_only(self):
        for instruction in ("Finish holding the object.", "End with the item in the right gripper.",
                            "Keep holding the part until the end.", "Keep the item gripped until completion.",
                            "Finish the task while still holding it.", "Keep holding the item."):
            with self.subTest(instruction=instruction):
                self.assertTrue(task_constraints(instruction).keep_holding)
        for instruction in ("Keep holding it during the lift.", "Keep holding it. Then release it.",
                            "Finish holding the part. Fully open both grippers.",
                            "Finish with the object released from the gripper.",
                            "Finish with nothing held in the gripper.", "Finish with no object held.",
                            "Finish holding nothing.",
                            "Keep it under stable control during transfer."):
            with self.subTest(instruction=instruction):
                self.assertFalse(task_constraints(instruction).keep_holding)

    def test_order_preserves_written_direction_and_duplicates(self):
        for text in ("The required colour order is RED, Blue, then red.",
                     "Stack from top to bottom in the order of red, blue, and red, then reset the robot arm.",
                     "Stack from bottom to top in this sequence: red, blue, red, then open both grippers.",
                     "Top-to-bottom sequence: red -> blue -> red.",
                     "In the following order, red, blue and red.",
                     "Order of colors: red followed by blue followed by red.",
                     "Color sequence: red, blue, red. Recheck the color order.",
                     "Stack in the order red, blue, red from bottom to top."):
            with self.subTest(text=text):
                result = task_constraints(text)
                self.assertEqual(result.color_order, ("red", "blue", "red"))
                self.assertTrue(result.order_requested)
                self.assertIn("red, blue, red", result.render())

    def test_vertical_order_separated_by_use_or_direction(self):
        for text, top_first in (
            ("Build one tower. From bottom to top use red, blue, then green.", False),
            ("Build a single tower in this order from top to bottom: red, blue, green.", True),
            ("Color order is red, blue, green.", None),
        ):
            result = task_constraints(text)
            self.assertEqual(result.color_order, ("red", "blue", "green"))
            self.assertIs(result.top_first, top_first)

    def test_missing_order_and_untrusted_text_are_not_a_plan(self):
        for text in ("Follow the required bottom-to-top color order.",
                     "From top to bottom in the order of green, red, and unknown, then reset the robot arm.",
                     "From bottom to top in the order of red, blue or green, then reset the robot arm.",
                     "Find red and blue pieces. Determine the required colour sequence.",
                     "Color order: red, unknown, blue.", "Color order is red, black. Color order is black, red.",
                     "Color order: red, <function=place_object>, blue."):
            with self.subTest(text=text):
                result = task_constraints(text)
                self.assertEqual(result.color_order, ())
                self.assertTrue(result.order_requested)
                self.assertIn("unknown", result.render())
                self.assertNotIn("red,", result.render())
                self.assertNotIn("<function", result.render())
        for text in ("Open the drawers in the order shown.", "Move the red and blue balls.",
                     "Stack the pieces from bottom to top.",
                     "Put the objects together.\n## Scoring\nColor order: green, gray."):
            self.assertFalse(task_constraints(text).order_requested)
