from dataclasses import FrozenInstanceError
from unittest import TestCase

from rua_harness.runtime.finish_requirements import FinishRequirements, finish_requirements


class FinishRequirementsTests(TestCase):
    def test_full_finish_with_line_breaks_and_unrelated_scoring(self):
        text = ("## Description\nOnce all items are stable, FULLY open both\ngrippers and return both "
                "arms to their initial poses after completing the entire sequence.\n"
                "## Scoring\nReturning both arms to their initial poses is not required.")
        self.assertEqual(finish_requirements(text), FinishRequirements(home=True, open_grippers=True))

    def test_ignore_scoring_and_unspecified_actions(self):
        for text in (None, "", "Move the object.", "Return the item to its original position.",
                     "Finish holding the target.\n## Scoring\nFully open both grippers and return both arms home.",
                     "Wait for the opponent to open both grippers and return both arms to their initial poses."):
            with self.subTest(text=text):
                self.assertEqual(finish_requirements(text), FinishRequirements())

    def test_in_hand_finish_and_explicit_override(self):
        for text in ("Finish with the target still held in the gripper, without releasing it. "
                     "Returning both arms to their initial poses is not required.",
                     "Return both arms home. Do not return both arms home.",
                     "You do not need to return both arms to their initial poses.",
                     "Returning both arms home is not necessary.",
                     "Never open both grippers. No need to return both arms to their starting positions."):
            with self.subTest(text=text):
                self.assertEqual(finish_requirements(text), FinishRequirements(explicit_no_home=True))

    def test_open_without_return(self):
        text = ("Wait for the opponent to return its arm to its initial pose before beginning. "
                "Leave both grippers fully open. Returning both arms to their initial poses is not required.")
        self.assertEqual(finish_requirements(text), FinishRequirements(open_grippers=True, explicit_no_home=True))

    def test_turn_handoff_is_distinct_from_final_requirements(self):
        handoff = "Fully open both grippers and return both arms to their initial poses to hand over the turn."
        self.assertEqual(finish_requirements(handoff), FinishRequirements(handoff=True))
        text = (handoff + " Wait until the opponent has completed its move. Leave both grippers fully open "
                "after the final placement. Returning both arms to their initial poses is not required "
                "after the final placement.")
        self.assertEqual(finish_requirements(text),
                         FinishRequirements(open_grippers=True, handoff=True, explicit_no_home=True))

    def test_home_does_not_imply_an_open_command(self):
        result = finish_requirements("Return both arms to their initial poses.")
        self.assertEqual(result, FinishRequirements(home=True))
        with self.assertRaises(FrozenInstanceError):
            result.home = False
