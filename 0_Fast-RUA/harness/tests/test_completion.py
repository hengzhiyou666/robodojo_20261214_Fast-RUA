"""Final posture decisions with changing hand feedback and no simulator."""
from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from rua_harness.kernel.host import CallFailed, Stop
from rua_harness.motion.rig import ROBODOJO
from rua_harness.robot.results import ArmStatus, Status
from rua_harness.runtime.completion import CompletionManager


_RETURN = "Fully open both grippers and return both arms to their initial poses."


class CompletionTests(TestCase):
    def setUp(self):
        self.events, self.moves = [], []
        self.session = SimpleNamespace(host=SimpleNamespace(rig=ROBODOJO), over=False,
                                       instruction=_RETURN, manipulation=SimpleNamespace(carries={}))
        self.hands = {
            a: ArmStatus(a, (x, -.3, 1.1), (-23., 35., 0.), 1., 1., False, (0.,) * 6, .23, 41.)
            for a, x in (("left", -.4), ("right", .4))
        }
        self.on_open = self.opened
        self.on_return = self.arrived
        home = patch("rua_harness.runtime.completion.return_arm_home", side_effect=self.return_arm)
        home.start()
        self.addCleanup(home.stop)

    def dispatch(self, name, args, kwargs):
        if name == "state":
            # Old observations must stay immutable when a later command changes either hand.
            return Status(16, None, {a: replace(hand) for a, hand in self.hands.items()})
        self.assertEqual(name, "gripper")
        arm, opening = args
        self.assertEqual(opening, "open")
        self.moves.append(("open", arm))
        self.on_open(arm)

    def return_arm(self, session, dispatch, arm):
        self.assertIs(session, self.session)
        self.moves.append(("return", arm))
        self.on_return(arm)

    def opened(self, arm):
        self.hands[arm] = replace(self.hands[arm], goal=1., gripper=1.)

    def arrived(self, arm):
        self.hands[arm] = replace(self.hands[arm], home_dist_m=.002, home_turn_deg=.6)

    def empty_close(self, arm):
        self.hands[arm] = replace(self.hands[arm], goal=0., gripper=.003)

    def finish(self, expected="posture_verified"):
        manager = CompletionManager(self.session, self.dispatch, self.events.append)
        record = manager.run("finish")
        self.assertEqual(record["status"], expected, record)
        self.assertEqual(manager.last, record)
        self.assertEqual(self.events[-1], dict(kind="final_posture", **record))
        self.assertNotIn("success", record)
        return record

    def test_held_finish_preserves_active_grasp_and_both_poses(self):
        self.session.instruction = ("Keep the target in the gripper without releasing it. "
                                    "Returning both arms to their initial poses is not required.")
        self.hands["left"] = replace(self.hands["left"], holding=True, gripper=.3, goal=0.)
        carry = self.session.manipulation.carries["left"] = object()
        self.finish("preserved")
        self.assertIs(self.session.manipulation.carries["left"], carry)
        self.assertFalse(self.moves)

    def test_handoff_does_not_impose_return_after_final_placement(self):
        self.session.instruction = ("Fully open both grippers and return both arms to their initial poses "
                                    "to hand over the turn. Leave both grippers fully open after the final "
                                    "placement. Returning both arms to their initial poses is not required "
                                    "after the final placement.")
        self.empty_close("right")
        record = self.finish()
        self.assertEqual(record["opened"], ["right"])
        self.assertEqual(record["returned"], [])
        self.assertEqual(self.moves, [("open", "right")])

    def test_both_empty_closed_hands_open_before_return_and_repeat_needs_no_motion(self):
        for arm in self.hands:
            self.empty_close(arm)
        manager = CompletionManager(self.session, self.dispatch, self.events.append)
        record = manager.run("turn_limit")
        self.assertEqual(record["status"], "posture_verified")
        self.assertEqual(record["trigger"], "turn_limit")
        self.assertEqual(record["opened"], ["left", "right"])
        self.assertEqual(record["returned"], ["left", "right"])
        self.assertEqual(record["hands"]["right"]["turn_deg"], .6)
        self.assertEqual(manager.run("finish")["status"], "posture_verified")
        self.assertEqual(self.moves, [("open", "left"), ("open", "right"),
                                      ("return", "left"), ("return", "right")])

    def test_only_displaced_arm_moves(self):
        self.arrived("left")
        self.assertEqual(self.finish()["returned"], ["right"])
        self.assertEqual(self.moves, [("return", "right")])

    def test_one_unsafe_hand_blocks_even_opening_the_other_hand(self):
        self.empty_close("left")
        original = self.hands["right"]
        for fields in (dict(holding=True), dict(holding=None), dict(gripper=.4), dict(goal=.5),
                       dict(goal=0., gripper=.1), dict(goal=1.1), dict(gripper=-.1),
                       dict(home_dist_m=-.2), dict(home_turn_deg=float("inf")),
                       dict(at=(0., 0., float("nan"))), dict(joints=(0.,) * 5 + (None,)),
                       dict(angles=()), dict(joints=None), dict(at=(0., 0.))):
            with self.subTest(fields=fields):
                self.hands["right"] = replace(original, **fields)
                self.assertEqual(self.finish("blocked")["error"], "NotExecuted")
                self.assertFalse(self.moves)

    def test_missing_hand_or_interrupted_release_prevents_motion(self):
        self.session.manipulation.carries["right"] = SimpleNamespace(opening=True)
        self.finish("blocked")
        self.assertIn("right", self.session.manipulation.carries)
        self.session.manipulation.carries.clear()
        del self.hands["right"]
        self.finish("blocked")
        self.assertFalse(self.moves)

    def test_failed_open_is_detected_before_the_next_command(self):
        self.empty_close("left")
        self.empty_close("right")
        self.on_open = lambda arm: None
        self.assertEqual(self.finish("blocked")["opened"], [])
        self.assertEqual(self.moves, [("open", "left")])

    def test_feedback_about_other_hand_stops_return(self):
        def disturb_other_hand(arm):
            self.arrived(arm)
            self.hands["right"] = replace(self.hands["right"], holding=None)

        self.on_return = disturb_other_hand
        self.finish("blocked")
        self.assertEqual(self.moves, [("return", "left")])

    def test_first_return_must_be_verified_before_moving_on(self):
        self.on_return = lambda arm: None
        self.assertEqual(self.finish("blocked")["returned"], [])
        self.assertEqual(self.moves, [("return", "left")])

    def test_last_check_detects_drift_of_previously_returned_arm(self):
        def disturb_first_arm(arm):
            self.arrived(arm)
            if arm == "right":
                self.hands["left"] = replace(self.hands["left"], home_turn_deg=10.)

        self.on_return = disturb_first_arm
        self.assertEqual(self.finish("blocked")["error"], "Blocked")
        self.assertEqual(self.moves, [("return", "left"), ("return", "right")])

    def test_return_failure_preserves_first_confirmed_return(self):
        def blocked(arm):
            if arm == "right":
                raise CallFailed("NotExecuted", "No clear path.")
            self.arrived(arm)

        self.on_return = blocked
        record = self.finish("blocked")
        self.assertEqual(record["returned"], ["left"])
        self.assertEqual(record["error"], "NotExecuted")
        self.assertEqual(record["reason"], "No clear path.")
        self.assertEqual(self.moves, [("return", "left"), ("return", "right")])

    def test_terminal_signal_stops_commands_without_inventing_a_verdict(self):
        def stop(arm):
            self.session.over = True
            raise Stop("Terminal observation")

        self.on_return = stop
        record = self.finish("episode_over")
        self.assertNotIn("error", record)
        self.assertFalse(record["returned"])
        self.finish("episode_over")
        self.assertEqual(self.moves, [("return", "left")])
