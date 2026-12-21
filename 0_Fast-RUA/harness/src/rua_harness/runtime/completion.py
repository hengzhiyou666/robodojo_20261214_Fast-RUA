"""Apply only the end posture requested in the public task description."""
from __future__ import annotations

from dataclasses import asdict

from ..kernel.host import CallFailed, Stop
from ..xpl.return_home import at_home, return_arm_home
from ..xpl.scene_review import _finite
from .finish_requirements import finish_requirements


def _opened(hand):
    # Require the fully-open command as well as measured travel.
    return hand.goal >= .99 and hand.gripper >= .95


def _valid_hand(hand):
    for name, size in (("at", 3), ("angles", 3), ("joints", 6)):
        values = getattr(hand, name, None)
        if not isinstance(values, (tuple, list)) or len(values) != size or not all(map(_finite, values)):
            return False
    return (getattr(hand, "holding", None) is False
            and all(_finite(x) and 0 <= x <= 1 for x in
                    (getattr(hand, "goal", None), getattr(hand, "gripper", None)))
            and all(_finite(x) and x >= 0 for x in
                    (getattr(hand, "home_dist_m", None), getattr(hand, "home_turn_deg", None))))


class CompletionManager:
    """No task inference or success estimate. The evaluator owns the verdict."""

    def __init__(self, session, dispatch, event):
        self.session = session
        self.dispatch = dispatch
        self.event = event
        self.requirements = finish_requirements(getattr(session, "instruction", None))
        self.last = None

    def _check_live(self):
        if self.session.over:
            raise Stop("Episode ended during final positioning.")
        if self.session.manipulation.carries:
            raise CallFailed("NotExecuted", "Active or interrupted grasp. Inspect the load before finishing.")

    def _hands(self):
        self._check_live()
        arms = self.dispatch("state", (), {}).arms
        self._check_live()
        for arm in self.session.host.rig.arms:
            hand = arms.get(arm)
            if not _valid_hand(hand):
                raise CallFailed("NotExecuted", f"Check {arm} hand and pose before finishing.")
            # An intermediate finger position may be a jam or a manual pinch.
            # Only a fully closed miss or a confirmed open hand is safe.
            model = self.session.host.rig.gripper
            if not ((hand.goal <= .05 and hand.gripper <= model.closed)
                    or (hand.goal >= model.jammed and hand.gripper >= model.jammed)):
                raise CallFailed("NotExecuted", f"Uncertain {arm} opening. Check the hand before finishing.")
        return arms

    def _position(self, record):
        req = self.requirements
        if not (req.home or req.open_grippers):
            return "preserved"
        arms = self.session.host.rig.arms
        hands = self._hands()
        if req.open_grippers:
            for arm in arms:
                if _opened(hands[arm]):
                    continue
                self.event(dict(kind="final_open", arm=arm))
                self.dispatch("gripper", (arm, "open"), {})
                hands = self._hands()
                if not _opened(hands[arm]):
                    raise CallFailed("Blocked", f"{arm} did not fully open.")
                record["opened"].append(arm)
        if req.home:
            for arm in arms:
                if at_home(hands[arm]):
                    continue
                if not all(_opened(hands[a]) for a in arms):
                    raise CallFailed("NotExecuted", "Return requires both hands confirmed open and empty.")
                self.event(dict(kind="final_return", arm=arm))
                return_arm_home(self.session, self.dispatch, arm)
                hands = self._hands()
                if not at_home(hands[arm]):
                    raise CallFailed("Blocked", f"{arm} did not reach its initial pose.")
                record["returned"].append(arm)

        record["hands"] = {a: dict(opening=hands[a].gripper, distance_m=hands[a].home_dist_m,
                                 turn_deg=hands[a].home_turn_deg) for a in arms}
        if any((req.home and not at_home(hands[a])) or
               (req.open_grippers and not _opened(hands[a])) for a in arms):
            raise CallFailed("Blocked", "Final hand or pose verification failed.")
        return "posture_verified"

    def run(self, trigger):
        """Perform a bounded terminal check before the bridge stops accepting motion."""
        record = dict(trigger=trigger, requirements=asdict(self.requirements), opened=[], returned=[])
        try:
            record["status"] = "episode_over" if self.session.over else self._position(record)
        except Stop:
            # The simulator can stop on the command that satisfied the task.
            record["status"] = "episode_over"
        except CallFailed as exc:
            record.update(status="blocked", reason=str(exc), error=exc.kind)
        self.last = record
        self.event(dict(kind="final_posture", **record))
        return record
