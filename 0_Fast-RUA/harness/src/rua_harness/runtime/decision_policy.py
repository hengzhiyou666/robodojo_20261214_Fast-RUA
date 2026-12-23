"""Presentation of decisions. Never authorize a tool, alter a goal or dispatch motion."""
from __future__ import annotations

from enum import Enum


class DecisionProfile(str, Enum):
    GUIDED = "guided"
    LEAN = "lean"

    @property
    def guided(self):
        return self is DecisionProfile.GUIDED

    @property
    def prompt_variant(self):
        return None if self.guided else self.value

    def hints(self, actions):
        if not self.guided:
            # An invalid call still gets feedback from the schema validator.
            return dict(recovery=actions.protocol_hint)
        return dict(recovery=actions.guidance, transfer_hint=actions.transfer_hint,
                    review_hint=actions.review_hint, next_step=actions.next_step)

    def present(self, actions, available):
        """Rank only already authorized actions. Lean keeps declaration order."""
        if not self.guided:
            return available
        if actions.session.manipulation.carries:
            priority = {"verify_grasp", "place_object", "align_and_insert", "recover"}
        elif actions.review_due:
            priority = {"verify_placement"} if actions.unfinished_group else {"finish"}
        elif actions.search_required:
            priority = {"find_objects", "scan_scene", "measure_object"}
        elif actions.transfer_ready:
            priority = {"pick_and_place"}
        elif actions.loop.measure_paused:
            priority = {"scan_scene", "pick_and_place", "inspect_object", "pick_object", "recover"}
        elif actions.loop.restricted:
            priority = {"scan_scene", "inspect_object", "measure_object", "find_objects", "observe_scene"}
        elif actions.session.host._things():
            priority = {"pick_and_place", "inspect_object", "pick_object"}
        else:
            priority = {"find_objects", "scan_scene", "observe_scene"}
        return sorted(available, key=lambda item: item["function"]["name"] not in priority)
