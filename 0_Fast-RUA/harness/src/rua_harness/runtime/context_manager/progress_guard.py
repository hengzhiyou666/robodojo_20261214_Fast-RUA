"""Limit unproductive observation cycles during an active transfer goal."""
from __future__ import annotations

from collections import deque
from collections.abc import Hashable, Iterable

from .task_progress import _id


_VIEWS = ("scan_scene", "observe_scene")
_TARGETED = ("inspect_object", "measure_object")


def _view_key(name, args):
    """Retain only the view type, measured ID and requested wrist."""
    if name in _VIEWS:
        return name
    if name not in _TARGETED or not isinstance(args, dict):
        return None
    target = _id(args.get("object_id"))
    arm = args.get("arm", "auto") if name == "inspect_object" else "auto"
    if target is None or arm not in ("auto", "left", "right"):
        return None
    return name, target, arm


class ProgressGuard:
    """Track semantic progress within one pending transfer, across tools.

    Call only for an active goal. Supply stable evidence keys for objects or
    relations seen in this phase. Frame numbers, pixels and camera positions
    are intentionally absent. A temporary occlusion must not make the same
    evidence count a second time. The caller owns safe termination checks.
    """

    WARN_AFTER = 3
    PAUSE_AFTER = 4
    STOP_AFTER = 12

    def __init__(self):
        self._seen: set[Hashable] = set()
        self._recent = deque(maxlen=6)
        self.reset()

    def reset(self):
        self._seen.clear()
        self._checked = False
        self._recent.clear()
        self.stalled = 0

    def record(self, name, args, error, *, carrying: bool, released: bool,
               evidence: Iterable[Hashable], checked: bool):
        """Count each attempted decision, even a non-executed tool call."""
        if carrying or released:
            # A physical state transition survives errors in subsequent retreat.
            self.reset()
        keys = set(evidence)
        changed = bool(keys - self._seen) or (checked and not self._checked)
        if not error or carrying or released:
            self._seen.update(keys)
            self._checked |= checked
            if carrying or released or changed:
                self.stalled = 0
                self._recent.clear()
                return

        self.stalled += 1
        # Rejected attempts age out an existing pause. They must not keep an
        # otherwise legal view blocked indefinitely or fabricate a new one.
        rejected = error and error.startswith(("Invalid arguments:", "Invalid call:", "NotExecuted:"))
        self._recent.append(None if rejected else _view_key(name, args))

    def _repeated(self, key):
        return key is not None and self.stalled >= self.PAUSE_AFTER and self._recent.count(key) >= 2

    @property
    def paused(self) -> set[str]:
        return {name for name in _VIEWS if self._repeated(name)}

    def reject(self, name, args) -> str:
        if self._repeated(_view_key(name, args)):
            return "Repeated view paused. Continue the pending transfer or change the search or wrist."
        return ""

    @property
    def should_stop(self) -> bool:
        """Suggest partial completion. Never report success or issue a motion."""
        return self.stalled >= self.STOP_AFTER

    @property
    def hint(self) -> str:
        if self.should_stop:
            return "No new evidence after repeated attempts. Preserve partial work if safe."
        if self.stalled >= self.WARN_AFTER:
            return ("No new evidence. Continue the pending transfer with pick_and_place if measured. "
                    "If uncertain, change wrist or search with find_objects.")
        return ""
