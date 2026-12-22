"""Bound repeated decisions with no new public evidence, across tools."""
from __future__ import annotations

from collections import deque
from collections.abc import Hashable, Iterable

from ..task_constraints import TaskConstraints
from .object_memory import Footprint
from .task_progress import _id


_VIEWS = ("scan_scene", "observe_scene")
_TARGETED = ("inspect_object", "measure_object")
_PICKS = ("pick_object", "pick_and_place")


class ProgressGuard:
    """Track changes from the first decision through each manipulation phase.

    A fresh frame, camera motion or a new ID for the same object is insufficient.
    A temporary occlusion must not make evidence count a second time. The caller
    owns safe termination checks and the separate memory of completed work.
    """

    WARN_AFTER = 3
    PAUSE_AFTER = 4
    STOP_AFTER = 12

    def __init__(self, constraints: TaskConstraints = TaskConstraints()):
        self.constraints = constraints
        self._seen: set[Hashable] = set()
        self._recent = deque(maxlen=6)
        self._tracks: list[Footprint] = []
        self._aliases: dict[int, int] = {}
        self.reset()

    def reset(self):
        self._seen.clear()
        self._checked = False
        self._recent.clear()
        self._tracks.clear()
        self._aliases.clear()
        self.stalled = 0

    def observations(self, objects, visible_ids):
        """Associate only current validated measurements. Never select a target."""
        evidence = set()
        for obj in objects:
            if obj.id not in visible_ids:
                continue
            footprint = Footprint.read(obj)
            track = next((i for i, seen in enumerate(self._tracks) if seen.matches(footprint)), None)
            if track is None:
                track = len(self._tracks)
                self._tracks.append(footprint)
            # Negative keys cannot collide with actual object IDs.
            self._aliases[obj.id] = -1 - track
            evidence.add(("object", track))
            if not getattr(obj, "warning", None):
                evidence.add(("clear", track))
            for view in getattr(obj, "views", ()):
                if view in ("head", "left_wrist", "right_wrist"):
                    evidence.add((view, track))
        return evidence

    def attempt(self, name, args):
        """Normalize public tool and Python requests without retaining generated text."""
        if name in _VIEWS:
            return name
        if name not in (*_TARGETED, *_PICKS) or not isinstance(args, dict):
            return None
        pick = name in _PICKS
        target = _id(args.get("source_id" if pick else "object_id"))
        arm = args.get("arm", "auto") if name != "measure_object" else "auto"
        if target is None or arm not in ("auto", "left", "right"):
            return None
        key = name, self._aliases.get(target, target), arm
        if not pick:
            return key
        mode = args.get("grasp_mode", "auto")
        destination = _id(args.get("destination_id"))
        try:
            height = round(self.constraints.lift_m(args.get("lift_height_m")), 3)
        except ValueError:
            return None
        if mode in ("auto", "pinch", "rim"):
            return (*key, mode, self._aliases.get(destination, destination), height)
        return None

    def record(self, name, args, error, *, carrying: bool, released: bool,
               evidence: Iterable[Hashable], checked: bool, attempts=()):
        """Count each attempted decision once, including a multi-call cell."""
        if carrying or released:
            # A physical state transition survives errors in subsequent retreat.
            # Keep spatial IDs consistent with the already collected observations.
            self._seen.clear()
            self._checked = False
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
        # Rejected attempts age out an existing pause. A real preflight
        # failure may also say NotExecuted, so distinguish our own refusals.
        rejected = error and error.startswith(("Invalid arguments:", "Invalid call:", "NotExecuted: paused",
                                               "NotExecuted: Repeated", "NotExecuted: Measurement paused"))
        keys = set(attempts)
        if key := self.attempt(name, args):
            keys.add(key)
        self._recent.append(set() if rejected else keys)

    def _repeated(self, key):
        return (key is not None and self.stalled >= self.PAUSE_AFTER
                and sum(key in turn for turn in self._recent) >= 2)

    @property
    def paused(self) -> set[str]:
        return {name for name in _VIEWS if self._repeated(name)}

    def reject(self, name, args) -> str:
        if self._repeated(self.attempt(name, args)):
            if name in _PICKS:
                return "Repeated grasp paused. Check the target and clearance, then change arm, view or grasp mode."
            return "Repeated view paused. Use new evidence, change wrist or search with find_objects."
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
            return ("No new evidence. Check tool parameters and change search, wrist or grasp strategy. "
                    "Use pick_and_place only for a requested transfer with measured targets.")
        return ""
