"""Bound repeated decisions with no new public evidence, across tools."""
from __future__ import annotations

from collections import deque
from collections.abc import Hashable, Iterable
from typing import NamedTuple

import numpy as np

from ...robot.results import Mask, Thing
from ..task_constraints import TaskConstraints
from ..tool_feedback import DISTINCT_TARGETS
from .object_memory import Footprint
from .task_progress import _id


_VIEWS = ("scan_scene", "observe_scene")
_TARGETED = ("inspect_object", "measure_object")
_PICKS = ("pick_object", "pick_and_place")
_SELF_PAIR = "same_transfer_id"


class _Transfer(NamedTuple):
    """Both public pick tools plan the same transfer before closing."""
    source: int
    destination: int
    arm: str
    mode: str
    height: float
    relation: str
    orientation: str


def _self_pair(name, args):
    if name not in _PICKS or not isinstance(args, dict):
        return False
    source = _id(args.get("source_id"))
    return source is not None and source == _id(args.get("destination_id"))


def same_outline(source, destination) -> bool:
    """Compare original outlines only. A Mask and a Thing have separate ID spaces."""
    def masks(value):
        if isinstance(value, Mask):
            return {value.cam: value}
        if isinstance(value, Thing) and value.found:
            return value.masks
        return {}

    left, right = masks(source), masks(destination)
    if not left or not right or source.seq != destination.seq:
        return False
    # A merged head silhouette can hide separate objects in wrist images.
    if isinstance(source, Thing) and isinstance(destination, Thing) and left.keys() != right.keys():
        return False
    shared = left.keys() & right.keys()
    for cam in shared:
        a, b = left[cam], right[cam]
        if (not isinstance(a, Mask) or not isinstance(b, Mask)
                or not (a.cam == b.cam == cam and a.seq == b.seq == source.seq)
                or a.frame_id != b.frame_id):
            return False
        if _id(a.id) and a.id == b.id:
            continue
        # Separate segmentation requests can return new IDs for identical pixels.
        if not (a.area == b.area > 0 and a.box == b.box and np.array_equal(a.pixels, b.pixels)
                and np.any(a.pixels)):
            return False
    return bool(shared)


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
        self._carrying = False
        self._load_state = None
        self._recent.clear()
        self._tracks.clear()
        self._aliases.clear()
        self.stalled = 0

    def observations(self, objects, visible_ids):
        """Associate only current validated measurements. Never select a target."""
        evidence = set()
        current = {}
        for obj in objects:
            if obj.id not in visible_ids:
                continue
            footprint = Footprint.read(obj)
            track = next((i for i, seen in enumerate(self._tracks) if seen.matches(footprint)), None)
            if track is None:
                track = len(self._tracks)
                self._tracks.append(footprint)
            current.setdefault(track, set()).add(obj.id)
            evidence.add(("object", track))
            if not getattr(obj, "warning", None):
                evidence.add(("clear", track))
            for view in getattr(obj, "views", ()):
                if view in ("head", "left_wrist", "right_wrist"):
                    evidence.add((view, track))
        for track, ids in current.items():
            # Two layers of a stack or nearby long parts can share an XY
            # footprint. Keep co-visible IDs distinct in the retry history.
            for ident in ids:
                self._aliases[ident] = -1 - track if len(ids) == 1 else ident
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
        if mode not in ("auto", "pinch", "rim"):
            return None
        if destination is None:
            return (*key, mode, None, height) if args.get("destination_id") is None else None
        relation = args.get("relation", "on")
        orientation = args.get("orientation", "auto")
        if (relation not in ("on", "inside", "slot", "beside", "aligned", "hang")
                or orientation not in ("auto", "preserve", "upright", "align")):
            return None
        return _Transfer(self._aliases.get(target, target), self._aliases.get(destination, destination),
                         arm, mode, height, relation, orientation)

    def record(self, name, args, error, *, carrying: bool, released: bool,
               evidence: Iterable[Hashable], checked: bool, attempts=(),
               load_state: Hashable | None = None):
        """Count each attempted decision once, including a multi-call cell."""
        # A boolean-only caller reports actual releases separately. A detailed
        # load snapshot also detects a slip or a change of arm while holding.
        transition = released or (carrying and not self._carrying) or load_state != self._load_state
        self._carrying, self._load_state = carrying, load_state
        if transition:
            # A physical state transition survives errors in subsequent retreat.
            # Keep spatial IDs consistent with the already collected observations.
            self._seen.clear()
            self._checked = False
        keys = set(evidence)
        changed = bool(keys - self._seen) or (checked and not self._checked)
        if not error or transition:
            self._seen.update(keys)
            self._checked |= checked
            if transition or changed:
                self.stalled = 0
                self._recent.clear()
                return

        self.stalled += 1
        # Rejected attempts age out an existing pause. A real preflight
        # failure may also say NotExecuted, so distinguish our own refusals.
        rejected = error and error.startswith(("Invalid arguments:", "Invalid call:", "NotExecuted: paused",
                                               "NotExecuted: Repeated", "NotExecuted: Measurement paused"))
        if _self_pair(name, args) or error == f"NotExecuted: {DISTINCT_TARGETS}":
            # Preserve a correction across intervening reads, without keeping
            # the generated ID or charging a real attempt to another pair.
            self._recent.append({_SELF_PAIR})
            return
        keys = set(attempts)
        if key := self.attempt(name, args):
            keys.add(key)
        if not error:
            keys = {key for key in keys if not isinstance(key, _Transfer)}
        self._recent.append(set() if rejected else keys)

    def _repeated(self, key):
        return (key is not None and (isinstance(key, _Transfer) or self.stalled >= self.PAUSE_AFTER)
                and sum(key in turn for turn in self._recent) >= 2)

    @property
    def paused(self) -> set[str]:
        return {name for name in _VIEWS if self._repeated(name)}

    def reject(self, name, args) -> str:
        if _self_pair(name, args):
            return DISTINCT_TARGETS
        if self._repeated(self.attempt(name, args)):
            if name in _PICKS:
                return "Repeated grasp paused. Check the target and clearance, then change arm, view or grasp mode."
            return "Repeated view paused. Use new evidence, change wrist or search with find_objects."
        return ""

    def transfer_hint(self, visible_ids=()) -> str:
        """Only trusted guidance enters the system text. IDs remain in the scene state."""
        if self._carrying or self.should_stop:
            return ""
        if any(_SELF_PAIR in turn for turn in self._recent):
            if len(visible_ids) < 2:
                return "Find the missing object. A transfer needs two distinct measured objects."
            return "Use different current IDs and distinct outlines. Match the moving object and support separately."
        if any(isinstance(key, _Transfer) and self._repeated(key) for turn in self._recent for key in turn):
            return ("The same transfer plan failed twice. Switching pick tools alone repeats that plan. "
                    "Check the goal and change arm, grasp mode or viewpoint.")
        return ""

    @property
    def should_stop(self) -> bool:
        """Suggest partial completion. Never report success or issue a motion."""
        return not self._carrying and self.stalled >= self.STOP_AFTER

    @property
    def hint(self) -> str:
        if self.should_stop:
            return "No new evidence after repeated attempts. Preserve partial work if safe."
        if self.stalled >= self.WARN_AFTER:
            if self._carrying:
                return ("The load has not changed. Use the last grasp feedback and check the intended "
                        "destination or use recover with action=inspect if the grip is uncertain.")
            return ("No new evidence. Check tool parameters and change search, wrist or grasp strategy. "
                    "Use pick_and_place only for a requested transfer with measured targets.")
        return ""
