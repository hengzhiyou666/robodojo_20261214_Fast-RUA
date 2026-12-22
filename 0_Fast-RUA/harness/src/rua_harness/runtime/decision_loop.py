"""Detect stalled decisions independently of the driver's physical grasp feedback."""

from __future__ import annotations

from collections import deque
import json
import re
from typing import NamedTuple

# Leave observations, verification, deliberate recovery and finish available.
_ACTIONS = frozenset({"python", "pick_object", "pick_and_place", "place_object", "scan_scene"})
_MODE_AS_GAP = re.compile(r"""\bgrip\s*=\s*['"](?:rim|pinch|auto)['"]""")

# These messages may enter the system prompt. Never copy model input or errors here.
_GRIP = ("grip is a goto keyword. Use recover with arm and action=open for an empty closed hand. "
         "Use grasp_mode on pick_object or pick_and_place. "
         "Check the load and refresh the target measurement first.")
_STALLED = ("No progress. Check the load and current scene, then change viewpoint, "
            "arm or strategy. Use a listed tool with fresh measurements.")

_READS = {"find_objects", "scan_scene", "inspect_object", "measure_object", "observe_scene", "verify_placement"}


class _GraspCheck(NamedTuple):
    frame: tuple
    reading: tuple | None
    turn: int
    repeated: bool


class ObservationWindow:
    """Bound repeated sensing across camera changes without forcing a motion.

    A fresh frame alone does not reset the measurement window. Keep search,
    verification and recovery available even during a cooldown.
    """

    def __init__(self):
        self.recent = deque(maxlen=5)
        self.paused = set()
        self._cooldown = 0
        self._seen = set()
        self._view_frame = None
        self._views = 0

    def record(self, name, visible, *, carrying, occluded, checked, error, released, frame=None):
        ids = set(visible)
        if frame != self._view_frame:
            self._view_frame = frame
            self._views = 0
            self.paused.discard("observe_scene")
        if released or carrying or name in {"pick_and_place", "pick_object", "place_object", "recover"}:
            self.recent.clear()
            self._seen.clear()
            self._cooldown = 0
        new_info = bool(ids - self._seen)
        if new_info:
            self.recent.clear()
            self._seen.update(ids)
        if name in _READS:
            self.recent.append(name)
        unavailable = carrying or occluded or len(ids) < 2 or error
        if new_info or unavailable or released:
            self._views = 0
            self._cooldown = 0
        if frame is not None and name == "observe_scene" and not unavailable:
            self._views += 1
        else:
            self._views = 0
        # In simulation a passive view repeats the same pixels until a step.
        # Break only the repeated call, without choosing a task action.
        if self._views >= 3:
            self._views = 0
            self.paused.add("observe_scene")
            self._cooldown = 2
            self.recent.clear()
            return
        if self._cooldown:
            self._cooldown -= 1
        if not self._cooldown:
            self.paused.clear()
        if unavailable or self._cooldown:
            return
        if checked and name == "verify_placement":
            # A successful verification has already remeasured the support.
            self.paused.update(("measure_object", "scan_scene"))
        elif len(self.recent) >= 3:
            if len(self.recent) == self.recent.maxlen or any(
                    self.recent.count(tool) >= 2 for tool in ("measure_object", "scan_scene", "inspect_object")):
                self.paused.update(("measure_object", "scan_scene"))
                if self.recent.count("inspect_object") >= 2:
                    self.paused.add("inspect_object")
        if self.paused:
            self._cooldown = 2
            self.recent.clear()


class DecisionLoopDetector:
    """One detector per episode. Observe each attempted top-level tool call once.

    Only set progress for useful fresh evidence or a changed manipulation state.
    A partial move in a failed cell must not clear the failure history.

    Also call record_measurement after each decision, including non-measurement
    actions, with the resulting camera sequence. If needs_refresh is set, run
    one scene refresh and acknowledge its resulting frame with refreshed(seq). While
    measure_paused is set, suppress only measure_object, keeping visual
    inspection, search and recovery available. A new frame clears the pause.
    """

    def __init__(self):
        self._recent = deque(maxlen=4)
        self._blocked: set[str] = set()
        self.hint = ""
        self._frame: int | None = None
        self._measured: deque[int] = deque()
        self._stale_reads: deque[bool] = deque(maxlen=3)
        self._measure_paused = False
        self._grasp_turn = 0
        self._checks: dict[str, _GraspCheck] = {}

    def record_grasp(self, name, args, error, frame, reading):
        """Age the per-hand check window on every decision, including refusals."""
        self._grasp_turn += 1
        self._checks = {arm: check for arm, check in self._checks.items()
                        if check.frame == frame and self._grasp_turn - check.turn <= 2}
        arm = args.get("arm")
        if error or arm not in ("left", "right"):
            return
        if name == "recover" and args.get("action") == "inspect":
            self._checks.pop(arm, None)
        if name == "verify_grasp":
            prior = self._checks.get(arm)
            repeated = prior is not None and prior.reading == reading
            self._checks[arm] = _GraspCheck(frame, reading, self._grasp_turn, repeated)

    def paused_grasps(self, frame):
        """Two identical checks suspend only that hand for the next two decisions."""
        return {arm for arm, check in self._checks.items()
                if check.repeated and check.frame == frame and self._grasp_turn - check.turn < 2}

    @property
    def needs_refresh(self) -> bool:
        return not self._measure_paused and sum(self._stale_reads) >= 2

    @property
    def measure_paused(self) -> bool:
        return self._measure_paused

    def refreshed(self, seq: int) -> None:
        """Pause on the refreshed frame, which can follow a wrist movement."""
        if self.needs_refresh and self._frame is not None and seq >= self._frame:
            self._frame = seq
            self._measure_paused = True

    def record_measurement(self, name: str, args: dict, error: str | None,
                           seq: int, available_count: int) -> None:
        """Detect two unproductive reads among the last three on one frame.

        Changing the requested ID does not make a failed measurement useful.
        A first successful read of each distinct object is always allowed.
        A passive look or search between requests cannot advance the camera.
        """
        if seq != self._frame:
            self._frame = seq
            self._measured.clear()
            self._stale_reads.clear()
            self._measure_paused = False
        if name != "measure_object" or self._measure_paused or self.needs_refresh:
            return
        key = args.get("object_id")
        # The local chat transport can encode an integer as a decimal string.
        if isinstance(key, str) and len(key) <= 12 and key.isascii() and key.isdecimal():
            key = int(key)
        if error or type(key) is not int or key < 1:
            self._stale_reads.append(True)
            return
        self._stale_reads.append(key in self._measured)
        # Bound the history even if the perception backend keeps adding IDs.
        if key in self._measured:
            self._measured.remove(key)
        self._measured.append(key)
        while len(self._measured) > max(4, min(128, available_count)):
            self._measured.popleft()

    @property
    def blocked(self) -> set[str]:
        return self._blocked.copy()

    @property
    def restricted(self) -> bool:
        return bool(self._blocked)

    def record(self, name: str, arguments: dict, error: str | None, progress: bool = False) -> None:
        if progress and not error:
            self._recent.clear()
            self._blocked.clear()
            self.hint = ""
            return
        if name == "place_object" and error and error.startswith(("Invalid arguments:", "Invalid call:")):
            # An invalid arm is not a failed placement. Keep the legal arm available.
            return

        # Keep only fingerprints, never whole cells, observations or traceback text.
        code = arguments.get("code")
        gap_error = bool(error and name == "python" and (
            "gripper opening must be" in error
            or "has no attribute 'grip'" in error
            or isinstance(code, str) and _MODE_AS_GAP.search(code)
        ))
        if gap_error:
            self.hint = _GRIP
        blocked_motion = name == "python" and error and "was refused. Use pick_and_place" in error
        key = "opening" if gap_error else "direct_motion" if blocked_motion else json.dumps(arguments, sort_keys=True)
        signature = (hash(name), hash(key), bool(error))
        repeats = self._recent.count(signature)
        self._recent.append(signature)

        # A,B,A with two matching failures is sufficient. Successful calls that
        # made no progress need stronger evidence, either A,A,A or A,B,A,B.
        cycle = len(self._recent) == 4 and list(self._recent)[:2] == list(self._recent)[2:]
        if (error and repeats) or repeats >= 2 or cycle:
            if name in _ACTIONS:
                self._blocked.add(name)
            self.hint = _GRIP if gap_error else _STALLED
