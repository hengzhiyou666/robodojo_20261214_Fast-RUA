"""Bounded, episode-local memory of observations the RoboDojo policy can read.

The gripper signal is an estimate. A planned waypoint, a command to close and
a release over a target do not certify the object's pose or task completion.
"""

from __future__ import annotations

from collections import deque
import math
from numbers import Real
import re
from typing import TYPE_CHECKING, Callable

from ...robot.results import Grip, Move, Thing
from .scene_memory import SceneMemory, observed_category, observed_color, observed_support

if TYPE_CHECKING:
    from ...kernel.host import CellResult, Dispatch
    from ..session import Session

_TRANSFERS = {"rim_pick", "pick_object", "place", "pick_and_place", "release_here"}
_PUBLIC = {
    "rim_pick": "pick_object", "place": "place_object", "release_here": "recover",
    "measure": "measure_object", "find": "find_objects", "side_view": "inspect_object", "scan_scene": "scan_scene",
    "home": "recover", "goto": "python motion", "gripper": "python gripper", "look": "observe_scene",
}
_OPERATIONS = _TRANSFERS | _PUBLIC.keys() | set(_PUBLIC.values()) | {
    "verify_grasp", "verify_placement", "contact_move", "align_and_insert",
}
_FAILURES = {"view_disagreement", "observation", "reachability", "blocked", "contact",
             "placement", "invalid_request", "repeated"}


def _xyz(values) -> str:
    return "(" + ",".join(f"{x:.4f}" for x in values) + ")"


def _measurements(host, missing: set[int]) -> tuple[list[str], dict[int, Thing]]:
    """Show coordinates only for measurements from the current observation."""
    snap = host.snap
    lines = []
    current = {}
    stale = 0
    for obj in sorted(host._things(), key=lambda t: t.seq, reverse=True):
        if not obj.found or obj.center_xyz is None:
            continue
        if obj.id in missing:
            continue
        if (obj.seq != snap.seq or obj.step != snap.step
                or any(m.seq != snap.seq
                       or (cam in obj.frame_ids and obj.frame_ids[cam] != getattr(m, "frame_id", None))
                       for cam, m in obj.masks.items())):
            stale += 1
            continue
        if (type(obj.id) is not int or not 0 < obj.id < 1_000_000 or len(obj.center_xyz) != 3
                or not all(isinstance(x, Real) and not isinstance(x, bool) and math.isfinite(x)
                           for x in obj.center_xyz)):
            continue
        current[obj.id] = obj
    if current and snap.pictures_behind:
        views = ", ".join(f"views={len(obj.views)} uncertain" for obj in list(current.values())[:4])
        return [f"Delayed estimates withheld ({views}). Refresh before using object IDs."], {}
    # Keep prompt size bounded in a crowded scene without limiting the memory.
    for obj in list(current.values())[:8]:
        line = f"object_id={obj.id} center={_xyz(obj.center_xyz)}"
        if obj.size and all(math.isfinite(x) for x in obj.size):
            line += f" size={_xyz(obj.size)}"
        if obj.top is not None and math.isfinite(obj.top):
            line += f" top={obj.top:.4f}"
        if obj.grip_yaw is not None and math.isfinite(obj.grip_yaw) and not obj.round:
            line += f" grip_yaw={obj.grip_yaw:.1f}"
        line += f" views={len(obj.views)}"
        if len(obj.views) < 2 or obj.warning:
            line += " uncertain"
        color = observed_color(snap, obj)
        category = observed_category(obj)
        line += f" appearance={color or 'unknown'} category={category or 'unknown'}"
        line += f" support_estimate={observed_support(obj, current)}"
        lines.append(line)
    if lines:
        lines.insert(0, "Current object IDs and estimates (appearance and category are visual cues):")
    if len(current) > 8:
        lines.append(f"{len(current) - 8} other measured objects omitted from this summary.")
    if stale:
        lines.append(f"{stale} stale measurements omitted. Refresh only if a required object is missing.")
    return lines, current


# Only these fixed strings and arm names enter the system message. Changing
# numeric measurements belong in the latest observation to preserve prefix reuse.
_TOOL_RULES = {
    "empty": "Prefer pick_and_place for transfers.",
    "miss": "Use inspect_object and measure_object, then pick_and_place or pick_object.",
    "restricted": "Repeated grasp blocked. Use inspect_object, then pick_and_place or a different grasp.",
    "manual_load": "No saved offset. Use verify_grasp and observe_scene. Check the support before moving.",
    "uncertain": "Use verify_grasp and observe_scene before moving.",
    "holding": "Keep a required final grasp. Use place_object only for requested placement.",
    "recovery": "Check the load with verify_grasp. For a slip or interrupted release use recover with action=inspect.",
}


def _closed_empty(arm) -> bool:
    return arm.holding is False and max(arm.goal, arm.gripper) <= .05


def _tool_lines(snapshot, arms, observations) -> str:
    rules = []
    for item in snapshot.get("tools", ())[:2]:
        arm, status = item.get("arm"), item.get("status")
        if (arm not in ("left", "right") or arm not in arms
                or not isinstance(status, str) or status not in _TOOL_RULES):
            continue
        rule = _TOOL_RULES[status]
        if status == "empty" and _closed_empty(arms[arm]):
            rule = "Closed and empty. Use recover with action=open before retrying."
        elif status == "empty" and snapshot.get("carries"):
            rule = "Resolve the other hand's load first."
        if status in ("empty", "miss", "restricted") and any(
            f.get("arm") == arm and f.get("name") in ("pick_and_place", "pick_object", "rim_pick")
            and type(f.get("count")) is int and f["count"] >= 2
            for f in snapshot["failures"][:2]
        ):
            rule = ("Repeated grasp failed. Try inspect_object, measure_object or another free arm. "
                    "Use a safe python fallback for observation or calculation only. Avoid blocked poses.")
        rules.append(f"- {arm} ({status}) {rule}")
        if status not in ("miss", "restricted"):
            continue
        misses, blocked = item.get("misses"), item.get("blocked")
        if not all(type(v) is int and 0 <= v <= 1_000_000 for v in (misses, blocked)):
            continue
        line = f"{arm} manual grasp misses={misses} blocked poses={blocked}"
        xyz = item.get("last_xyz")
        if (isinstance(xyz, (tuple, list)) and len(xyz) == 3
                and all(isinstance(x, Real) and math.isfinite(x) for x in xyz)):
            line += f" last miss={_xyz(xyz)}"
        observations.append(line)
    return "## Current tool priorities by arm\n" + "\n".join(rules) if rules else ""


def _manipulation_lines(snapshot, arms, *, advice=True) -> list[str]:
    """Project current host-owned transfers, independent of chat history or Python globals."""
    lines = []
    active = set()
    for item in snapshot["carries"][:2]:
        arm, status = item["arm"], item["status"]
        if arm not in ("left", "right") or arm not in arms or status not in ("holding", "uncertain", "interrupted"):
            continue
        active.add(arm)
        if item.get("opening"):
            if not advice:
                lines.append(f"{arm} release uncertain. The old grasp offset is invalid.")
                continue
            lines.append(f"{arm} release uncertain. Use observe_scene and verify_grasp. "
                         f"The old grasp offset is invalid. If safe to finish releasing here, use "
                         f"recover('{arm}', action='release_here', confirm=True).")
            continue
        if status == "holding" and arms[arm].holding is not True:
            status = "uncertain"
        mode = "pinch" if item.get("mode") == "pinch" else "rim"
        parts = [f"{arm} active {mode} grasp ({status})"]
        for key in ("source", "target"):
            number = item.get(key)
            if type(number) is int and 0 < number < 1_000_000:
                parts.append(f"{key}=#{number}")
        destination = ", destination_id"
        for key in ("offset", "angles", "goal"):
            triple = item.get(key)
            if (isinstance(triple, (tuple, list)) and len(triple) == 3
                    and all(isinstance(v, Real) and math.isfinite(v) for v in triple)):
                label = "planned bottom" if key == "goal" else key
                parts.append(f"{label}={_xyz(triple)}")
                if key == "goal":
                    destination = ""
        if not advice:
            lines.append(" ".join(parts))
            continue
        place = f"place_object('{arm}'{destination})"
        if status == "holding":
            parts.append(f"Use verify_grasp('{arm}'). Preserve a required final grasp. "
                         f"For a requested placement only, use {place}.")
        else:
            parts.append(f"Use observe_scene and verify_grasp('{arm}') first. Keep a required final grasp. "
                         f"Only if held and placement requested, use {place}. "
                         f"Only for a safe deliberate local release after inspection, use "
                         f"recover('{arm}', action='release_here', confirm=True).")
        lines.append(" ".join(parts))

    for failure in snapshot["failures"][:2]:
        arm, name, count, reason = (failure[k] for k in ("arm", "name", "count", "reason"))
        if (arm not in ("left", "right") or name not in _OPERATIONS or reason not in _FAILURES
                or type(count) is not int or count < 1):
            continue
        line = f"{arm} {_PUBLIC.get(name, name)} failure x{count} ({reason})."
        if count >= 2 and advice:
            line += " Avoid an unchanged retry."
            if arm in active:
                line += " Use verify_grasp and measure_object on the support."
            elif arm in arms and arms[arm].holding is not False:
                line += " Use verify_grasp. Change viewpoints with an empty arm only."
            else:
                line += " Use inspect_object with a free arm, then measure_object."
        lines.append(line)
    return lines


class RobotContext:
    """One instance per episode. Never execute a new action or run perception."""

    def __init__(self, *, advice=True):
        self.advice = advice
        self._snapshot = ""
        self.tool_prompt = ""
        self._events: deque[tuple[int, str, int]] = deque(maxlen=3)
        self._missing: set[int] = set()
        self.scene = SceneMemory()

    @property
    def missing_ids(self) -> frozenset[int]:
        return frozenset(self._missing)

    def _remember(self, turn: int, outcome: str) -> None:
        count = 1
        if self._events and self._events[-1][1] == outcome and turn - self._events[-1][0] <= 6:
            count += self._events.pop()[2]
        self._events.append((turn, outcome, count))

    def track(self, dispatch: Dispatch, turn: Callable[[], int]) -> Dispatch:
        """Pass results through unchanged, including when a cell never prints them.

        CellResult.calls records errors and arguments but omits return values.
        Only inspect structured results here. Raised errors pass through to the
        kernel and are counted once in observe().
        """
        def tracked(name, args, kwargs):
            value = dispatch(name, args, kwargs)
            if kwargs.get("dry_run") is True:
                return value
            if isinstance(value, Thing) and name == "measure" and value.id > 0:
                # A failed remeasurement can leave the previous Thing in
                # robot.things even when the simulation hasn't advanced.
                if value.found:
                    self._missing.discard(value.id)
                else:
                    self._missing.add(value.id)
                    self._remember(turn(), f"object_id={value.id} not found")
            elif isinstance(value, Grip) and value.goal <= 0.05:
                if value.refused or value.holding is None:
                    self._remember(turn(), f"{value.arm} close obstructed")
                elif not value.holding:
                    self._remember(turn(), f"{value.arm} fully closed, possible miss")
            elif isinstance(value, Move) and value.moved and not value.dry_run:
                if value.dropped:
                    self._remember(turn(), f"{value.arm} dropped")
                elif value.blocked:
                    self._remember(turn(), f"{value.arm} blocked")
            elif name in _TRANSFERS and isinstance(value, dict) and not value.get("dry_run"):
                status = value.get("status")
                arm = value.get("arm")
                if arm in ("left", "right") and isinstance(status, str) and re.fullmatch("[a-z_]{1,40}", status):
                    source, target = value.get("source"), value.get("target")
                    ids = (f" #{source}->#{target}" if all(type(i) is int and 0 < i < 1_000_000
                                                          for i in (source, target)) else "")
                    feedback = f"{arm} {_PUBLIC.get(name, name)}{ids} {status}"
                    if status == "released_unverified" and self.advice:
                        feedback += ". Check with verify_placement using destination_id or observe_scene."
                    self._remember(turn(), feedback)
            return value

        return tracked

    def observe(self, turn: int, session: Session, result: CellResult | None = None) -> None:
        """Snapshot robot.state(), robot.things and the active manipulation records.

        Never read a verdict, hidden scene information, or model-generated
        stdout. Discard the previous snapshot even when no new one is available.
        """
        self._snapshot = ""
        self.tool_prompt = ""
        unavailable = (session.bench != "robodojo" or session.private_terminal_feedback
                       or (result is not None and result.stopped))
        if unavailable or turn == 0:
            self._events.clear()
            self._missing.clear()
            self.scene = SceneMemory()
        if unavailable:
            return
        host = getattr(session, "host", None)
        if host is None:
            return
        if result is not None:
            for call in result.calls:
                name = call["name"]
                kind = call.get("error", "").partition(":")[0]
                if name in _OPERATIONS and kind in {
                    "NotExecuted", "Blocked", "Dropped", "NotFound", "ValueError", "RobotError",
                }:
                    self._remember(turn, f"{_PUBLIC.get(name, name)} {kind}")
            if result.restarted:
                self._remember(turn, "Python restarted; variables lost")

        state = host._state()
        read_state = getattr(getattr(session, "manipulation", None), "context_state", None)
        snapshot = read_state() if read_state is not None else None
        # During an interrupted release even an empty reading cannot authorize a normal open.
        active = [item["arm"] for item in snapshot["carries"][:2]] if snapshot else []
        step = str(state.step) if state.step_limit is None else f"{state.step}/{state.step_limit}"
        lines = [f"Robot state after turn {turn}, step {step} (world m, deg):"]
        for name, arm in state.arms.items():
            if not all(math.isfinite(x) for x in (*arm.at, *arm.angles, arm.gripper)):
                continue
            angles = ",".join(str(round(x)) for x in arm.angles)
            lines.append(f"{name} grasp={_xyz(arm.at)} pitch,yaw,roll={angles} "
                         f"opening={arm.gripper:.3f} holding estimate={arm.holding}")
            if hasattr(arm, "home_dist_m") and hasattr(arm, "home_turn_deg"):
                lines[-1] += f" from start={arm.home_dist_m:.3f}m/{arm.home_turn_deg:.1f}deg"
            if self.advice and _closed_empty(arm) and name not in active:
                lines.append(f"{name} empty and closed. Use recover with arm={name} and action=open "
                             "before wrist inspection.")
        if host.snap.pictures_behind:
            lines.append(f"Camera images lag by {host.snap.pictures_behind} step(s).")
        review = getattr(session, "scene_review", None)
        hidden = self._missing if review is None else self._missing | review.ambiguous | getattr(
            review, "missing_ids", frozenset())
        if review is not None and (ids := review.current_scan(host)) is not None:
            hidden = hidden | {obj.id for obj in host._things() if obj.id not in ids}
        measurements, current = _measurements(host, hidden)
        lines.extend(measurements)
        occluded = None
        if review is not None:
            lines.extend(review.context(host))
            if (getattr(review, "frame", None) == (host.snap.seq, host.snap.step) and review.occlusion
                    and review.occlusion["object_id"] not in review.ambiguous):
                occluded = review.occlusion["object_id"]
        self.scene.observe(turn, host.snap, current, occluded, snapshot["carries"] if snapshot else (), state.arms)
        if review is not None and not host.snap.pictures_behind:
            missing = self._missing | getattr(review, "missing_ids", frozenset())
            lines.extend(self.scene.search_hints(missing - review.ambiguous - getattr(review, "accounted", set()),
                                                 current))
        lines.extend(self.scene.render())
        events = [f"turn {t} {event}" + (f" x{n}" if n > 1 else "")
                  for t, event, n in self._events if 0 <= turn - t <= 6]
        if events:
            lines.append("Recent feedback: " + "; ".join(events))
        if snapshot is not None:
            lines.extend(_manipulation_lines(snapshot, state.arms, advice=self.advice))
            if self.advice:
                self.tool_prompt = _tool_lines(snapshot, state.arms, lines)
        self._snapshot = "\n".join(lines)

    def render(self) -> str:
        return self._snapshot
