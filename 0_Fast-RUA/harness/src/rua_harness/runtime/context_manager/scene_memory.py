"""Public observation history for one episode. No action permissions derive from it."""

from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass
import json
from math import dist, isfinite
from numbers import Real

_OCCUPIES = {"on", "inside", "slot", "hang"}
_RELATIONS = _OCCUPIES | {"beside", "aligned"}
_PLACEMENTS = {"place_object", "pick_and_place", "align_and_insert", "verify_placement"}


def _id(value):
    return type(value) is int and 0 < value < 1_000_000


def _finite(value):
    return isinstance(value, Real) and not isinstance(value, bool) and isfinite(value)


@dataclass(frozen=True)
class Observation:
    turn: int
    frame: tuple[int, int]
    center: tuple[float, float, float]
    grip_yaw: float | None  # Estimated closing direction, not a full object orientation.


@dataclass
class Trace:
    first: Observation
    last: Observation
    visibility: str = "visible"


@dataclass
class Relation:
    turn: int
    frame: tuple[int, int]
    verified: bool | None
    current: bool = True


class SceneMemory:
    """IDs index measurement history, not persistent physical identities.

    Store only bounded scalar summaries. Expired evidence cannot become current
    again because a later scan happens to reuse the same detector IDs.
    """

    def __init__(self):
        self.objects: OrderedDict[int, Trace] = OrderedDict()
        self.relations: OrderedDict[tuple[int, str, int], Relation] = OrderedDict()
        self.loads: dict[str, tuple[int, bool]] = {}
        self.events: deque[tuple[int, str]] = deque(maxlen=12)

    def _invalidate(self, object_id):
        for (source, _, target), evidence in self.relations.items():
            if object_id in (source, target):
                evidence.current = False

    def record_tool(self, turn, name, answer, error, snap):
        """Read only structured, public tool results before any automatic scene refresh."""
        if error or name not in _PLACEMENTS | {"contact_move", "observe_scene"}:
            return
        try:
            data = json.loads(answer)
        except (ValueError, TypeError):
            return
        if not isinstance(data, dict) or data.get("dry_run"):
            return
        if name == "observe_scene":
            before, after = data.get("before_step"), data.get("step")
            if type(before) is int and type(after) is int and before < after == snap.step:
                self.events.append((turn, f"observed after {after - before} steps"))
            return
        if name == "contact_move":
            target, mode = data.get("target_id"), data.get("mode")
            if not _id(target) or mode not in ("push", "press", "tap"):
                return
            self._invalidate(target)
            travel = data.get("hand_travel_from_surface_m")
            motion = f"hand {travel:.3g}m" if _finite(travel) else "travel unknown"
            direction = data.get("direction")
            axis = f" {direction}" if direction in ("x+", "x-", "y+", "y-", "down") else ""
            self.events.append((turn, f"{mode} #{target}{axis} {motion}, effect unknown"))
            return
        source, target = data.get("source"), data.get("target")
        if not _id(source) or not _id(target) or source == target:
            return
        if name != "verify_placement":
            self._invalidate(source)
        relation = data.get("relation")
        if not isinstance(relation, str) or relation not in _RELATIONS:
            return
        verified = data.get("relation_verified")
        if type(verified) is not bool:
            verified = None
        key = source, relation, target
        self.relations[key] = Relation(turn, (snap.seq, snap.step), verified)
        self.relations.move_to_end(key)
        if len(self.relations) > 12:
            self.relations.popitem(last=False)

    def observe(self, turn, snap, measured, occluded, carries, arms):
        """Update estimates from this frame only. Absence alone does not imply occlusion."""
        changed = set()
        for key, trace in self.objects.items():
            if key == occluded and key not in measured:
                if trace.visibility != "occluded":
                    self.events.append((turn, f"#{key} occluded"))
                trace.visibility = "occluded"
            else:
                trace.visibility = "unknown"
        for key, obj in measured.items():
            if snap.pictures_behind or not _id(key) or obj.on.startswith("held"):
                continue
            yaw = obj.grip_yaw
            pose = Observation(turn, (obj.seq, obj.step), tuple(obj.center_xyz), float(yaw) if _finite(yaw) else None)
            old = self.objects.get(key)
            if old and (old.last.center != pose.center or old.last.grip_yaw != pose.grip_yaw):
                changed.add(key)
            elif old and old.last.frame == pose.frame:
                pose = old.last  # Rereading a cached observation is not a new measurement.
            self.objects[key] = Trace(old.first if old else pose, pose)
            self.objects.move_to_end(key)
            if len(self.objects) > 32:
                self.objects.popitem(last=False)

        loads = {}
        for item in carries[:2]:
            arm, key = item.get("arm"), item.get("source")
            if arm not in ("left", "right") or arm not in arms or not _id(key):
                continue
            estimated = item.get("status") == "holding" and not item.get("opening") and arms[arm].holding is True
            loads[arm] = (key, estimated)
            if self.loads.get(arm) != loads[arm]:
                state = "grip estimate" if estimated else "uncertain grip"
                self.events.append((turn, f"{arm} {state} #{key}"))
            self._invalidate(key)
        for arm in self.loads.keys() - loads.keys():
            self.events.append((turn, f"{arm} grip record ended"))
        self.loads = loads
        for (source, _, target), evidence in self.relations.items():
            if (evidence.frame != (snap.seq, snap.step)
                    or evidence.turn < turn and (source in changed or target in changed)
                    or any(k not in self.objects or self.objects[k].visibility != "visible"
                           for k in (source, target))):
                evidence.current = False

    def search_hints(self, missing, current):
        """Give a search direction relative to measured objects, never an old pick pose."""
        hints = []
        for key in sorted(missing)[:4]:
            trace = self.objects.get(key)
            if not trace or not current or key in current:
                continue
            xy = trace.last.center[:2]
            closest = min(current.values(), key=lambda obj: dist(obj.center[:2], xy))
            size = closest.size
            if not size or len(size) < 2 or not all(_finite(d) and d > 0 for d in size[:2]):
                continue
            dx, dy = (a - b for a, b in zip(xy, closest.center[:2]))
            if dist(xy, closest.center[:2]) <= max(size[:2]) / 2:
                where = f"near #{closest.id}. Check for a changed ID or overlap"
            elif abs(dx) > abs(dy):
                where = f"{'left' if dx < 0 else 'right'} of #{closest.id}"
            else:
                where = f"on the {'near' if dy < 0 else 'far'} side of #{closest.id}"
            hints.append(f"Search only: #{key} was last seen {where}. Confirm identity from new views.")
        return hints

    def render(self):
        lines = []
        # Initial horizontal order supports exchanges without replaying stale coordinates.
        visible = [k for k, t in self.objects.items() if t.visibility == "visible"]
        if 2 <= len(visible) <= 8:
            original = sorted(visible, key=lambda k: self.objects[k].first.center[0])
            latest = sorted(visible, key=lambda k: self.objects[k].last.center[0])
            if original != latest:
                lines.append(f"Measured IDs by x, first seen {original}, now {latest}. Recheck identity.")
        if self.events:
            events = [f"t{t} {event}" for t, event in list(self.events)[-3:]]
            lines.append("History only: " + " / ".join(events))
        if self.relations:
            entries = []
            for (source, relation, target), evidence in list(self.relations.items())[-4:]:
                if evidence.verified is None:
                    status = "pending"
                elif not evidence.current:
                    status = "past match, recheck" if evidence.verified else "past mismatch, recheck"
                elif evidence.verified is True:
                    status = "verified, occupied" if relation in _OCCUPIES else "verified"
                else:
                    status = "check failed"
                entries.append(f"t{evidence.turn} #{source} {relation} #{target} ({status})")
            lines.append("Spatial checks (stability unknown): " + " / ".join(entries))
        return lines
