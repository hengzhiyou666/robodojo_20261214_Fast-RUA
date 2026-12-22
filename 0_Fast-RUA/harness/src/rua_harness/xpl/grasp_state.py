"""Per-session carry records and retry limits for model-invoked transfers."""
from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .placement import Payload
    from .source_support import SourceSupport

from ..kernel.host import CallFailed
from ..robot.results import Mask, Thing
from ..robot.host import point_of
from ..runtime.task_constraints import TaskConstraints

XYZ = tuple[float, float, float]


@dataclass
class Carry:
    offset: XYZ  # estimated pad centre minus the object's bottom centre
    goal: XYZ | None
    height: float
    retreat: float
    angles: XYZ
    source: int
    target: int | None
    status: str = "holding"
    mode: str = "rim"
    opening: bool = False  # a partial release invalidates the rigid transform
    relation: str = "on"
    orientation: str = "auto"
    payload: Payload | None = field(default=None, repr=False, compare=False)
    support: SourceSupport | None = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class Attempt:
    task: str
    mode: str | None
    source: tuple | None
    goal: tuple | None
    lift: float | None
    # Retry counting uses geometry, even across a new segmentation. Stable
    # IDs additionally link the same intended transfer across measurement noise.
    source_id: int | None = field(compare=False)
    goal_id: int | None = field(compare=False)

    def same_source(self, other):
        return self.source == other.source or (self.source_id is not None and self.source_id == other.source_id)

    def same_transfer(self, other):
        return self.same_source(other) and (
            self.goal == other.goal or (self.goal_id is not None and self.goal_id == other.goal_id))


@dataclass
class Failure:
    key: Attempt
    name: str
    reason: str
    count: int


def _identity(value):
    # A resegmented mask gets a new ID. Group by its location in the image.
    if isinstance(value, Mask):
        return (value.cam, *(round(p / 12) for p in value.centroid))
    if isinstance(value, Thing):
        if value.center_xyz is None:
            return ("missing", value.id)
        return ("object", *(round(p, 2) for p in value.center_xyz[:2]),
                None if value.top is None else round(value.top, 2))
    if value is None:
        return None
    return tuple(round(float(p), 3) for p in point_of(value))


def _reason(error):
    msg = str(error).lower()
    if "disagree" in msg:
        return "view_disagreement"
    if any(s in msg for s in ("outline", "view", "measurement", "observation", "mask", "support height")):
        return "observation"
    if any(s in msg for s in ("reachable", "clearance", "approach", "reach", "path")):
        return "reachability"
    if getattr(error, "kind", "") in ("Blocked", "NotExecuted", "Dropped"):
        return "blocked"
    return "invalid_request"


class GraspStateManager:
    """Bounded by the number of arms. Read-only calls do not mutate a grasp."""

    def __init__(self, constraints: TaskConstraints = TaskConstraints()):
        self.constraints = constraints
        self.carries: dict[str, Carry] = {}
        self.failures: dict[str, Failure] = {}
        self.unreachable: dict[str, Attempt] = {}
        self.view_starts: dict[str, int] = {}

    def view_index(self, arm):
        last = self.failures.get(arm)
        delta = last.count if last and last.reason in ("observation", "view_disagreement") else 0
        return self.view_starts.get(arm, 0) + delta

    def snapshot(self):
        # Never copy point clouds or masks into prompts, logs or public state.
        return dict(carries=[dict(arm=a, **{f.name: getattr(c, f.name) for f in fields(c)
                                           if f.name not in ("payload", "support")}) for a, c in self.carries.items()],
                    failures=[dict(arm=a, name=f.name, count=f.count, reason=f.reason)
                              for a, f in self.failures.items()])

    def guard(self, name, args, kwargs):
        if name not in ("goto", "home", "gripper") or (name == "goto" and kwargs.get("dry_run") is True):
            return
        arm = args[0] if args else kwargs.get("arm", "both")
        for active, carry in self.carries.items():
            if arm == active or (name == "home" and arm in (None, "both", "all")):
                if carry.opening:
                    raise CallFailed("NotExecuted", "Partial release. Inspect the support before finishing "
                                     f"with robot.release_here('{active}', confirm=True).")
                dst = "" if carry.goal is not None else ", destination"
                raise CallFailed("NotExecuted", f"{active} has an active {carry.mode} grasp. {name} was refused. "
                                 f"Inspect the load and use robot.place('{active}'{dst}). "
                                 "For a deliberate local release after inspection use "
                                 f"robot.release_here('{active}', confirm=True).")

    def attempt(self, name, arm, source, goal, mode=None, *, lift_height_m=None):
        task = "pick" if name in ("rim_pick", "pick_object", "pick_and_place") else name
        lift = round(self.constraints.lift_m(lift_height_m), 3) if task == "pick" else None
        key = Attempt(task, mode, _identity(source), _identity(goal), lift,
                      getattr(source, "id", None), getattr(goal, "id", None))
        if (task == "pick" and goal is None and not self.constraints.keep_holding
                and any(old.same_source(key) for old in self.unreachable.values())):
            raise CallFailed("NotExecuted", "This transfer failed its path check. Keep the destination_id "
                             "and try arm=auto, or remeasure a support allowed by the task.")
        last = self.failures.get(arm)
        if last and last.key == key and last.count >= 2:
            hint = ("Inspect the load and select a new measured support or a safe local release."
                    if arm in self.carries else
                    "Use robot.side_view and remeasure, change the arm or select a different target.")
            raise CallFailed("NotExecuted", f"Repeated {last.reason}. No motion attempted. {hint}")
        return key

    def failed(self, name, arm, key, error=None):
        reason = _reason(error) if error is not None else "contact"
        last = self.failures.get(arm)
        count = last.count + 1 if last and last.key == key and last.reason == reason else 1
        self.failures[arm] = Failure(key, name, reason, count)
        if key.task == "pick" and key.goal is not None and reason == "reachability" and arm not in self.carries:
            self.unreachable[arm] = key
        return count

    def succeeded(self, arm, name, *, alternate=False, key=None):
        if key is not None and key.task == "pick":
            self.unreachable = {a: old for a, old in self.unreachable.items() if not old.same_source(key)}
        if name == "side_view":
            # Keep the new azimuth for the next grasp instead of going back
            # to the same view that failed the silhouette check.
            self.view_starts[arm] = self.view_index(arm) + int(alternate)
        else:
            self.view_starts.pop(arm, None)
        self.failures.pop(arm, None)
