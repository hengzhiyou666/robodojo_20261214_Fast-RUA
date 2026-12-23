"""Procedural tabletop trajectories with executable geometric state transitions.

Each decision is grounded in the current measured inventory. The simulator
models support, footprint, visibility and gripper state, not arm dynamics.
Injected failures are history, never teacher targets.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import cos, dist, hypot, isclose, radians, sin
import random
from typing import Iterator

TABLE_Z = .765
COLORS = ("red", "orange", "yellow", "green", "cyan", "blue", "purple")
FINISH = " Confirm the result, open both grippers, and return both arms to their initial poses."
COUNTS = {2: "two", 3: "three", 4: "four"}


@dataclass(frozen=True)
class Object:
    id: int
    color: str
    kind: str
    x: float
    y: float
    z: float
    size: tuple[float, float, float]
    shape: str = "box"
    yaw: float = 0.  # Degrees of the long axis about +z.
    support: int | None = None
    relation: str | None = None
    visible: bool = True
    warning: str | None = None

    @property
    def top(self):
        return self.z + self.size[2]

    @property
    def xy(self):
        return self.x, self.y

    @property
    def name(self):
        return f"{self.color} {self.kind}"


@dataclass(frozen=True)
class State:
    objects: tuple[Object, ...]
    seq: int = 1
    step: int = 0
    held: int | None = None
    arm: str | None = None
    grip: str = "empty"  # empty, miss, uncertain, confirmed
    known: tuple[int, ...] = ()
    missing: tuple[int, ...] = ()
    stale: tuple[int, ...] = ()
    occluder: int | None = None
    last_release: dict | None = None
    placement_verified: bool = False
    goal: int | None = None
    carry_relation: str | None = None
    scan_complete: bool = False
    focus_id: int | None = None
    wrist: bool = False
    homed: bool = False


@dataclass(frozen=True)
class Step:
    before: State
    tool: str
    args: dict
    after: State
    result: dict
    error: str | None = None
    supervise: bool = True


@dataclass(frozen=True)
class Episode:
    id: str
    family: str
    instruction: str
    initial: State
    decisions: tuple[Step, ...]
    scene_seed: int


def observed_objects(state: State):
    """Return current measured objects; a tower may have a single visible ID."""
    physical = {o.id: o for o in state.objects}
    inventory = []
    for key in state.known:
        obj = physical[key]
        if not obj.visible or key in state.missing or key in state.stale:
            continue
        top = obj.top
        for child in physical.values():
            if child.id in state.known or child.relation not in ("on", "nested"):
                continue
            parent = child
            while parent.support in physical and parent.relation in ("on", "nested"):
                parent = physical[parent.support]
                if parent.id == obj.id:
                    top = max(top, child.top)
                    break
        if top > obj.top:
            obj = replace(obj, size=(obj.size[0], obj.size[1], top - obj.z))
        inventory.append(obj)
    return tuple(inventory)


def describe(state, obj):
    """Compact tool feedback with the public identity and current measurement."""
    merged = obj.size[2] > next(o.size[2] for o in state.objects if o.id == obj.id)
    return dict(
        object_id=obj.id, color=None if merged else obj.color, category=obj.kind,
        center_m=[round(obj.x, 4), round(obj.y, 4), round(TABLE_Z + obj.z + obj.size[2] / 2, 4)],
        size_m=[round(axis, 4) for axis in obj.size],
        top_m=round(TABLE_Z + obj.top, 4), frame=state.seq,
        on=f"held by {state.arm}" if state.held == obj.id else f"Thing#{obj.support}" if obj.support else "table",
        views=["head", f"{state.arm}_wrist"] if state.wrist and state.focus_id == obj.id else ["head"],
        warning=obj.warning,
    )


def _extent(obj, axis):
    if obj.shape in ("cylinder", "bowl", "cup", "puck", "ring", "sphere"):
        return obj.size[0] / 2
    angle = radians(obj.yaw - axis)
    return (obj.size[0] * abs(cos(angle)) + obj.size[1] * abs(sin(angle))) / 2


def _cleared(obj, state, ignored=()):
    """Sufficient separation for an object whose bottom is on the table."""
    radius = hypot(*obj.size[:2]) / 2
    return all(other.id in (obj.id, *ignored) or other.z > obj.top or
               dist(obj.xy, other.xy) >= radius + hypot(*other.size[:2]) / 2 + .005
               for other in state.objects)


class _Trajectory:
    def __init__(self, objects, *, occluder=None):
        self.initial = self.state = State(tuple(objects), occluder=occluder)
        self.steps = []
        self._ids = {obj.id for obj in objects}

    def obj(self, key):
        return next(o for o in self.state.objects if o.id == key)

    def _objects(self, changed, old=None):
        return tuple(changed if obj.id == (changed.id if old is None else old) else obj
                     for obj in self.state.objects)

    def _add(self, tool, args, result, *, motion=0, error=None, supervise=True, **changes):
        before = self.state
        if motion:
            changes.setdefault("scan_complete", False)
            changes.setdefault("focus_id", None)
            changes.setdefault("wrist", False)
            changes.setdefault("placement_verified", False)
            changes.setdefault("homed", False)
        after = replace(before, seq=before.seq + bool(motion), step=before.step + motion, **changes)
        if callable(result):
            result = result(after)
        self.steps.append(Step(before, tool, args, after, result, error, supervise))
        self.state = after

    def find(self, query, keys, *, scan=False, rename=None):
        tool = "scan_scene" if scan else "find_objects"
        args = {"query" if scan else "text": query}
        objects, occluder = self.state.objects, self.state.occluder
        if scan and occluder:
            obj = self.obj(occluder)
            noticed = replace(obj, visible=True, id=rename or obj.id)
            if rename:
                assert rename not in self._ids
                self._ids.add(rename)
            objects = self._objects(noticed, old=occluder)
            keys = tuple(noticed.id if key == occluder else key for key in keys)
            occluder = None
        visible = {o.id for o in objects if o.visible}
        requested = tuple(key for key in keys if key in visible)
        matched = {o.id for o in objects if o.visible and query in (o.name, o.kind)
                   and not (o.relation in ("on", "nested") and any(
                       p.id == o.support and p.kind == o.kind for p in objects))}
        assert set(requested) == matched, (query, requested, matched)
        known = tuple(dict.fromkeys((*self.state.known, *requested)))
        known = tuple(key for key in known if key in visible)
        stale = tuple(key for key in self.state.stale if key not in requested)
        missing = tuple(key for key in self.state.missing if key not in requested)

        def result(after):
            found = [describe(after, obj) for obj in observed_objects(after) if obj.id in requested]
            return {"objects": found, "unmeasured": 0, **({"visible_ids": list(requested),
                    "skipped_arms": []} if scan else {})}

        error = None if requested else "No measured instances. Inspect the image and change the search."
        self._add(tool, args, result, motion=4 if scan and self.state.occluder else 0, error=error,
                  objects=objects, known=known, stale=stale, missing=missing, occluder=occluder,
                  scan_complete=bool(scan and requested and all(k in visible for k in keys)))

    def hide(self, key, *, measure=True):
        """A new view shows an occluded track, with its last position stale."""
        obj = self.obj(key)
        assert key in self.state.known
        # A measurement request may produce the new sensor frame; the
        # uncertainty is visible before committing another movement.
        args = {"object_id": key} if measure else {}
        tool = "measure_object" if measure else "observe_scene"
        error = "NotFound: No current measurement. Reacquire the object before using it." if measure else None
        self._add(tool, args, {"status": "not_found" if measure else "views_attached"},
                  motion=1, error=error, supervise=not measure,
                  objects=self._objects(replace(obj, visible=False)), occluder=key,
                  missing=tuple(dict.fromkeys((*self.state.missing, key))),
                  known=tuple(value for value in self.state.known if value != key))

    def inspect(self, key):
        obj = self.obj(key)
        assert key in self.state.known and obj.visible
        arm = "left" if obj.x < 0 else "right"
        clean = replace(obj, warning=None)

        def result(after):
            geometry = describe(after, clean)
            if clean.shape in ("tray", "slot", "cup", "bowl"):
                geometry["features"] = {"opening_visible": True, "floor_visible": True}
            return {"view": f"{arm}_wrist", "object": geometry}

        self._add("inspect_object", dict(object_id=key, arm="auto", features=True), result,
                  motion=6, objects=self._objects(clean), wrist=True, focus_id=key, arm=arm,
                  stale=tuple(i for i in self.state.stale if i != key))

    def invalid_pair(self, source, dest):
        args = dict(source_id=source, destination_id=dest, arm="auto")
        message = ("Invalid arguments: Use distinct measured source_id and destination_id."
                   if source == dest else "Invalid arguments: destination_id must be a positive measured object ID.")
        self._add("pick_and_place", args, {"status": "refused"}, error=message, supervise=False)

    def pick(self, key, *, dest=None, relation=None, lift=.07, miss=False):
        obj = self.obj(key)
        assert key in self.state.known and obj.visible and not obj.warning
        assert self.state.grip == "empty" and key not in self.state.stale
        arm = "left" if obj.x < 0 else "right"
        args = dict(arm="auto", source_id=key)
        if dest:
            assert dest in self.state.known and dest != key
            args.update(destination_id=dest, relation=relation)
        else:
            args["lift_height_m"] = lift
        if miss:
            self._add("pick_object", args, {"status": "miss", "arm": arm, "holding_estimate": False},
                      error="NotExecuted: The gripper closed without a confirmed load.", motion=11,
                      supervise=False, grip="miss", arm=arm)
            return
        grasped = replace(obj, z=obj.z + lift + .006, support=None, relation=None)
        self._add("pick_object", args, {"status": "grasp_uncertain", "arm": arm,
                                       "holding_estimate": None, "gripper_lift_m": lift + .006},
                  motion=12, arm=arm, held=key, grip="uncertain", goal=dest, carry_relation=relation,
                  objects=self._objects(grasped))

    def verify_grasp(self):
        assert self.state.held and self.state.grip == "uncertain"
        arm = self.state.arm
        self._add("verify_grasp", {"arm": arm}, {"arm": arm, "holding_estimate": True,
                                               "opening": .31, "status": "views_attached"},
                  grip="confirmed", wrist=True, focus_id=self.state.held)

    def recover(self):
        assert self.state.grip == "miss" and self.state.held is None
        arm = self.state.arm
        self._add("recover", dict(arm=arm, action="open"), {"status": "hand_open", "arm": arm,
                                                         "holding_estimate": False, "opening": 1.},
                  motion=4, grip="empty")

    def transfer(self, key, dest, relation="on", *, group=False, nested=False, slip=False,
                 approach=None, final=False):
        obj, support = self.obj(key), self.obj(dest)
        assert key != dest and dest in self.state.known and support.visible and not support.warning
        assert dest not in self.state.stale
        held = self.state.grip == "confirmed" and self.state.held == key
        assert held or (key in self.state.known and obj.visible and not obj.warning
                        and key not in self.state.stale and self.state.grip == "empty")
        physical_support = support
        if group:
            while children := [o for o in self.state.objects if o.support == physical_support.id]:
                assert len(children) == 1
                physical_support = children[0]
        p = physical_support
        yaw = support.yaw if relation in ("aligned", "slot") else obj.yaw
        x, y, z = p.x, p.y, p.top
        contact = p.id
        actual_relation = relation
        if nested:
            assert p.shape == "bowl" and obj.shape == "bowl" and obj.size[0] < .85 * p.size[0]
            z = p.z + .19 * p.size[2]
            actual_relation = "nested"
        elif relation in ("inside", "slot"):
            assert support.shape in ("tray", "slot")
            fitted = replace(obj, yaw=yaw)
            assert all(2 * _extent(fitted, axis) < length - .018
                       for axis, length in zip((support.yaw, support.yaw + 90), support.size[:2]))
            z = support.z + .15 * support.size[2]
        elif relation == "beside":
            z, contact = 0., None
            gap = hypot(*obj.size[:2]) / 2 + hypot(*p.size[:2]) / 2 + .011
            side = -1 if p.x > 0 else 1
            for x, y in ((p.x + side * gap, p.y), (p.x - side * gap, p.y),
                         (p.x, p.y - gap), (p.x, p.y + gap)):
                proposal = replace(obj, x=x, y=y, z=z, support=None)
                if -.29 <= x <= .29 and .09 <= y <= .47 and _cleared(proposal, self.state):
                    break
            else:
                raise ValueError("No clear adjacent placement")
        else:
            fitted = replace(obj, yaw=yaw)
            assert all(2 * _extent(fitted, axis) <= length + .004
                       for axis, length in zip((p.yaw, p.yaw + 90), p.size[:2]))
        landed = replace(obj, x=x, y=y, z=z, support=contact, relation=actual_relation, yaw=yaw)
        arm = self.state.arm if held else "left" if obj.x < 0 else "right"
        if held:
            tool = "align_and_insert" if relation == "slot" else "place_object"
            args = {"arm": arm}
            if tool == "align_and_insert" or self.state.goal != dest:
                args["destination_id"] = dest
            if relation == "aligned":
                args.update(relation=relation, orientation="align")
        else:
            tool = "pick_and_place"
            args = dict(arm="auto", source_id=key, destination_id=dest)
            if relation != "on":
                args["relation"] = relation
            if relation == "aligned":
                args["orientation"] = "align"
            if approach:
                args["grasp_mode"] = approach
        if slip:
            # The simulator supplies the observed off-target resting pose.
            # Use a known free footprint rather than place through another item.
            rest = replace(obj, z=0., support=None, relation=None)
            assert _cleared(rest, self.state)
            landed = rest
        known = tuple(i for i in self.state.known if not (i == key and group and not slip))
        if not group and key not in known:
            known += (key,)
        release = dict(arm=arm, source=key, target=dest, xy=list(support.xy), seq=self.state.seq,
                       relation=relation)
        self._add(tool, args, {"status": "released_unverified", "arm": arm,
                               "source": key, "target": dest, "relation": relation},
                  motion=21 if held else 32, objects=self._objects(landed),
                  arm=arm, held=None, grip="empty", known=known,
                  goal=None, carry_relation=None, last_release=release,
                  scan_complete=bool(group and not final and not slip))

    def verify_placement(self, key, dest, relation, *, correct=True, group=False):
        assert self.state.held is None and dest in self.state.known
        assert self.state.last_release and self.state.last_release["source"] == key
        assert self.state.seq > self.state.last_release["seq"]
        obj, support = self.obj(key), self.obj(dest)
        if correct:
            assert obj.relation == relation or (group and obj.relation == "nested" and relation == "on")
            assert obj.visible and support.visible
            if group:
                assert obj.xy == support.xy and obj.z > support.z and self.state.scan_complete
            elif relation != "beside":
                assert obj.support == dest
            else:
                assert obj.z == support.z == 0. and _cleared(obj, self.state)
        else:
            assert obj.support is None and obj.z == 0.
        args = {"destination_id": dest}
        if not group or not correct:
            args.update(source_id=key, relation=relation)
        if group and not correct:
            args["needs_correction"] = True
        observed = next(o for o in observed_objects(self.state) if o.id == dest)
        result = {"support": describe(self.state, observed), "relation": relation,
                  "relation_verified": correct if not group or not correct else None,
                  "status": "Check the released object's alignment and stability in the attached views."}
        self._add("verify_placement", args, result, placement_verified=correct)

    def push(self, key, direction, distance):
        obj = self.obj(key)
        dx, dy = {"x+": (1, 0), "x-": (-1, 0), "y+": (0, 1), "y-": (0, -1)}[direction]
        moved = replace(obj, x=obj.x + distance * dx, y=obj.y + distance * dy)
        assert _cleared(moved, self.state)
        assert self.state.grip == "empty" and 0 < distance <= .03
        arm = "left" if obj.x < 0 else "right"
        self._add("contact_move", dict(target_id=key, arm=arm, mode="push", direction=direction,
                                      distance_m=distance),
                  {"status": "contact_move_completed", "arm": arm, "waypoint_travel_m": distance},
                  motion=10, objects=self._objects(moved), arm=arm, stale=(key,))

    def measure(self, key):
        obj = self.obj(key)
        assert key in self.state.known and obj.visible
        self._add("measure_object", {"object_id": key}, describe(self.state, obj),
                  stale=tuple(i for i in self.state.stale if i != key))

    def observe(self, *, verify=False):
        self._add("observe_scene", {}, {"status": "views_attached", "step": self.state.step},
                  placement_verified=verify)

    def finish(self, summary, *, holding=False, status="complete"):
        if status == "complete":
            assert (self.state.grip == "confirmed" and self.state.held is not None
                    if holding else self.state.held is None and self.state.placement_verified)
        self._add("finish", dict(status=status, summary=summary), {"status": status},
                  motion=4 if not holding else 0, homed=not holding,
                  placement_verified=self.state.placement_verified)


def _ids(rng, count):
    return rng.sample(range(11, 793), count)


def _locations(rng, count):
    # Shuffle cells before jitter so colors and roles do not imply an X order.
    available = [(x, y) for x in (-.225, 0., .225) for y in (.15, .368)]
    rng.shuffle(available)
    mirror = rng.choice((-1, 1))
    return [(round(x * mirror + rng.uniform(-.024, .024), 5),
             round(y + rng.uniform(-.022, .022), 5)) for x, y in available[:count]]


def _item(key, color, kind, xy, size, *, shape="box", yaw=0.):
    return Object(key, color, kind, *xy, 0., tuple(round(axis, 5) for axis in size), shape, yaw)


def _distractor(key, color, xy, rng, *, exclude=()):
    shapes = (("sphere", "ball"), ("puck", "disk"), ("cylinder", "roller"), ("box", "cap"))
    shape, noun = rng.choice([entry for entry in shapes if entry[1] not in exclude])
    diameter = rng.uniform(.023, .045)
    return _item(key, color, noun, xy, (diameter, diameter, diameter if shape == "sphere" else .022),
                 shape=shape)


def _sequence(colors, rng):
    top_first = rng.random() < .34
    words = colors[::-1] if top_first else colors
    direction = "top to bottom" if top_first else "bottom to top"
    joined = ", ".join(words[:-1]) + (" and " if len(words) == 2 else ", and ") + words[-1]
    return rng.choice((f"From {direction}: {joined}.",
                       f"Use this order from {direction}: {joined}.",
                       f"The color sequence from {direction} is {joined}."))


def _tower(rng, family, variant):
    n = rng.choices((2, 3, 4), weights=(2, 7, 1), k=1)[0] if family != "nest" else rng.choice((2, 3))
    keys = _ids(rng, n + 2)
    colors = rng.sample(COLORS, n)
    cells = _locations(rng, n + 1)
    nested = family == "nest"
    kind = "bowl" if nested else rng.choice(("block", "brick", "cube"))
    shape = "bowl" if nested else "box"
    width = rng.uniform(.104, .122) if nested else rng.uniform(.052, .07)
    yaw = round(rng.uniform(-85, 85), 1)
    shrink = rng.uniform(.812, .825) if nested else rng.uniform(.8, .9) if family == "size_tower" else 1.
    objects = [_item(keys[i], colors[i], kind, cells[i],
                     (width * shrink**i, width * shrink**i, width * shrink**i * (.42 if nested else .79)),
                     shape=shape, yaw=yaw) for i in range(n)]
    if nested:
        instruction = f"Nest all {COUNTS[n]} bowls into one stack, largest on the bottom."
    else:
        prefix = rng.choice((f"Stack all {COUNTS[n]} {kind}s into one tower.",
                             f"Put the {COUNTS[n]} {kind}s into a single vertical stack.",
                             f"Make one tower from the {COUNTS[n]} {kind}s."))
        suffix = _sequence(colors, rng) if family == "ordered_tower" else "Build up from the widest to the narrowest."
        instruction = f"{prefix} {suffix}"
    instruction += FINISH
    objects.append(_distractor(keys[n], rng.choice(colors), cells[n], rng))
    base, first = keys[:2]
    covered = first if variant == "blocked" else None
    inspect = rng.choice((base, first)) if variant == "inspect" else None
    if covered or inspect:
        objects = [replace(o, visible=o.id != covered, warning="Uncertain outline. "
                           "A closer view can distinguish it." if o.id == inspect else None)
                   for o in objects]
    traj = _Trajectory(objects, occluder=covered)
    traj.find(kind, keys[:n], scan=bool(covered))
    work = list(keys[1:n])
    if variant == "lost":
        traj.hide(first)
        work[0] = keys[-1]
        traj.find(kind, keys[:n], scan=True, rename=work[0])
    elif variant == "invalid":
        traj.invalid_pair(first, rng.choice(("table", first)))
    elif inspect:
        traj.inspect(inspect)
    for i, source in enumerate(work):
        final = i == len(work) - 1
        if variant == "slip" and i == 0:
            traj.transfer(source, base, group=True, nested=nested, slip=True,
                          approach="rim" if nested else None)
            traj.verify_placement(source, base, "on", correct=False, group=True)
            traj.inspect(source)
        traj.transfer(source, base, group=True, nested=nested, final=final,
                      approach="rim" if nested else None)
        if final:
            traj.find(kind, [base], scan=True)
        traj.verify_placement(source, base, "on", group=True)
    # Verify the physical order independently of the release history.
    lower = traj.obj(base)
    for source in work:
        upper = traj.obj(source)
        assert upper.support == lower.id and upper.xy == lower.xy and upper.z > lower.z
        if not nested:
            assert isclose(upper.z, lower.top)
        lower = upper
    assert lower.color == colors[-1] and traj.obj(base).z == 0.
    traj.finish("The stack is stable, with all requested items in order.")
    return instruction, traj


def _transfer(rng, family, variant):
    keys = _ids(rng, 4)
    cells = _locations(rng, 4)
    colors = rng.sample(COLORS, 3)
    key, dest, distractor, alternate = keys
    yaw = round(rng.uniform(-70, 70), 1)
    if family == "inside":
        shape, kind = rng.choice((("box", "token"), ("puck", "disk"), ("cylinder", "stopper")))
        side = rng.uniform(.028, .042)
        obj = _item(key, colors[0], kind, cells[0], (side, side, .024), shape=shape)
        support = _item(dest, colors[1], "tray", cells[1], (.108, .084, .026), shape="tray", yaw=yaw)
        lead = (f"Deposit the {obj.name} into the {support.name}.",
                f"Put the {obj.name} inside the {support.name}, resting it on the floor of the opening.")
        relation = "inside"
    elif family == "slot":
        obj = _item(key, colors[0], "key", cells[0], (.048, .015, .019), yaw=yaw + 57.)
        support = _item(dest, colors[1], "socket", cells[1], (.108, .065, .024), shape="slot", yaw=yaw)
        lead = (f"Fit the {obj.name} all the way into the opening of the {support.name}.",
                f"Seat the {obj.name} in the slot of the {support.name}, following its long axis.")
        relation = "slot"
    elif family == "aligned":
        obj = _item(key, colors[0], rng.choice(("bar", "strip", "slat")), cells[0],
                    (rng.uniform(.047, .065), .020, .017), yaw=yaw + rng.uniform(35., 85.))
        support = _item(dest, colors[1], rng.choice(("pad", "plinth")), cells[1],
                        (.105, .047, .017), yaw=yaw)
        lead = (f"Set the {obj.name} on the {support.name} with their long axes parallel.",
                f"Center the {obj.name} over the {support.name}. Align the length of the two pieces.")
        relation = "aligned"
    else:
        kind, shape = rng.choice((("token", "puck"), ("spool", "cylinder"), ("tile", "box"), ("cap", "cylinder")))
        d = rng.uniform(.028, .045)
        obj = _item(key, colors[0], kind, cells[0], (d, d, rng.uniform(.013, .027)), shape=shape, yaw=yaw)
        support = _item(dest, colors[1], rng.choice(("pad", "platform", "slab")), cells[1],
                        (.074, .069, .019), yaw=yaw)
        relation = family
        lead = ((f"Put the {obj.name} beside the {support.name}, keeping both on the table.",
                 f"Move the {obj.name} next to the {support.name} with clear space between them.")
                if relation == "beside" else
                (f"Put the {obj.name} on top of the {support.name}.",
                 f"Center the {obj.name} on the upper face of the {support.name}."))
    decoy = replace(obj, id=distractor, color=colors[2], x=cells[2][0], y=cells[2][1])
    if variant == "same_color":
        # Require the requested spatial qualifier to disambiguate the two
        # matching instances. Use an axis with real separation.
        decoy = replace(decoy, color=obj.color)
        if abs(obj.x - decoy.x) >= .08:
            qualifier = "leftmost" if obj.x < decoy.x else "rightmost"
        else:
            qualifier = "nearest" if obj.y < decoy.y else "farthest"
        lead = tuple(text.replace(f"the {obj.name}", f"the {qualifier} {obj.name}") for text in lead)
    context = _distractor(alternate, obj.color, cells[3], rng, exclude=(obj.kind, support.kind))
    blocked = dest if variant == "blocked" else None
    ambiguous = family in ("inside", "slot", "aligned") or variant == "inspect"
    support = replace(support, visible=blocked is None,
                      warning="The contact surface needs a clearer oblique view." if ambiguous else None)
    traj = _Trajectory((obj, support, decoy, context), occluder=blocked)
    # Search one category at a time; colors must be resolved among matches.
    queries = [(obj.kind, [key, distractor]), (support.kind, [dest])]
    if blocked:
        queries.reverse()
    elif rng.random() < .4:
        queries.reverse()
    for noun, found in queries:
        traj.find(noun, found, scan=bool(blocked and dest in found))
    if ambiguous:
        traj.inspect(dest)
    if variant == "invalid":
        traj.invalid_pair(key, key)
    if variant == "miss":
        traj.pick(key, dest=dest, relation=relation, miss=True)
        traj.recover()
    if family == "slot" or variant == "separate":
        traj.pick(key, dest=dest, relation=relation)
        traj.verify_grasp()
    traj.transfer(key, dest, relation)
    traj.verify_placement(key, dest, relation)
    traj.finish("The requested object is in the verified placement.")
    return rng.choice(lead) + FINISH, traj


def _lift(rng, variant):
    keys = _ids(rng, 4)
    cells = _locations(rng, 3)
    color, decoy_color = rng.sample(COLORS, 2)
    kind, shape = rng.choice((("bottle", "cylinder"), ("tile", "box"), ("marker", "box"), ("spool", "cylinder")))
    diameter = rng.uniform(.027, .044)
    target = _item(keys[0], color, kind, cells[0], (diameter, .026 if shape == "box" else diameter, .039),
                   shape=shape, yaw=rng.uniform(0., 180.))
    decoy = replace(target, id=keys[1], color=decoy_color, x=cells[1][0], y=cells[1][1])
    distractor = _distractor(keys[2], color, cells[2], rng, exclude=(kind,))
    if variant == "blocked":
        target = replace(target, visible=False)
    elif variant == "inspect":
        target = replace(target, warning="Target outline is uncertain. Check from a closer view.")
    traj = _Trajectory((target, decoy, distractor), occluder=keys[0] if variant == "blocked" else None)
    traj.find(kind, keys[:2], scan=variant == "blocked")
    key = keys[0]
    if variant == "lost":
        traj.hide(key)
        traj.find(kind, keys[:2], scan=True, rename=keys[3])
        key = keys[3]
    if variant == "inspect":
        traj.inspect(key)
    mm = rng.choice((40, 45, 50, 60, 70, 80))
    if variant == "miss":
        traj.pick(key, lift=mm / 1000, miss=True)
        traj.recover()
    traj.pick(key, lift=mm / 1000)
    traj.verify_grasp()
    assert traj.obj(key).z >= mm / 1000
    traj.finish("The gripper is holding the requested object at the required lift.", holding=True)
    instruction = rng.choice((f"Lift the {target.name} at least {mm} mm above its starting height.",
                              f"Raise the {target.name} by at least {mm} mm from its initial height.",
                              f"Pick up the {target.name} by {mm} mm above its original position."))
    return instruction + f" Finish holding the {kind}.", traj


def _push(rng, variant):
    keys = _ids(rng, 3)
    cells = _locations(rng, 3)
    color, decoy_color = rng.sample(COLORS, 2)
    shape, kind = rng.choice((("box", "slider"), ("puck", "disk"), ("box", "bar")))
    target = _item(keys[0], color, kind, cells[0], (.039, .027, .019), shape=shape, yaw=rng.uniform(-65, 65))
    decoy = replace(target, id=keys[1], color=decoy_color, x=cells[1][0], y=cells[1][1])
    distractor = _distractor(keys[2], color, cells[2], rng, exclude=(kind,))
    if variant == "blocked":
        target = replace(target, visible=False)
    elif variant == "inspect":
        target = replace(target, warning="Target outline is uncertain. Check from a closer view.")
    traj = _Trajectory((target, decoy, distractor), occluder=keys[0] if variant == "blocked" else None)
    traj.find(kind, keys[:2], scan=variant == "blocked")
    if variant == "inspect":
        traj.inspect(target.id)
    mm = rng.randint(11, 28)
    direction, phrase = rng.choice((("x+", "to the right"), ("x-", "to the left"),
                                    ("y+", "away from the robot"), ("y-", "toward the robot")))
    traj.push(target.id, direction, mm / 1000)
    traj.measure(target.id)
    moved = traj.obj(target.id)
    assert isclose(dist(target.xy, moved.xy), mm / 1000) and moved.z == 0.
    traj.observe(verify=True)
    traj.finish("The requested item moved along the table by the specified amount.")
    return f"Push the {target.name} {mm} mm {phrase}, leaving it on the table." + FINISH, traj


def _absence(rng):
    keys = _ids(rng, 4)
    cells = _locations(rng, 3)
    absent, rival, context = rng.sample(COLORS, 3)
    d = rng.uniform(.029, .042)
    kind = rng.choice(("tile", "cap", "token"))
    visible = _item(keys[0], rival, kind, cells[0], (d, d, .023))
    # Same-colored but different shape makes substituting the distractor wrong.
    distractor = _item(keys[1], absent, "roller", cells[1], (d, d, .064), shape="cylinder")
    other = _distractor(keys[2], context, cells[2], rng, exclude=(kind,))
    traj = _Trajectory((visible, distractor, other))
    traj.find(f"{absent} {kind}", [])
    traj.find(kind, [visible.id], scan=True)
    assert all((obj.color, obj.kind) != (absent, kind) for obj in traj.state.objects)
    traj.finish("The requested item is still unconfirmed after checking the work area.", status="stuck")
    return f"Lift the {absent} {kind} and finish holding it.", traj


FAMILIES = (
    "ordered_tower", "inside", "lift", "size_tower", "beside", "aligned",
    "ordered_tower", "nest", "push", "on", "slot", "absent", "ordered_tower", "lift",
)
_VARIANTS = {
    "tower": ("clean", "clean", "inspect", "blocked", "lost", "invalid", "slip"),
    "transfer": ("clean", "inspect", "blocked", "invalid", "miss", "separate", "same_color"),
    "lift": ("clean", "inspect", "blocked", "lost", "miss"),
    "push": ("clean", "blocked", "inspect"),
}


def episodes(seed: int, split: str) -> Iterator[Episode]:
    """Generate deterministic trajectories from independent split seed domains."""
    if split not in ("train", "val", "test"):
        raise ValueError("Expected train, val or test")
    stream = random.Random(f"rua-curriculum-v1:{seed}:{split}")
    turn = 0
    while True:
        scene_seed = stream.getrandbits(63)
        rng = random.Random(scene_seed)
        family = FAMILIES[turn % len(FAMILIES)]
        if family in ("ordered_tower", "size_tower", "nest"):
            instruction, traj = _tower(rng, family, rng.choice(_VARIANTS["tower"]))
        elif family == "lift":
            instruction, traj = _lift(rng, rng.choice(_VARIANTS["lift"]))
        elif family == "push":
            instruction, traj = _push(rng, rng.choice(_VARIANTS["push"]))
        elif family == "absent":
            instruction, traj = _absence(rng)
        else:
            instruction, traj = _transfer(rng, family, rng.choice(_VARIANTS["transfer"]))
        yield Episode(f"{split}-{turn:06d}", family, instruction, traj.initial, tuple(traj.steps), scene_seed)
        turn += 1
