"""Episode-local spatial memory for repeated transfers to a common support.

A track represents an observed footprint. Its ID never goes to a robot call.
Only a current, unambiguous Thing can become an actionable source or support.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import dist
import re


def common_support_goal(instruction):
    """Opt into source restrictions only for an explicit single-group objective."""
    if not isinstance(instruction, str):
        return False
    text = re.split(r"(?m)^\s*#*\s*(?:scoring|rewards?|scores?)\b", instruction.casefold(), 1)[0]
    text = " ".join(text.split())
    if re.search(r"\b(?:unstack|separate|multiple stacks|each stack|not stack|never stack|"
                 r"do not|don't|two stacks|several stacks|different stacks|between turns)\b", text):
        return False
    return any(re.search(r"\b(?:stack|nest|pile|combine|group|place|put|assemble|gather|build|form|make)\b", s)
               and (re.search(r"\b(?:into|in|as|onto|form|make|build) (?:one|a single|the same)"
                              r"\b.{0,60}\b(?:stack|tower|pile|group)\b", s)
                    or re.search(r"\b(?:stack|nest|pile) (?:all|every)\b.{0,64}\btogether\b", s))
               for s in re.split(r"[.!?;]", text))


@dataclass(frozen=True)
class Footprint:
    xy: tuple[float, float]
    radius: float

    @classmethod
    def read(cls, obj):
        return cls(tuple(obj.center[:2]), max(obj.size[:2]) / 2)

    def matches(self, other):
        return dist(self.xy, other.xy) <= min(self.radius, other.radius)


class ObjectMemory:
    """Associate stationary objects by footprint across head and wrist views.

    Retain missing tracks, including a pending source, through occlusion. A
    release records intent. Rechecking a group confirms its location only.
    """

    def __init__(self):
        self.enabled = False
        self._tracks: dict[int, Footprint] = {}
        self._aliases: dict[int, int] = {}
        self._members: set[int] = set()
        self._anchor: Footprint | None = None
        self._last_support = None
        self._pending = None
        self._current = {}
        self._next = 0
        self.support_ids = ()
        self.destination = None
        self.sources = ()
        self.rechecked = False
        self.repair = False
        self.alternate = False
        self.carrying = False

    @property
    def active(self):
        return self.enabled and self._anchor is not None and not self.repair

    @property
    def pending(self):
        return bool(self._tracks.keys() - self._members)

    @property
    def evidence(self):
        return set(self._current.values()) | ({"support"} if self.support_ids else set())

    @property
    def side(self):
        if len(self.sources) == 1 and not self.alternate:
            footprint = self._tracks[self._current[self.sources[0]]]
            if abs(footprint.xy[0]) > footprint.radius:
                return "right" if footprint.xy[0] > 0 else "left"
        return None

    def select(self, source_id):
        """Remember only an allowed model choice, even if planning later fails."""
        if self.active and source_id in self.sources:
            self._pending = self._current[source_id]

    def _release(self, event):
        self._pending = None
        self.rechecked = self.alternate = False
        if event.target is None or event.source is None:
            # A local recovery release gives no evidence of a new group.
            self.repair = True
            return
        support = self._tracks.get(self._aliases.get(event.target))
        prior = self._anchor
        if not prior or dist(prior.xy, event.xy) > prior.radius:
            # Without a measured nearby footprint do not identify a new
            # support by number alone, even during a correction.
            if support is None or dist(support.xy, event.xy) > support.radius:
                self.repair = True
                return
            self._members.clear()
            prior = support
        self._anchor = Footprint(event.xy, prior.radius)
        self._last_support = event.target
        self.repair = False
        for key in (event.source, event.target):
            track = self._aliases.get(key)
            if track is not None:
                self._members.add(track)

    def _associate(self, footprints, *, survey):
        self._current = {}
        for key, area in footprints.items():
            if key in self.support_ids:
                continue
            # The same label or recycled detector ID alone never matches a track.
            choices = [t for t, old in self._tracks.items()
                       if t not in self._members and old.matches(area)]
            if len(choices) > 1:
                continue
            if choices:
                track = choices[0]
            else:
                previous = self._aliases.get(key)
                if previous in self._members and key != self._last_support:
                    # A previously placed item visible separately can be retried.
                    self._members.remove(previous)
                    track = previous
                    self._tracks[track] = area
                elif previous in self._tracks and previous not in self._members:
                    # A displaced ID in a wrist crop could be a neighbour.
                    # Wait for an explicit wide re-identification with the
                    # original position vacant before relinking that ID.
                    old = self._tracks[previous]
                    if not survey or any(old.matches(other) for other in footprints.values()):
                        continue
                    track = previous
                    self._tracks[track] = area
                else:
                    self._next += 1
                    track = self._next
                    self._tracks[track] = area
            self._aliases[key] = self._current[key] = track

    def update(self, current, release, *, verified=None, repair=False, carrying=False, failed=False, survey=False):
        if not self.enabled:
            return
        self.carrying = carrying
        if release:
            self._release(release)
        if failed:
            self.alternate = True
        areas = {i: Footprint.read(obj) for i, obj in current.items()}
        self.support_ids = tuple(sorted(i for i, area in areas.items() if self._anchor and
                                      dist(self._anchor.xy, area.xy) <= max(area.radius, self._anchor.radius)))
        if verified in self.support_ids:
            self._last_support = verified
            self.rechecked = True
            if repair:
                self.repair = True
                self._pending = None
        self.destination = (self._last_support if self._last_support in self.support_ids else
                            self.support_ids[0] if len(self.support_ids) == 1 else None)
        self._associate(areas, survey=survey and bool(self.support_ids))
        # Multiple outlines over one footprint must not turn into new work.
        candidates = {}
        for i, track in self._current.items():
            if self._pending is None or self._pending == track:
                candidates.setdefault(track, []).append(i)
        self.sources = tuple(sorted(ids[0] for ids in candidates.values() if len(ids) == 1))
        if self.active and len(self.sources) == 1 and len(self._tracks.keys() - self._members) == 1:
            self.select(self.sources[0])

    def render(self):
        if not self.enabled or not self._anchor:
            return ""
        if self.repair:
            return "Group needs correction. Re-identify the objects and verify the result."
        status = "location rechecked" if self.rechecked else "awaiting review"
        lines = [f"One intended group ({status}). Overlapping support outlines {list(self.support_ids)} "
                 "are not separate sources."]
        if self.carrying:
            lines.append("Preserve the active grasp and its measured placement goal.")
        elif self.sources and self.destination:
            lines.append(f"Continue this group. Use source_id from {list(self.sources)}, "
                         f"destination_id={self.destination}, arm=auto. Remeasure the top during transfer.")
        elif self.support_ids and not self.destination:
            lines.append("Select the support outline with verify_placement before the next transfer.")
        elif self.pending or not self.support_ids:
            lines.append("Pending objects or support are out of view. Use find_objects to refresh both.")
        else:
            lines.append("No independent tracks remain. Check for omissions, alignment and stability.")
        return "\n".join(lines)
