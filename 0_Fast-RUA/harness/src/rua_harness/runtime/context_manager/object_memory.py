"""Episode-local spatial memory for repeated transfers to a common support.

A track represents an observed footprint. Its ID never goes to a robot call.
Only a current, unambiguous Thing can become an actionable source or support.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import dist
import re

import numpy as np

from .scene_memory import observed_category, observed_color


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


def _same_outline(first, second):
    """A fragment of a larger outline must agree in all shared views.

    Use only current masks. A conflicting wrist view takes precedence over
    apparent overlap in the head image. Never retain image data in memory.
    """
    left, right = getattr(first, "masks", {}), getattr(second, "masks", {})
    common = left.keys() & right.keys()
    if "head" not in common:
        return False
    for cam in common:
        a, b = left[cam], right[cam]
        p, q = getattr(a, "pixels", None), getattr(b, "pixels", None)
        if (getattr(a, "seq", None) is None or a.seq != getattr(b, "seq", None)
                or a.seq != getattr(first, "seq", None) or b.seq != getattr(second, "seq", None)
                or getattr(a, "frame_id", "") != getattr(b, "frame_id", "")
                or not all(isinstance(v, np.ndarray) and v.ndim == 2 and v.dtype == bool for v in (p, q))
                or p.shape != q.shape):
            return False
        smaller = min(np.count_nonzero(p), np.count_nonzero(q))
        if not smaller or np.count_nonzero(p & q) < .85 * smaller:
            return False
    return True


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
        self._replacements: dict[int, tuple[int, int]] = {}
        self._placed_as: dict[int, int] = {}
        self._colors: dict[int, str] = {}
        self._disputed_colors = set()
        self._color_hints = ""
        self._anchor: Footprint | None = None
        self._last_support = None
        self._pending = None
        self._current = {}
        self._next = 0
        self.support_ids = ()
        self.fragments = ()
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
    def member_count(self):
        """Distinct known tracks transferred to the same site, including its base."""
        return len(self._members)

    def note_replacements(self, missing, current, searched):
        """Credit a unique re-detection only when a later release uses that new ID.

        Never make the old handle actionable. A local crop, two competing
        outlines, or a still-missing track cannot resolve the old omission.
        """
        for old in tuple(self._replacements):
            if old not in missing:
                del self._replacements[old]
        if not searched:
            return
        for old in missing:
            track = self._aliases.get(old)
            if track is None or track in self._members:
                continue
            matches = [i for i, t in self._current.items() if t == track]
            self._replacements.pop(old, None)
            if len(matches) == 1 and matches[0] in searched:
                key = matches[0]
                obj = current[key]
                if (not getattr(obj, "warning", None) and
                        self._tracks[track].matches(Footprint.read(obj))):
                    self._replacements[old] = (track, key)

    def unresolved(self, missing):
        """Completion accounting only. Missing IDs remain blocked on every motion path."""
        return {i for i in missing if i not in self._replacements or not self._accounted(i)}

    def _accounted(self, old):
        track, key = self._replacements[old]
        return (track in self._members and track not in self._disputed_colors and self._placed_as.get(track) == key
                and self._aliases.get(old) == self._aliases.get(key) == track)

    def observe_colors(self, snap, current, missing):
        """Remember independent items only. A merged stack must not recolor its base."""
        for key in self.sources:
            track = self._current[key]
            if track in self._disputed_colors:
                continue
            color = observed_color(snap, current[key])
            if color and self._colors.setdefault(track, color) != color:
                self._disputed_colors.add(track)
                self._colors.pop(track, None)
        hints = []
        for key in sorted(missing)[:4]:
            if color := self._colors.get(self._aliases.get(key)):
                hints.append(f"Search only: missing #{key} previously appeared {color}.")
        self._color_hints = " ".join(hints)

    def order_conflict(self, constraints):
        """Only contradict an explicit vertical order with a distinct requested color."""
        order = constraints.color_order
        if not self.active or constraints.top_first is None or len(order) != len(self._placed_as):
            return False
        expected = order[::-1] if constraints.top_first else order
        return any(self._colors.get(t) in order and self._colors[t] != color
                   for t, color in zip(self._placed_as, expected))

    def next_color_layer(self, snap, current, order, category):
        """Advise only a unique measured pair for the next layer."""
        if not self.enabled or self.repair or self.carrying or len(order) < 2:
            return None

        colors = {}
        for key in self.sources:
            obj = current.get(key)
            if (obj is None or obj.on != "table" or self._current[key] in self._disputed_colors
                    or (category is not None and observed_category(obj) != category)):
                continue
            if color := observed_color(snap, obj):
                colors.setdefault(color, []).append(key)

        if self.active:
            count = len(self._placed_as)
            if (not self.rechecked or not 2 <= count < len(order) or self.destination not in current
                    or current[self.destination].warning):
                return None
            if tuple(self._colors.get(track) for track in self._placed_as) != order[:count]:
                return None
            source = colors.get(order[count], [])
            support = [self.destination]
        else:
            source, support = colors.get(order[1], []), colors.get(order[0], [])
        if len(source) != 1 or len(support) != 1 or source == support:
            return None
        if _same_outline(current[source[0]], current[support[0]]):
            return None
        return source[0], support[0]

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
        if event.target is None or event.source is None or event.target == event.source:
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
            self._placed_as.clear()
            self._members.add(self._aliases[event.target])
            self._placed_as[self._aliases[event.target]] = event.target
            prior = support
        self._anchor = Footprint(event.xy, prior.radius)
        self._last_support = event.target
        self.repair = False
        # The support may be renumbered after each release. Reusing the ID
        # of an occluded independent object must never consume its track.
        source = self._aliases.get(event.source)
        if source is not None:
            self._members.add(source)
            self._placed_as[source] = event.source

    def _fragments(self, current, areas):
        """Withhold overlapping IDs without removing any previously known pending track."""
        if not self.support_ids:
            return ()
        fragments = []
        for key, area in areas.items():
            if key in self.support_ids:
                continue
            if any(dist(area.xy, areas[i].xy) <= area.radius + areas[i].radius
                   and _same_outline(current[key], current[i]) for i in self.support_ids):
                fragments.append(key)
        return tuple(sorted(fragments))

    def _associate(self, footprints, *, survey):
        self._current = {}
        for key, area in footprints.items():
            if key in self.support_ids or key in self.fragments:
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
                    self._placed_as.pop(previous, None)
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
        self.fragments = self._fragments(current, areas)
        if self._last_support not in self.support_ids:
            self.rechecked = False
        if verified in self.support_ids:
            self._last_support = verified
            self.rechecked = not repair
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

    def render(self, *, advice=True):
        if not self.enabled:
            return ""
        if not self._anchor:
            return self._color_hints
        if self.repair:
            return "Group needs correction. Re-identify the objects and verify the result."
        status = "location rechecked" if self.rechecked else "awaiting review"
        lines = [f"One intended group ({status}). Overlapping support outlines {list(self.support_ids)} "
                 "are not separate sources."]
        if self._color_hints:
            lines.append(self._color_hints)
        if self._placed_as and all(t in self._colors for t in self._placed_as):
            history = ", ".join(self._colors[t] for t in self._placed_as)
            lines.append(f"Pre-move RGB colors of base then releases: {history}. Check the current views.")
        if self.fragments:
            lines.append(f"Additional outlines {list(self.fragments)} overlap the same group. Check the views.")
        if not advice:
            lines.append(f"Separate tracked candidates {list(self.sources)}. Pending transfer: {bool(self.pending)}.")
        elif self.carrying:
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
