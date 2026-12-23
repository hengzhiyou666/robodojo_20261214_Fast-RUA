"""Episode-local transfer evidence. Only current measurements supply actionable IDs."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import dist, isfinite
from numbers import Real

from ..finish_requirements import _SCORING
from .object_memory import ObjectMemory
from .scene_memory import ordered_stack_category


def _id(value):
    if isinstance(value, str) and len(value) <= 12 and value.isascii() and value.isdecimal():
        value = int(value)
    return value if type(value) is int and value > 0 else None


@dataclass(frozen=True)
class _Release:
    source: int | None
    target: int | None
    xy: tuple[float, float]
    seq: int

    @classmethod
    def read(cls, event):
        if not isinstance(event, dict):
            return None
        xy = event.get("xy")
        if (type(event.get("seq")) is not int or not isinstance(xy, (tuple, list)) or len(xy) != 2
                or not all(isinstance(v, Real) and isfinite(v) for v in xy)):
            return None
        return cls(_id(event.get("source")), _id(event.get("target")), tuple(xy), event["seq"])


def _current_objects(host, review, manipulation, missing):
    snap = getattr(host, "snap", None)
    if snap is None or review is None or getattr(snap, "pictures_behind", 0):
        return {}
    objects = host._things()
    if not isinstance(objects, (list, tuple)) or not objects:
        return {}
    ids = set(review.inventory(host)["visible_ids"]).difference(missing)
    scan = review.current_scan(host)
    if scan is not None:
        ids.intersection_update(scan)
    carries = getattr(manipulation, "carries", {})
    if isinstance(carries, dict):
        ids.difference_update(getattr(c, "source", None) for c in carries.values())
    return {o.id: o for o in objects if o.id in ids and type(o.id) is int and o.id > 0
            and all(m.seq == snap.seq and (cam not in getattr(o, "frame_ids", {})
                    or getattr(m, "frame_id", None) == o.frame_ids[cam])
                    for cam, m in o.masks.items())}


class TaskProgressManager:
    """Summarize releases and separate candidates without assuming the task goal.

    A confirmed opening is an event, never proof that the object stayed put.
    The released outline and its support can merge or receive new IDs.
    """

    def __init__(self):
        self.memory = ObjectMemory()
        self._recent: deque[_Release] = deque(maxlen=4)
        self.visible_ids: tuple[int, ...] = ()
        self.remaining_ids: tuple[int, ...] = ()
        self.support_id: int | None = None
        self.support_top: float | None = None
        self.checked = False
        self.review_due = False
        self._group_review = None
        self._candidates = ""
        self._frame = None

    @property
    def group_reviewed(self):
        """The current full-scene evidence has had a final placement review."""
        return self._group_review is not None

    def group_next_pair(self, session, review, constraints, *, missing=()):
        """Return a current advisory (source_id, support_id) for an explicit color order."""
        if not self.memory.enabled or constraints.top_first is None or not constraints.color_order:
            return None
        if constraints.group_size and constraints.group_size != len(constraints.color_order):
            return None
        host = session.host
        snap = host.snap
        manipulation = getattr(session, "manipulation", None)
        if (self._frame != (snap.seq, snap.step) or getattr(snap, "pictures_behind", 0)
                or getattr(manipulation, "carries", None)):
            return None
        current = _current_objects(host, review, manipulation, missing)
        text = getattr(session, "instruction", "")
        description = _SCORING.split(text.casefold(), maxsplit=1)[0] if isinstance(text, str) else ""
        category = ordered_stack_category(description)
        order = constraints.color_order[::-1] if constraints.top_first else constraints.color_order
        return self.memory.next_color_layer(snap, current, order, category)

    def update(self, name, args, error, session, review, *, missing=(), relation_verified=None, searched=()):
        """Read public host state after scene refresh, even if retreat subsequently failed."""
        manipulation = getattr(session, "manipulation", None)
        event = _Release.read(getattr(manipulation, "last_release", None))
        released = event if event and (not self._recent or self._recent[-1] != event) else None
        if released:
            self._recent.append(event)
            self.checked = False

        host = getattr(session, "host", None)
        current = _current_objects(host, review, manipulation, missing)
        snap = getattr(host, "snap", None)
        self._frame = (snap.seq, snap.step) if snap is not None else None
        rejected = bool(error and error.startswith(("Invalid arguments:", "Invalid call:")))
        verified = (_id(args.get("destination_id")) if name == "verify_placement" and not error
                    and isinstance(args, dict) else None)
        repair = bool(verified and (relation_verified is False or
                                    str(args.get("needs_correction")).lower() == "true"))
        self.memory.update(current, released, verified=verified, repair=repair,
                           survey=not error and (name == "find_objects" or review.survey_frame ==
                                                 (session.host.snap.seq, session.host.snap.step)),
                           carrying=bool(getattr(manipulation, "carries", None)),
                           failed=bool(error and name in ("inspect_object", "pick_object", "pick_and_place")
                                       and not rejected))
        if self.memory.enabled:
            snap = session.host.snap
            if not error and review.survey_frame == (snap.seq, snap.step):
                searched = review.current_scan(session.host) or searched
            self.memory.note_replacements(missing, current, searched if not error else ())
            unresolved = self.memory.unresolved(missing)
            review.accounted = set(missing) - unresolved
            missing = unresolved
            self.memory.observe_colors(snap, current, missing)
        self.visible_ids = tuple(sorted(current))
        # Never infer a support from an old target number or the nearest
        # unrelated object. Multiple overlapping outlines remain ambiguous.
        nearby = set()
        occupied = set()
        for release in self._recent:
            nearby = {i for i, o in current.items()
                      if dist(o.center[:2], release.xy) <= max(o.size[:2]) / 2}
            occupied.update(nearby)
        self.remaining_ids = tuple(i for i in self.visible_ids if i not in occupied)
        # Merged or overlapping outlines do not establish stability. Only cue
        # the model to review the task when the last release is actually visible.
        self.review_due = bool(nearby and not self.remaining_ids and not missing and not error
                               and review.survey_frame == (session.host.snap.seq, session.host.snap.step))
        support = next(iter(nearby)) if len(nearby) == 1 and self._recent[-1].target else None
        review_key = None
        if self.memory.active:
            support = self.memory.destination
            self.remaining_ids = self.memory.sources
            snap = session.host.snap
            frame = (snap.seq, snap.step)
            # A merged support can have extra, offset outlines. Require the
            # complete survey to account for every ID, including those rejected
            # as stale or ambiguous by the public observation filter.
            scan = review.current_scan(session.host)
            self.review_due = bool(
                support is not None and self.memory.member_count >= 2 and not self.memory.pending
                and not self.memory.carrying and (not error or rejected) and not missing
                and not getattr(snap, "pictures_behind", 0) and self._recent and self._recent[-1].seq < snap.seq
                and review.survey_frame == frame and not (review.frame == frame and review.occlusion)
                and (scan is None or set(scan) <= current.keys())
                and current.keys() <= set(self.memory.support_ids).union(self.memory.fragments)
                and not getattr(current[support], "warning", None))
            if self.review_due:
                review_key = (frame, support, self._recent[-1].seq)
        elif self.memory.repair:
            self.review_due = False
        if support != self.support_id or repair or (self.group_reviewed and self._group_review != review_key):
            self.checked = False
        self.support_id = support
        self.support_top = current[support].top if support else None
        if verified is not None and verified == support and not repair:
            self.checked = True
        # A successful measurement is a chance for the model to assess the
        # images, not a claim of stability. Do not transfer verification across
        # frames, failed checks, renewed carries or another release.
        if released or verified is not None:
            self._group_review = review_key if not released and verified == support else None
        elif self._group_review != review_key:
            self._group_review = None

        candidates = []
        for i in self.remaining_ids[:8]:
            o = current[i]
            x = o.center[0]
            side = "center" if abs(x) <= max(o.size[:2]) / 2 else "left" if x < 0 else "right"
            candidates.append(f"#{i} ({side})")
        if len(self.remaining_ids) > len(candidates):
            candidates.append(f"+{len(self.remaining_ids) - len(candidates)} more")
        self._candidates = ", ".join(candidates)

    def render(self, *, advice=True) -> str:
        """Keep numeric observations in the latest user state, never in policy instructions."""
        lines = []
        if self._recent:
            history = ", ".join(f"#{r.source or '?'} to #{r.target}" if r.target else
                                f"#{r.source or '?'} in place" for r in self._recent)
            lines.append(f"Recent releases (historical IDs only) {history}. Stability unconfirmed.")
            if self.support_id is not None:
                check = "rechecked" if self.checked else "awaiting review"
                lines.append(f"Current support candidate destination_id={self.support_id} "
                             f"top={self.support_top:.4f} m ({check}).")
            elif self._recent[-1].target:
                lines.append("No unique current support at the last release site.")
        if self._candidates:
            lines.append(f"Separate visible candidates {self._candidates}.")
        if memory := self.memory.render(advice=advice):
            lines.append(memory)
        if self.group_reviewed:
            lines.append(f"Placement review performed for {self.memory.member_count} tracked items at one site. "
                         "Use the latest images to check stability and the required order. "
                         "Multiple outlines at that site may describe the same group.")
        return "\n".join(lines)
