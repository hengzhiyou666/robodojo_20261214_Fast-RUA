"""Refresh public RGB observations after a release or stalled measurements."""

from __future__ import annotations

from math import dist, isfinite
from numbers import Real

from ..kernel.host import CallFailed


def _finite(v):
    return isinstance(v, Real) and not isinstance(v, bool) and isfinite(v)


def _free(hand):
    at = getattr(hand, "at", None)
    return (getattr(hand, "holding", None) is False
            and isinstance(at, (tuple, list)) and len(at) == 3 and all(map(_finite, at))
            and all(_finite(v) and .05 < v <= 1. for v in
                    (getattr(hand, "goal", None), getattr(hand, "gripper", None))))


class SceneReview:
    """A release is a search prior. Never elevate it to evidence of a stable placement."""

    def __init__(self, host=None):
        self._host = host
        self._missing = {}
        self.accounted = set()  # Superseded handles for display only. Never authorizes motion.
        self.queries = []
        self.ambiguous = set()
        self.release = None
        self.notice = None
        self.frame = None
        self.survey_frame = None
        self.occlusion = None
        self.auto_views = 0
        self.scan_ids = None

    @property
    def missing_ids(self):
        # The live scene also sees measurements made by the Python worker
        # and the motion planner. Simpler adapters report misses through us.
        live = getattr(getattr(self._host, "scene", None), "missing_ids", None)
        return live if isinstance(live, frozenset) else frozenset(self._missing)

    def lost(self, previous):
        """A footprint can reject an identity jump but can never command motion."""
        self.survey_frame = None
        if (previous.found and previous.center_xyz and previous.size
                and all(map(_finite, (*previous.center_xyz, *previous.size))) and min(previous.size) > 0):
            self._missing[previous.id] = (previous.center[:2], max(previous.size[:2]) / 2, previous.seq)
        else:
            self._missing.setdefault(previous.id, None)

    def consistent(self, obj):
        prior = self._missing.get(obj.id)
        return prior is None or dist(prior[0], obj.center[:2]) <= prior[1]

    def recovered(self, key):
        self._missing.pop(key, None)

    def searched(self, text):
        self.scan_ids = None
        self.survey_frame = None
        self.queries = [text] + [query for query in self.queries if query != text][:3]

    def record_scan(self, host, ids, *, complete=True):
        frame = (host.snap.seq, host.snap.step)
        if frame != self.frame or (self.occlusion and self.occlusion["object_id"] in ids):
            self.occlusion = None
        self.frame = frame
        self.survey_frame = frame if complete and ids else None
        self.scan_ids = set(ids)
        self.notice = "scan_scene"

    def current_scan(self, host):
        return self.scan_ids if self.frame == (host.snap.seq, host.snap.step) else None

    def new_release(self, release):
        self.release = release
        self.survey_frame = None
        self.occlusion = self.notice = None
        self.auto_views = 0
        self.scan_ids = None
        # A new lookup must establish which outlines remain visible at the
        # destination before either previous ID can be used as a source.
        self.ambiguous.update(i for i in (release["source"], release["target"]) if i is not None)
        self.recovered(release["source"])
        self.recovered(release["target"])

    def inventory(self, host):
        """Only report objects measured on this frame, separated by observed XY."""
        visible, near, elsewhere = [], [], []
        missing = self.missing_ids
        for obj in host._things():
            if (obj.id in self.ambiguous or not obj.found or obj.center_xyz is None or not obj.size
                    or obj.seq != host.snap.seq or obj.step != host.snap.step or obj.on.startswith("held")
                    or len(obj.center_xyz) != 3 or len(obj.size) != 3
                    or not all(map(_finite, (*obj.center_xyz, *obj.size, obj.top))) or min(obj.size) <= 0):
                continue
            if obj.id in missing:
                prior = self._missing.get(obj.id)
                if not prior or obj.seq <= prior[2] or not self.consistent(obj):
                    continue
                self.recovered(obj.id)
            visible.append(obj.id)
            if self.release:
                overlap = dist(obj.center[:2], self.release["xy"]) <= max(obj.size[:2]) / 2
                (near if overlap else elsewhere).append(obj.id)
        result = dict(visible_ids=sorted(visible), near_release=sorted(near), elsewhere=sorted(elsewhere))
        if self.occlusion and self.frame == (host.snap.seq, host.snap.step):
            key = self.occlusion["object_id"]
            if key not in visible and key not in self.ambiguous:
                result["occlusion"] = self.occlusion.copy()
        return result

    def context(self, host):
        current = self.frame == (host.snap.seq, host.snap.step)
        if not self.release and not (current and self.notice) and not self.missing_ids:
            return []
        inv = self.inventory(host)
        missing = self.missing_ids - self.ambiguous - self.accounted
        if self.current_scan(host) is not None:
            for key in ("visible_ids", "near_release", "elsewhere"):
                inv[key] = [i for i in inv[key] if i in self.scan_ids]
        lines = []
        if missing:
            hints = []
            for key in sorted(missing)[:4]:
                region = ""
                if prior := self._missing.get(key):
                    (x, _), radius, _ = prior
                    side = "left" if x < -radius else "right" if x > radius else "middle"
                    region = f" (last seen {side})"
                hints.append(f"#{key}{region}")
            lines.append("Unconfirmed IDs: " + ", ".join(hints) +
                         ". Reacquire required IDs with measure_object or find_objects. Never use an old pose.")
        if self.release:
            last = self.release
            lines.append(f"Last release: source_id={last['source']} intended support_id={last['target']}. "
                         "Check the image. The released object and support may share one outline.")
        if current and self.notice:
            lines.append("Scene refreshed after " + self.notice + ".")
        if blocker := inv.get("occlusion"):
            arm = blocker["arm"]
            lines.append(f"The {arm} arm covers most of the last head outline of "
                         f"object_id={blocker['object_id']}. Its current position is unknown.")
            if blocker["can_home"]:
                lines.append("Use scan_scene to clear the view and search again. If needed, use find_objects "
                             "with a different noun or inspect_object with a free arm.")
            else:
                lines.append("Inspect the hand and scene before moving. Use find_objects again when clear.")
        if self.release:
            lines.append(f"Visible IDs at the release site: {inv['near_release']}. "
                         f"Other visible IDs: {inv['elsewhere']}.")
        else:
            lines.append(f"Visible object IDs: {inv['visible_ids']}.")
        return lines

    def _search(self, tools):
        # Search only classes the policy has selected in this episode.
        found = set()
        complete = bool(self.queries)
        for query in self.queries.copy():
            try:
                result = tools._find(query, remember=False, overlay=False)
                if result["unmeasured"] or not result["objects"]:
                    complete = False
                found.update(o["object_id"] for o in result["objects"])
            except CallFailed as exc:
                complete = False
                tools.session.host.log(dict(kind="refresh_search_failed", error=exc.kind))
        return found, complete

    def _inspect(self, tools, requested, found):
        """One bounded, observation-only move. Never guess a manipulation target."""
        session = tools.session
        host = session.host
        if isinstance(requested, str) and len(requested) <= 12 and requested.isascii() and requested.isdecimal():
            requested = int(requested)
        if type(requested) is not int or requested <= 0 or requested in self.ambiguous:
            return
        if requested not in found:
            # Use only the old outline for diagnosis. The policy decides
            # whether to move the blocking arm. Never home it implicitly.
            occluder = getattr(getattr(host, "scene", None), "head_occluder", None)
            arm = occluder(requested) if occluder else None
            if arm in ("left", "right"):
                self.occlusion = dict(object_id=requested, arm=arm, can_home=False)
                hand = tools._dispatch("state").arms.get(arm)
                if _free(hand) and not session.manipulation.carries:
                    offset = (getattr(hand, "home_dist_m", None), getattr(hand, "home_turn_deg", None))
                    if all(_finite(v) and v >= 0 for v in offset):
                        self.occlusion["can_home"] = bool(offset[0] > .005 or offset[1] > 2.)
            return
        if self.auto_views or session.manipulation.carries or requested not in self.inventory(host)["visible_ids"]:
            return
        obj = next((o for o in host._things() if o.id == requested and tools._current(o)), None)
        if obj is None:
            return
        hand = tools._dispatch("state").arms
        if not hand or not all(map(_free, hand.values())):
            return
        arm = min(hand, key=lambda a: dist(hand[a].at[:2], obj.center[:2]))
        self.auto_views += 1
        tools._dispatch("side_view", arm, obj, alternate=True)
        try:
            tools._object(obj.id, refresh=True)
        except CallFailed:
            # The following wide search can still recover visible instances.
            pass

    def refresh(self, tools, reason, requested=None):
        host = tools.session.host
        self.scan_ids = None
        self.notice = reason
        self.occlusion = None
        self.survey_frame = None
        found, complete = self._search(tools)
        if reason == "stalled measurements" and self.queries:
            before = host.snap.seq
            try:
                self._inspect(tools, requested, found)
            except CallFailed as exc:
                host.log(dict(kind="refresh_view_failed", error=exc.kind))
            if host.snap.seq != before:
                found, complete = self._search(tools)
        self.frame = (host.snap.seq, host.snap.step)
        inv = self.inventory(host)
        current = [o for o in host._things() if o.id in inv["visible_ids"]]
        try:
            tools._dispatch("look", "head", masks=current or None)
            if complete and found and reason == "release":
                self.survey_frame = self.frame
        except CallFailed as exc:
            host.log(dict(kind="refresh_view_failed", error=exc.kind))
        host.log(dict(kind="scene_refresh", seq=host.snap.seq, reason=reason, **inv))
        return inv
