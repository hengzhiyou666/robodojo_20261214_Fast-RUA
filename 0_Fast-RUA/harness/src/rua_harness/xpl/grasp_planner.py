"""Pick geometry shared by structured actions and the managed Python API.

The model selects a source and confirms a free interior when requesting wall
contact. RGB silhouettes constrain the visible rim, not the contents. Never
fall back to a centre pinch when rim fitting or reachability fails.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import dist, isfinite
import os
from typing import TYPE_CHECKING

from ..kernel.host import Stop
from ..motion.ik import POS_TOL
from ..motion.pinch import plan_pinch
from ..motion.rim import Plan, XYZ, plan
from ..robot.results import Mask, Thing
from ..vision.matching import SAME_IOU, iou
from ..vision.pinch_proposals import pinch_proposals
from .oblique import observe
from .rim_vision import Rim, initial, refine, wrist_scene
from .source_support import SourceSupport, contact_frame, support_id, verify_support
from .support_fit import possible_base

if TYPE_CHECKING:
    from ..vision.placement_cloud import PlacementCloud


@dataclass(frozen=True)
class PlannedGrasp:
    mode: str
    geometry: Rim
    path: Plan
    measurement: Thing | None = None
    cloud: PlacementCloud | None = None
    support: SourceSupport | None = None


class _SourceView:
    """One wrist scene shared by depth proposals and placement preflight."""

    def __init__(self, host, item, mask, capture, remeasure):
        self.host, self.item, self.mask = host, item, mask
        self.remeasure = remeasure
        self.capture, self.cloud, self.scene = capture, None, None
        if capture is True:
            self.read()

    def read(self):
        if self.scene is not None:
            return self.scene
        if self.mask is None:
            raise ValueError("Missing current wrist mask for the source.")
        try:
            self.scene = wrist_scene(self.host, self.mask)
            if self.scene is None:
                raise ValueError("Missing wrist scene.")
            if self.capture:
                from ..vision.placement_cloud import placement_cloud

                current = self.item
                if (current.seq, current.step) != (self.host.snap.seq, self.host.snap.step):
                    # The ordinary rim fit uses two contours rather than measure().
                    # Refresh only if a depth scene is already available.
                    current = self.remeasure(self.mask.cam)
                    if current.on != self.item.on:
                        raise ValueError("Source support changed while observing the rim.")
                # A fitted rim may be registered separately from the hull.
                # Only bind its precise depth mask if both observations agree.
                cam = self.mask.cam
                other = current.masks.get(cam)
                if other is not self.mask:
                    if (other is None or other.cam != cam or other.seq != self.mask.seq
                            or other.frame_id != self.mask.frame_id or iou(other.pixels, self.mask.pixels) < SAME_IOU):
                        raise ValueError("Source outlines disagree in the wrist view.")
                    current = replace(current, masks={**current.masks, cam: self.mask})
                self.cloud = placement_cloud(self.host, current, cam=self.mask.cam, scene=self.scene)
                if self.cloud is None:
                    raise ValueError("Missing validated source cloud.")
        except Stop:
            raise
        except Exception as exc:
            if self.capture is True or self.scene is None:
                raise ValueError(f"Source wrist cloud unavailable: {exc}") from exc
            self.host.log(dict(kind="optional_source_cloud", error=str(exc)[:300]))
        return self.scene


class GraspPlanner:
    def __init__(self, host):
        self.host = host

    def route(self, item, mode: str) -> str:
        """Provisional strategy for retry grouping and selecting an inspection."""
        if mode not in ("auto", "pinch", "rim"):
            raise ValueError("Select grasp_mode auto, pinch or rim.")
        if mode != "auto" or not isinstance(item, Thing) or not item.size:
            return mode
        # A partial outline can have an artificially narrow minor axis. The
        # larger dimension is the reliable prior for an occluded round object.
        span = max(item.size[:2]) if item.round else min(item.size[:2])
        return "pinch" if span < self.host.rig.gripper.open_gap_m else "rim"

    @staticmethod
    def _check_identity(prior: Thing, item: Thing):
        if (not item.found or item.id != prior.id or not prior.found or not prior.size
                or item.center_xyz is None or prior.center_xyz is None
                or dist(item.center[:2], prior.center[:2]) > max(prior.size[:2]) / 2):
            raise ValueError("Source identity changed. Inspect the object again.")

    def locate(self, source: Mask | Thing) -> tuple[Thing, Rim]:
        """Resolve a source before the wrist moves to inspect any destination."""
        host = self.host
        if not isinstance(source, (Thing, Mask)):
            raise ValueError("Select a measured Thing or a current source Mask.")
        if isinstance(source, Mask) and source.seq != host.snap.seq:
            raise ValueError("Old source mask. Find the object again.")
        item = source
        if (isinstance(source, Mask) or source.seq != host.snap.seq
                or (source.step is not None and source.step != host.snap.step)):
            item = host.dispatch("measure", (source,), {})
            if isinstance(source, Thing):
                self._check_identity(source, item)
        if (not isinstance(item, Thing) or item.seq != host.snap.seq
                or (item.step is not None and item.step != host.snap.step)
                or not item.found or not item.size or not all(isfinite(v) and v > 0 for v in item.size)):
            raise ValueError("Measure a free-standing source before grasping.")
        if possible_base(host, item) is None:
            support_id(host.rig, item)
        return item, initial(host, item)

    @staticmethod
    def _check_goal(shape: Rim, goal: XYZ | None):
        if goal is not None and dist(goal[:2], (shape.x, shape.y)) < shape.radius:
            raise ValueError("Source and destination overlap. Check the measurements.")

    def prepare(self, arm: str, item: Thing, prior: Rim, goal: XYZ | None, *,
                mode: str, view_index: int, min_lift_m: float = 0., capture_cloud=False,
                accept_path=None, spatial=False) -> PlannedGrasp:
        host = self.host
        if spatial and (accept_path is None or capture_cloud is not True):
            raise ValueError("A spatial route needs joint preflight and a measured source.")
        path_goal = None if spatial else goal
        if capture_cloud is not True and capture_cloud is not False and capture_cloud != "optional":
            raise ValueError("Invalid source cloud capture mode.")
        options = {"min_lift_m": min_lift_m} if min_lift_m else {}
        self._check_goal(prior, goal)

        def remeasure(cam):
            fresh = host.dispatch("measure", (item,), {"cams": ["head", cam]})
            self._check_identity(item, fresh)
            if fresh.seq != host.snap.seq or fresh.step != host.snap.step:
                raise ValueError("Need a current source measurement.")
            if item.on != "table" and item.on != fresh.on:
                previous = possible_base(host, item) or support_id(host.rig, item)
                current = possible_base(host, fresh) or support_id(host.rig, fresh)
                if previous != current:
                    raise ValueError("Source support changed. Inspect the source again.")
            return fresh

        def prepare_view(fresh, shape, mask):
            fresh, support = verify_support(host, fresh, arm, goal)
            if support is not None:
                shape = replace(shape, support_z=support.rig.table_z)
                options["support"] = support
            view = _SourceView(host, fresh, mask, capture_cloud, remeasure)
            if accept_path is not None:
                options["accept_path"] = lambda path: accept_path(path, view.cloud, shape, support)
            return fresh, shape, view, support

        if self.route(item, mode) == "pinch":
            wrist, _, _ = observe(host, prior, arm, view_index=view_index)
            fresh = remeasure(wrist.name)
            shape = initial(host, fresh)
            self._check_goal(shape, goal)
            if self.route(fresh, mode) == "pinch":
                fresh, shape, view, support = prepare_view(fresh, shape, fresh.masks.get(wrist.name))
                rig, local = contact_frame(host.rig, fresh, shape.support_z)
                if os.getenv("RUA_GRASPGENX_ROOT") or os.getenv("RUA_DA3_ROOT"):
                    # Defer inference until the basic measurement, identity and
                    # aperture checks pass. Never use a pre-motion source mask.
                    def evidence():
                        return pinch_proposals(rig, local, log=host.log, scene_provider=view.read)

                    options["evidence_provider"] = evidence
                # For relational placements the callback checks the actual
                # turned, offset route. A fictitious centre drop is not needed.
                path = plan_pinch(host, arm, local, path_goal, **options)
                return PlannedGrasp("pinch", shape, path, fresh, view.cloud, support)
            # An occluded prior underestimated width. A fresh circular fit
            # is mandatory before approaching a possible wall.
            item, prior = fresh, shape

        rim, mask = refine(host, prior, arm, view_index=view_index)
        self._check_goal(rim, goal)
        fresh = item
        if item.on != "table" or capture_cloud is True:
            fresh = remeasure(f"{arm}_wrist")
            if (fresh.top is None or not isfinite(fresh.top) or fresh.err_mm is None or not isfinite(fresh.err_mm)
                    or abs(rim.top - fresh.top) > POS_TOL + fresh.err_mm / 1000
                    or dist((rim.x, rim.y), fresh.center[:2]) > rim.radius / 2):
                raise ValueError("The fitted rim and measured source disagree.")
        fresh, rim, view, support = prepare_view(fresh, rim, mask)
        rig, _ = contact_frame(host.rig, fresh, rim.support_z)
        height = rim.top - rig.table_z

        def votes(points):
            from ..vision.rim_score import rim_scores
            return rim_scores((rim.x, rim.y), rim.radius, rim.top, height, points, log=host.log,
                              scene_provider=view.read, rig=rig)

        path = plan(host, arm, rim, path_goal,
                    score=votes if os.getenv("RUA_GRASPGENX_ROOT") else None, **options)
        return PlannedGrasp("rim", rim, path, fresh, view.cloud, support)
