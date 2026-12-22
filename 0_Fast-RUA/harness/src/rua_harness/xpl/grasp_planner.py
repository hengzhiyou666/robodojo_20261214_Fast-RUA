"""Pick geometry shared by structured actions and the managed Python API.

The model selects a source and confirms a free interior when requesting wall
contact. RGB silhouettes constrain the visible rim, not the contents. Never
fall back to a centre pinch when rim fitting or reachability fails.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import dist, isfinite
import os

from ..motion.pinch import plan_pinch
from ..motion.rim import Plan, XYZ, plan
from ..robot.results import Mask, Thing
from ..vision.pinch_proposals import pinch_proposals
from .oblique import observe
from .rim_vision import Rim, initial, refine, wrist_scene


@dataclass(frozen=True)
class PlannedGrasp:
    mode: str
    geometry: Rim
    path: Plan
    measurement: Thing | None = None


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
                or not item.found or not item.size or not all(isfinite(v) and v > 0 for v in item.size)
                or item.on != "table"):
            raise ValueError("Measure a free-standing source on the table before grasping.")
        return item, initial(host, item)

    @staticmethod
    def _check_goal(shape: Rim, goal: XYZ | None):
        if goal is not None and dist(goal[:2], (shape.x, shape.y)) < shape.radius:
            raise ValueError("Source and destination overlap. Check the measurements.")

    def prepare(self, arm: str, item: Thing, prior: Rim, goal: XYZ | None, *,
                mode: str, view_index: int, min_lift_m: float = 0.) -> PlannedGrasp:
        host = self.host
        options = {"min_lift_m": min_lift_m} if min_lift_m else {}
        self._check_goal(prior, goal)
        if self.route(item, mode) == "pinch":
            wrist, _, _ = observe(host, prior, arm, view_index=view_index)
            fresh = host.dispatch("measure", (item,), {"cams": ["head", wrist.name]})
            self._check_identity(item, fresh)
            if fresh.seq != host.snap.seq or fresh.step != host.snap.step or fresh.on != "table":
                raise ValueError("Need a current source measurement on the table.")
            shape = initial(host, fresh)
            self._check_goal(shape, goal)
            if self.route(fresh, mode) == "pinch":
                if os.getenv("RUA_GRASPGENX_ROOT") or os.getenv("RUA_DA3_ROOT"):
                    # Defer inference until the basic measurement, identity and
                    # aperture checks pass. Never use a pre-motion source mask.
                    def evidence():
                        return pinch_proposals(
                            host.rig, fresh, log=host.log,
                            scene_provider=lambda: wrist_scene(host, fresh.masks[wrist.name]))

                    options["evidence_provider"] = evidence
                path = plan_pinch(host, arm, fresh, goal, **options)
                return PlannedGrasp("pinch", shape, path, fresh)
            # An occluded prior underestimated width. A fresh circular fit
            # is mandatory before approaching a possible wall.
            prior = shape

        rim, mask = refine(host, prior, arm, view_index=view_index)
        self._check_goal(rim, goal)
        height = rim.top - host.rig.table_z

        def votes(points):
            from ..vision.rim_score import rim_scores
            return rim_scores((rim.x, rim.y), rim.radius, rim.top, height, points, log=host.log,
                              scene_provider=lambda: wrist_scene(host, mask), rig=host.rig)

        path = plan(host, arm, rim, goal, score=votes if os.getenv("RUA_GRASPGENX_ROOT") else None, **options)
        return PlannedGrasp("rim", rim, path)
