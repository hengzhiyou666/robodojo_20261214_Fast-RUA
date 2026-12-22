"""Object-relative placement from current RGB evidence. No benchmark identifiers.

The low-level model supplies proposals only. Geometry, hand clearance and
inverse kinematics are evaluated for each grasp before it can be closed.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from math import cos, hypot, radians, sin

import numpy as np

from ..geometry import apply, homogeneous
from ..kernel.host import CallFailed, Stop
from ..motion.placement import plan_placement
from ..motion.pose import rotation_of
from ..robot.results import NotFound, Thing
from ..vision import anyplace
from .support import observed_support


def _cloud(host, obj, cam=None):
    from ..vision.placement_cloud import placement_cloud
    try:
        return placement_cloud(host, obj, cam=cam)
    except (Stop, CallFailed):
        raise
    except (ValueError, RuntimeError, OSError) as exc:
        raise ValueError("Need a reliable segmented placement cloud. " + str(exc)[:180]) from exc


def describe_features(host, obj):
    try:
        cloud = _cloud(host, obj)
    except (ValueError, CallFailed, NotFound) as exc:
        return dict(status="unavailable", reason=str(exc)[:200])
    return dict(status="measured", yaw_deg=cloud.yaw_deg, uncertainty_m=cloud.uncertainty_m,
                opening=asdict(cloud.opening) if cloud.opening else None)


def _rotation(yaw):
    c, s = cos(radians(yaw)), sin(radians(yaw))
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def _bottom(host, shape):
    return host.rig.table_z if shape.support_z is None else shape.support_z


def _axis_delta(a, b):
    return (b - a + 90.) % 180. - 90.


@dataclass
class Payload:
    """Local to a single grip. Keep the *achieved* reference after closing."""
    source: Thing
    cloud: object
    bottom: np.ndarray
    grasp: np.ndarray
    support: object = None
    pending: Placement | None = None
    turned: bool = False


@dataclass(frozen=True)
class Candidate:
    transform: np.ndarray
    origin: str
    approach: tuple = (0., 0., -1.)


def _footprint(source, cloud, centre):
    # A partial depth view is insufficient to establish an exterior footprint.
    # Include the independent silhouette bounds even on its hidden side.
    a, b = np.asarray(source.size[:2]) / 2
    if source.round or cloud.yaw_deg is None:
        r = max(a, b) if source.round else hypot(a, b)
        angles = np.arange(32) * (np.pi / 16)
        xy = np.c_[np.cos(angles), np.sin(angles)] * (r / cos(np.pi / 32))
    else:
        xy = np.array([[-a, -b], [-a, b], [a, b], [a, -b]]) @ _rotation(cloud.yaw_deg)[:2, :2].T
    return np.c_[xy + centre[:2], np.full(len(xy), centre[2])]


def _fits(xy, center, size, yaw, circular, margin):
    delta = np.asarray(xy) - center
    if circular:
        return np.linalg.norm(delta, axis=1).max() + margin < min(size) / 2
    return np.all(np.abs(delta @ _rotation(yaw)[:2, :2]).max(axis=0) + margin < np.array(size) / 2)


def _bare_patch(points, xy, radius, table, error):
    """Require positive evidence of table throughout a prospective landing area."""
    offset = points[:, :2] - xy
    local = np.linalg.norm(offset, axis=1) <= radius
    if np.any(points[local, 2] > table + error):
        return False
    sample = offset[local & (np.abs(points[:, 2] - table) <= error)]
    # Each sector and the centre must contain real observations.
    if len(sample) < 32 or np.linalg.norm(sample, axis=1).min() > radius / 4:
        return False
    outer = sample[np.linalg.norm(sample, axis=1) > .65 * radius]
    return len(np.unique(np.floor(np.arctan2(outer[:, 1], outer[:, 0]) * 4 / np.pi) % 8)) == 8


class Placement:
    """One measured receiving object. Discard after an intervening operation."""

    def __init__(self, host, arm, target, relation, orientation, *, inspect=False, view_index=0):
        if not isinstance(target, Thing):
            raise ValueError("Choose a measured destination for a spatial relation.")
        if relation not in ("on", "inside", "slot", "beside", "aligned", "hang"):
            raise ValueError("Unsupported placement relation.")
        if orientation not in ("auto", "upright", "preserve", "align"):
            raise ValueError("Unsupported placement orientation.")
        if relation == "hang" and not anyplace.enabled():
            raise ValueError("Hanging requires the optional placement predictor. No top placement attempted.")
        self.host, self.arm = host, arm
        self.relation, self.orientation = relation, orientation
        self.target = observed_support(host, target, inspect_arm=arm if inspect else None, view_index=view_index)
        self.cloud = _cloud(host, self.target, f"{arm}_wrist" if inspect else None)
        self.goal = (*self.target.center[:2], self.target.top)
        self.options = None
        self.selected = None
        self.trials = 0
        self.ready_at = None
        if relation in ("inside", "slot"):
            op = self.cloud.opening
            if op is None or op.floor_z is None or op.max_descent_m <= 0:
                raise ValueError("No unambiguous opening with a visible floor. Inspect from another side.")
            if not host.rig.table_z <= op.floor_z < self.target.top:
                raise ValueError("Invalid opening depth.")
        if relation == "beside" and self.target.on != "table":
            raise ValueError("Beside requires a destination on the table.")

    def _seats(self, payload):
        target, cloud = self.target, self.cloud
        if self.relation in ("slot", "inside"):
            op = cloud.opening
            return [(*op.center_xy, op.floor_z)]
        if self.relation != "beside":
            return [self.goal]
        radius = np.linalg.norm(payload.source.size[:2]) / 2 + self.margin
        gap = radius + np.linalg.norm(target.size[:2]) / 2 + self.margin
        table = self.host.rig.table_z
        seats = []
        for d in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            xy = np.asarray(self.goal[:2]) + gap * np.array(d)
            if _bare_patch(cloud.background_m, xy, radius, table, self.cloud.uncertainty_m):
                seats.append((*xy, table))
        return seats

    def _geometry(self, payload):
        if self.relation == "hang":
            if self.orientation == "align":
                raise ValueError("Hanging uses the observed shaft, not a long-axis alignment.")
            return []
        yaw = 0.
        if self.relation in ("slot", "inside"):
            op = self.cloud.opening
            if self.orientation == "align" and op.round:
                raise ValueError("A circular opening has no unique alignment axis.")
            if (self.relation == "slot" and not op.round and not payload.source.round
                    and payload.cloud.yaw_deg is None):
                raise ValueError("Cannot align an unidentified source axis to the slot.")
        if self.relation == "aligned" or self.orientation == "align" or (
                self.relation in ("slot", "inside") and not self.cloud.opening.round
                and self.orientation != "preserve" and payload.cloud.yaw_deg is not None):
            dest = (self.cloud.opening.yaw_deg if self.relation in ("slot", "inside")
                    else self.cloud.yaw_deg)
            if dest is None or payload.cloud.yaw_deg is None:
                raise ValueError("Long axis unknown. Obtain an oblique measurement.")
            yaw = _axis_delta(payload.cloud.yaw_deg, dest)
        rotation = _rotation(yaw)
        return [Candidate(homogeneous(rotation, seat - rotation @ payload.bottom), "geometry")
                for seat in self._seats(payload)]

    def _proposal(self, payload, transform):
        source, target = payload.cloud, self.cloud
        # A rigid hanging candidate needs a visible through-hole, load-bearing
        # projection and a clear approach. Never guess a hanging location.
        if self.relation == "hang":
            from ..motion.hanging import hanging_approach
            approach = hanging_approach(source.xyz_m, target.xyz_m, transform,
                                        uncertainty_m=max(source.uncertainty_m, target.uncertainty_m))
            return Candidate(transform, "anyplace", approach)
        if self.relation not in ("inside", "slot"):
            raise ValueError("This relation uses measured geometry.")
        # Reject tilts or floating / penetrating poses. Allow a tiny residual
        # correction only within the local measurement tolerance.
        bottom = transform[:3, :3] @ payload.bottom + transform[:3, 3]
        dz = target.opening.floor_z - bottom[2]
        if abs(dz) > min(.002, self.margin) or transform[2, 2] < cos(radians(2)):
            raise ValueError("Off seat.")
        adjusted = transform.copy()
        adjusted[2, 3] += dz
        return Candidate(adjusted, "anyplace")

    def _safe(self, payload, candidate):
        transform = candidate.transform
        if self.orientation == "preserve" and not np.allclose(transform[:3, :3], np.eye(3), atol=.001):
            return False
        if self.relation == "hang":
            return True  # already screened by hanging_approach
        footprint = apply(transform, self.footprint)
        placed = apply(transform, payload.cloud.xyz_m)
        if self.relation in ("inside", "slot"):
            op = self.cloud.opening
            if abs(footprint[:, 2] - op.floor_z).max() > .001 or placed[:, 2].min() < op.floor_z - .001:
                return False
            if self.orientation == "align" or (self.relation == "slot" and not op.round):
                if payload.cloud.yaw_deg is not None:
                    turn = np.degrees(np.arctan2(transform[1, 0], transform[0, 0]))
                    if abs(_axis_delta(payload.cloud.yaw_deg + turn, op.yaw_deg)) > 5:
                        return False
            xy = np.vstack([placed, footprint])[:, :2]
            if not _fits(xy, op.center_xy, op.size_xy, op.yaw_deg, op.round, self.margin):
                return False
            # A protrusion inside the opening above its floor vetoes insertion.
            inner = np.vstack((self.cloud.xyz_m, self.cloud.background_m))
            inner = inner[inner[:, 2] > op.floor_z + 2 * self.cloud.uncertainty_m]
            if len(inner):
                radius = np.linalg.norm(xy - op.center_xy, axis=1).max()
                near = inner[np.linalg.norm(inner[:, :2] - op.center_xy, axis=1) <= radius + self.margin]
                if len(near):
                    local = (near - transform[:3, 3]) @ transform[:3, :3] - payload.bottom
                    axis = _rotation(payload.cloud.yaw_deg or 0.)
                    if (np.abs(local[:, :2] @ axis[:2, :2]) <=
                            np.array(payload.source.size[:2]) / 2 + self.margin).all(axis=1).any():
                        return False
        elif self.relation != "beside":
            yaw = self.cloud.yaw_deg
            if self.cloud.opening or (yaw is None and not self.target.round):
                return False
            if not _fits(footprint[:, :2], self.goal[:2], self.target.size[:2], yaw or 0.,
                         self.target.round, self.margin):
                return False
        return True

    def _options(self, payload):
        self.margin = payload.cloud.uncertainty_m + self.cloud.uncertainty_m + .002
        if self.relation != "hang" and self.margin > (self.host.rig.tip_reach - self.host.rig.grasp_reach) / 2:
            raise ValueError("Combined placement uncertainty exceeds release clearance. Reinspect both objects.")
        self.footprint = _footprint(payload.source, payload.cloud, payload.bottom)
        self.obstacles = self._nearby_obstacles(payload)
        options = self._geometry(payload)
        if anyplace.enabled() and self.relation in ("inside", "slot", "hang"):
            valid = []
            try:
                transforms = anyplace.predict(payload.cloud.xyz_m, self.cloud.xyz_m)
                for transform in transforms[:6]:
                    try:
                        proposal = self._proposal(payload, transform)
                    except ValueError:
                        continue
                    if self._safe(payload, proposal):
                        valid.append(proposal)
                self.host.log(dict(kind="placement_proposals", count=len(transforms), accepted=len(valid)))
            except anyplace.AnyPlaceUnavailable as exc:
                self.host.log(dict(kind="placement_proposals", status="unavailable", reason=str(exc)[:200]))
            options.extend(valid)
        filtered = [p for p in options if p.origin == "anyplace" or self._safe(payload, p)]
        if not filtered:
            raise ValueError("No measured placement satisfies the requested relation and clearance. Reobserve.")
        return filtered

    def _nearby_obstacles(self, payload):
        """Use the receiving view once. Never promote background to a fixture."""
        p = self.cloud.background_m
        if not len(p):
            return None
        # The source may still appear in an earlier receiving view.
        p = p[p[:, 2] > self.host.rig.table_z + self.cloud.uncertainty_m]
        local = (p - payload.bottom) @ _rotation(payload.cloud.yaw_deg or 0.)
        size = np.array(payload.source.size)
        if payload.cloud.yaw_deg is None:
            size[:2] = min(size[:2])
        source = ((np.abs(local[:, :2]) <= size[:2] / 2).all(axis=1)
                  & (local[:, 2] >= 0.) & (local[:, 2] <= size[2]))
        p = p[~source]
        if not len(p):
            return None
        # Retain one measured point per 1 mm cell for the padded IK checks.
        _, i = np.unique(np.floor(p * 1000).astype(np.int64), axis=0, return_index=True)
        return p[i]

    def _preflight(self, payload, **pickup):
        from ..motion.hanging import INSERTION_M
        self.selected = None
        if self.options is None:
            self.options = self._options(payload)
        for option in self.options:
            if self.relation in ("slot", "inside"):
                op = self.cloud.opening
                # Stop above the floor by at least the uncertainty bound.
                offset = max(self.margin, self.cloud.top_z - op.floor_z - op.max_descent_m)
                if self.cloud.top_z - op.floor_z <= offset + self.margin:
                    continue
                clearance = max(.05, self.target.top - op.floor_z + self.margin)
            elif self.relation == "hang":
                offset, clearance = 0., INSERTION_M
            else:
                offset, clearance = self.margin, .05
            if offset > (self.host.rig.tip_reach - self.host.rig.grasp_reach) / 2:
                continue
            result = plan_placement(
                self.host, self.arm, payload.grasp, np.array([option.transform]),
                source_xyz=payload.cloud.xyz_m, approach=option.approach, clearance_m=clearance,
                upright=self.orientation in ("upright", "preserve") or self.relation != "hang",
                fixture_xyz=self.cloud.xyz_m, obstacles_xyz=self.obstacles, support=payload.support,
                release_offset_m=offset, **pickup)
            self.host.log(dict(kind="placement_preflight", arm=self.arm, relation=self.relation,
                               planner=option.origin, rejected=result.rejected, feasible=result.plan is not None))
            if result.plan is not None:
                self.selected = option
                return result.plan
        return None

    def pair(self, source):
        def accept(path, cloud, shape, support):
            self.trials += 1
            if self.trials > 6:
                raise ValueError("No compatible grasp after six feasible pickup paths. Reinspect or change arm.")
            r = rotation_of(*path.angles)
            bottom = np.array((shape.x, shape.y, _bottom(self.host, shape)))
            # A wrist measurement can change the source dimensions. A stale
            # description must not shrink the footprint used for planning.
            obj = source
            if hasattr(self.host, "_things"):
                obj = next((t for t in self.host._things() if t.id == source.id and t.found
                            and t.size and (t.seq, t.step) == (self.host.snap.seq, self.host.snap.step)), source)
            payload = Payload(obj, cloud, bottom, homogeneous(r, path.grasp), support)
            return self._preflight(payload, pre_world=homogeneous(r, path.pre),
                                   lift_world=homogeneous(r, path.lift)) is not None
        return accept

    def loaded_plan(self, payload):
        plan = self._preflight(payload)
        if plan is None:
            raise ValueError("No safe loaded path for this placement. Keep holding and inspect.")
        return plan

    def metadata(self):
        return dict(relation=self.relation, support_xy=self.goal[:2], support_top=self.goal[2],
                    opening=asdict(self.cloud.opening) if self.cloud.opening else None,
                    yaw_deg=self.cloud.yaw_deg, uncertainty_m=self.cloud.uncertainty_m)
