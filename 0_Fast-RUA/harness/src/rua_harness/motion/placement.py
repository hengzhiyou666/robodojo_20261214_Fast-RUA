"""Preflight a grasp against ordered rigid placements without moving the robot.

All poses are world-from-pad-centre, in metres. Each candidate maps the
*original world coordinates* of the observed object to its intended seat.
This assumes rigid attachment at closure. A slip invalidates the reference.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np

from ..geometry import angle_between, apply, homogeneous, invert
from . import ik
from .chain import arm_gap, link_points, slide
from .grasp_geometry import TABLE_MARGIN_M, path_clears_table
from .pose import angles_of, rotation_of
from .rim import XYZ, _ARM_GAP


@dataclass(frozen=True)
class Waypoint:
    point: XYZ
    angles: XYZ

    @property
    def pose(self):
        return homogeneous(rotation_of(*self.angles), self.point)


@dataclass(frozen=True)
class PlacementPlan:
    index: int
    loaded: tuple[Waypoint, ...]  # from lifted hand, through release pose
    retreat: tuple[Waypoint, ...]  # only after opening is confirmed


@dataclass(frozen=True)
class PlacementResult:
    plan: PlacementPlan | None
    rejected: dict[str, int]


def _rigid(value):
    t = np.asarray(value, float)
    r = t[:3, :3] if t.shape == (4, 4) else None
    if (r is None or not np.isfinite(t).all()
            or not np.allclose(t[3], (0, 0, 0, 1), atol=1e-7, rtol=0)
            or not np.allclose(r.T @ r, np.eye(3), atol=1e-5, rtol=0)
            or np.linalg.det(r) <= 0):
        raise ValueError("Expected a finite 4x4 rigid transform.")
    return t


def target_tcp(grasp_world, transform) -> np.ndarray:
    """Apply the same world displacement to the pad as to the source cloud."""
    return _rigid(transform) @ _rigid(grasp_world)


def _points(value):
    p = np.asarray(value, float)
    if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all():
        raise ValueError("Expected finite world points (N, 3) in metres.")
    return p


class _Rejected(Exception):
    """An infeasible candidate. No robot state has changed."""


def _waypoint(pose):
    # Test the angles actually sent to goto, including its vertical convention.
    waypoint = Waypoint(tuple(map(float, pose[:3, 3])), angles_of(pose[:3, :3]))
    if angle_between(waypoint.pose[:3, :3], pose[:3, :3]) > ik.ROT_TOL:
        raise _Rejected("orientation")
    return waypoint


def _route(start, goal, direction, distance, offset, min_height):
    release = goal.copy()
    release[:3, 3] -= direction * offset
    entry = release.copy()
    entry[:3, 3] -= direction * distance
    # Rise before turning. Traverse above both endpoints, then feed along the
    # chosen axis. In particular, a side entry must not become a diagonal.
    height = max(start[2, 3], min_height, entry[2, 3], release[2, 3] + distance)
    above = entry.copy()
    above[2, 3] = height
    turn = start.copy()
    turn[2, 3] = height
    route = [start, turn, homogeneous(goal[:3, :3], turn[:3, 3]), above, entry]
    # Ignore tiny differences from forward kinematics at the end of the lift.
    loaded = tuple(_waypoint(b) for a, b in zip(route, route[1:])
                   if np.linalg.norm(a[:3, 3] - b[:3, 3]) > 1e-5
                   or angle_between(a[:3, :3], b[:3, :3]) > math.radians(.01))
    retreat = [_waypoint(entry)]
    if height > entry[2, 3] + 1e-5:
        retreat.append(_waypoint(above))
    return (*loaded, _waypoint(release)), tuple(retreat)


@lru_cache(maxsize=1)
def _wrist_bounds():
    """Same projections as the hand check for the two upstream wrist links."""
    from ..vision.pinch_proposals import _AXES
    from ..vision.robotmask import load_model

    bounds = []
    for part in load_model().parts:
        if part.link in ("link4", "link5"):
            points = part.verts.T @ _AXES
            lo, hi = points.min(axis=0) - ik.POS_TOL, points.max(axis=0) + ik.POS_TOL
            bounds.append((int(part.link[-1]) - 1, ([(lo, hi, None)], lo[:3], hi[:3])))
    return bounds


def _surfaces(points):
    """Coalesce dense observations while preserving the whole occupied voxel."""
    uncertainty = 0.
    if len(points) > 512:
        cell = TABLE_MARGIN_M
        points = np.unique(np.rint(points / cell), axis=0) * cell
        uncertainty = math.sqrt(3) * cell / 2
    return points[np.argsort(points[:, 2])], uncertainty


def _sweep(prev, tcp):
    delta = (prev[:3, 3] - tcp[:3, 3]) @ tcp[:3, :3]
    return delta, 2 * math.sin(angle_between(prev[:3, :3], tcp[:3, :3]) / 2)


def _hit(tcp, surfaces, reach, delta, turn, *, open_only=False, bounds=None):
    """Bound each swept X5 part. Preserve the open finger gap on retreat."""
    from ..vision.pinch_proposals import _AXES, _bounds

    parts, low, high = _bounds() if bounds is None else bounds
    points, uncertainty = surfaces
    # In this TCP frame the previous part envelope was translated by delta.
    # A point at distance r moves at most 2 r sin(angle / 2) in a rotation.
    origin = np.array([reach, 0., 0.])
    pad = uncertainty + turn * np.linalg.norm(np.maximum(abs(low - origin), abs(high - origin)))
    # Restrict work to this part's swept height before projecting dense surfaces.
    z = tcp[2, 3] + ((low + high) / 2 - origin) @ tcp[2, :3]
    extent = abs(tcp[2, :3]) @ ((high - low) / 2) + pad
    dz = delta @ tcp[2, :3]
    start = np.searchsorted(points[:, 2], z - extent + min(dz, 0.))
    end = np.searchsorted(points[:, 2], z + extent + max(dz, 0.), side="right")
    if start >= end:
        return False
    local = (points[start:end] - tcp[:3, 3]) @ tcp[:3, :3]
    local[:, 0] += reach
    nearby = ((local >= low + np.minimum(delta, 0) - pad)
              & (local <= high + np.maximum(delta, 0) + pad)).all(axis=1)
    if not nearby.any():
        return False
    projected = local[nearby] @ _AXES
    sweep = delta @ _AXES
    for lo, hi, close in parts:
        lo, hi = lo + np.minimum(sweep, 0) - pad, hi + np.maximum(sweep, 0) + pad
        if not open_only and close is not None:
            lo, hi = lo + np.minimum(close, 0), hi + np.maximum(close, 0)
        if ((projected >= lo) & (projected <= hi)).all(axis=1).any():
            return True
    return False


class _Preflight:
    def __init__(self, host, arm, grasp, source, obstacles, fixture, min_cos, support):
        self.chain = host.driver.chains[arm]
        self.rig = host.rig
        other = next(a for a in host.rig.arms if a != arm)
        self.other = link_points(host.driver.chains[other], host.driver.now.arms[other].joints)
        self.payload = apply(invert(grasp), source)
        self.radius = np.linalg.norm(self.payload, axis=1).max()
        self.obstacles = obstacles
        self.surfaces = _surfaces(np.concatenate([obstacles, fixture]))
        self.support = support
        self.low, self.high = self.payload.min(axis=0), self.payload.max(axis=0)
        self.up = grasp[2, :3]
        self.min_cos = min_cos

    def _check_sample(self, prev, frames, loaded, placed):
        reach = self.rig.grasp_reach
        tcp = slide(frames[-1], reach)
        delta, turn = _sweep(slide(prev[-1], reach), tcp)
        if len(self.surfaces[0]):
            if _hit(tcp, self.surfaces, reach, delta, turn):
                raise _Rejected("hand_obstacle")
            for i, bounds in _wrist_bounds():
                if _hit(frames[i], self.surfaces, 0., *_sweep(prev[i], frames[i]), bounds=bounds):
                    raise _Rejected("wrist_obstacle")
        if placed is not None and _hit(tcp, placed, reach, delta, turn, open_only=True):
            raise _Rejected("retreat_object")
        if not loaded:
            return
        if tcp[2, :3] @ self.up < self.min_cos - 1e-6:
            raise _Rejected("tilt")
        # Allow numerical IK error at the initial/final contact with the table.
        lowest = np.min(self.payload @ tcp[2, :3]) + tcp[2, 3]
        if lowest < self.rig.table_z - ik.POS_TOL:
            raise _Rejected("load_table")
        # Conservative oriented payload box against the second arm and any
        # additional *forbidden* surfaces. Intended contact geometry is separate.
        low = self.low + np.minimum(delta, 0) - turn * self.radius
        high = self.high + np.maximum(delta, 0) + turn * self.radius
        for points, margin, reason in ((self.other, _ARM_GAP / 2, "load_arm"),
                                       (self.obstacles, TABLE_MARGIN_M, "load_obstacle")):
            if len(points):
                local = (points - tcp[:3, 3]) @ tcp[:3, :3]
                if ((local >= low - margin) & (local <= high + margin)).all(axis=1).any():
                    raise _Rejected(reason)

    def follow(self, q, waypoints, *, loaded=False, placed=None):
        speed = ik.SPEEDS["v1"]  # gentle=True in the motion executor
        for waypoint in waypoints:
            target = waypoint.pose
            sol = ik.refine(self.chain, target, q, iterations=40)
            if not sol.reached or not sol.clear:
                raise _Rejected("ik")
            path, _ = ik.line_path(self.chain, q, sol.q, target, speed)
            if path is None:
                raise _Rejected("path")
            joints = [q, *ik.actions_for(path, speed)]
            if not path_clears_table(self.chain, joints):
                raise _Rejected("hand_table")
            if self.support is not None and not self.support.clear(self.chain, joints):
                raise _Rejected("source_support")
            prev = self.chain.frames(q)
            for sample in joints:
                if arm_gap(link_points(self.chain, sample), self.other) < _ARM_GAP:
                    raise _Rejected("arm_gap")
                frames = self.chain.frames(sample)
                self._check_sample(prev, frames, loaded, placed)
                prev = frames
            q = joints[-1]
            reached = self.chain.grasp_pose(q)
            if (np.linalg.norm(reached[:3, 3] - target[:3, 3]) > ik.POS_TOL
                    or angle_between(reached[:3, :3], target[:3, :3]) > ik.ROT_TOL):
                raise _Rejected("pose_error")
        return q


def plan_placement(host, arm, grasp_world, transforms, *, source_xyz, approach=(0., 0., -1.),
                   upright=False, max_tilt_deg=10., lift_world=None, pre_world=None,
                   clearance_m=.05, obstacles_xyz=None, fixture_xyz=None,
                   release_offset_m=0., support=None) -> PlacementResult:
    """Select the first feasible world displacement for this grasp, without action.

    Provide both pre_world and lift_world to check pickup through retreat before
    closing. Otherwise start at the current loaded joints. The returned waypoints
    always start *after* the lift. The final loaded TCP stops release_offset_m
    short of the seat, along the opposite of the incoming world approach vector.
    Upright limits change of the object's original world-up axis, allowing yaw.
    source_xyz is the observed payload at grasp_world. obstacles_xyz, if supplied,
    excludes the robot, source and intended contact surfaces. fixture_xyz is
    the receiver: the wrist and fingers must clear it, but the payload may
    touch it. The caller checks the actual fit. Missing points cannot certify
    free space. Pass the same verified raised source support as
    the grasp planner. Recheck observations and grip before execution.
    """
    grasp = _rigid(grasp_world)
    source = _points(source_xyz)
    obstacles = np.empty((0, 3)) if obstacles_xyz is None else _points(obstacles_xyz)
    fixture = np.empty((0, 3)) if fixture_xyz is None else _points(fixture_xyz)
    candidates = np.asarray(transforms, float)
    direction = np.asarray(approach, float)
    norm = np.linalg.norm(direction)
    if (arm not in host.rig.arms or not len(source) or (pre_world is None) != (lift_world is None)
            or candidates.ndim != 3 or candidates.shape[1:] != (4, 4)
            or direction.shape != (3,) or not np.isfinite(norm) or norm < 1e-8
            or not np.isfinite([clearance_m, release_offset_m, max_tilt_deg]).all()
            or clearance_m <= 0 or release_offset_m < 0 or not 0 <= max_tilt_deg <= 180):
        raise ValueError("Invalid arm, source, pickup pair, displacement batch or placement constraints.")
    direction = direction / norm
    min_cos = math.cos(math.radians(max_tilt_deg)) if upright else -1.
    check = _Preflight(host, arm, grasp, source, obstacles, fixture, min_cos, support)
    q = host.driver.now.arms[arm].joints
    if pre_world is not None:
        pre, lift = _rigid(pre_world), _rigid(lift_world)
        if lift[2, 3] <= grasp[2, 3]:
            raise ValueError("The lift must be above the grasp.")
        try:
            q = check.follow(q, [_waypoint(pre), _waypoint(grasp)])
            q = check.follow(q, [_waypoint(lift)], loaded=True)
        except _Rejected as exc:
            return PlacementResult(None, {"pickup_" + str(exc): len(candidates)})
    start = check.chain.grasp_pose(q)
    floor = support.rig.table_z if support is not None else host.rig.table_z
    initial_drop = -np.min(check.payload @ start[2, :3])
    rejected = Counter()
    for i, candidate in enumerate(candidates):
        try:
            goal = target_tcp(grasp, candidate)
        except ValueError:
            rejected["invalid_transform"] += 1
            continue
        try:
            if candidate[2, 2] < min_cos - 1e-6:
                raise _Rejected("tilt")
            placed = apply(candidate, source)
            if placed[:, 2].min() < host.rig.table_z - 1e-7:
                raise _Rejected("seat_table")
            # During shortest-arc interpolation, the world-up vector in the
            # hand frame moves no farther than its endpoint chord. A pure
            # yaw therefore need not raise a wide object by its full radius.
            chord = np.linalg.norm(start[2, :3] - goal[2, :3])
            drop = min(check.radius, max(0., initial_drop + chord * check.radius))
            min_height = max(floor, host.rig.table_z) + drop + clearance_m
            loaded, retreat = _route(start, goal, direction, clearance_m, release_offset_m, min_height)
            at_release = check.follow(q, loaded, loaded=True)
            check.follow(at_release, retreat, placed=_surfaces(placed))
        except _Rejected as exc:
            rejected[str(exc)] += 1
            continue
        return PlacementResult(PlacementPlan(i, loaded, retreat), dict(rejected))
    return PlacementResult(None, dict(rejected))
