"""Offline, constant-orientation pick and carry for an upright flared rim.

All distances are in world metres. Only arm geometry and the current joint
readings are used here. The caller decides whether to execute the plan.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Callable

import numpy as np

from ..geometry import angle_between, homogeneous, wrap_deg
from . import ik
from .chain import arm_gap, link_points
from .grasp_geometry import PAD_BACK_M, PAD_LENGTH_M, TABLE_MARGIN_M, grasp_metrics, path_clears_table
from .pose import rotation_of

if TYPE_CHECKING:
    from ..xpl.rim_vision import Rim

XYZ = tuple[float, float, float]

_SHOULDER_X = 0.103
_BOTTOM_RESERVE = 0.012  # allowance for the floor, depth error and IK error
_RIM_RESERVE = 0.010
_ARM_GAP = 0.10  # centre lines can touch at 80 mm, plus a sampling allowance


@dataclass(frozen=True)
class Plan:
    pre: XYZ
    grasp: XYZ
    lift: XYZ
    angles: XYZ  # pitch, yaw and roll in degrees, explicit even on release
    above: XYZ | None = None
    place: XYZ | None = None


def with_lift(candidate: Plan, min_lift_m: float) -> Plan:
    """Raise the planned transport plane before checking every IK leg."""
    if not np.isfinite(min_lift_m) or min_lift_m < 0:
        raise ValueError("Expected a finite non-negative lift distance in metres.")
    if not min_lift_m:
        return candidate
    z = max(candidate.lift[2], candidate.grasp[2] + min_lift_m + _RIM_RESERVE)
    above = (*candidate.above[:2], z) if candidate.above is not None else None
    return replace(candidate, lift=(*candidate.lift[:2], z), above=above)


def _candidates(rig, source, destination):
    h = source.top - rig.table_z
    radius = source.radius
    reach = rig.tip_reach - rig.grasp_reach
    half_span = rig.gripper.open_gap_m / 2 + PAD_BACK_M
    # A top circle alone cannot determine the wall inclination. Approximate
    # the base radius as 2/3 of the mouth, limiting the nominal flare to 30°.
    flare = getattr(source, "flare_deg", None)
    if flare is None:
        flare = min(30., math.degrees(math.atan(radius / (3 * h))))
    if not 0 <= flare < 90:
        raise ValueError("Expected an upright, outward-flaring wall.")
    slope = math.tan(math.radians(flare))
    # On short walls the outer finger may hit the table long before the
    # pads reach the wall. Prefer the observed slope and avoid extra IK
    # searches if either of the first two angles gives adequate engagement.
    feasible = False
    for tilt in dict.fromkeys((flare, flare / 2, flare / 4, 0.)):
        if feasible and tilt < flare / 2:
            break
        s, c = math.sin(math.radians(tilt)), math.cos(math.radians(tilt))
        # Both translation along link6 x and opening along link6 y lower
        # the outer fingertip. Leave the broad finger shoulders above the rim.
        drop = reach * c + half_span * s
        depth = min(h - drop - _BOTTOM_RESERVE,
                    (rig.grasp_reach - _SHOULDER_X) * c - _RIM_RESERVE)
        if depth < PAD_LENGTH_M:
            continue
        # Centre the pads on the wall at the grasp depth. Check that the
        # inside finger, fully open, still fits past the opposite wall.
        radial = radius - depth * slope
        inner_depth = depth + reach * c - half_span * s
        inner_radius = radial - reach * s - half_span * c
        if radial <= 0 or inner_radius + radius - max(0., inner_depth) * slope < _RIM_RESERVE:
            continue
        z = source.top - depth
        # Turning about world Z or swapping fingers leaves the pad's
        # vertical extent unchanged, so check engagement once per tilt.
        _, effective, _ = grasp_metrics(rig, [[source.x, source.y, z]],
                                        [rotation_of(90. - tilt, 0., 90.)], source.top)
        if effective[0] < PAD_LENGTH_M:
            continue
        feasible = True
        pre_z = source.top + drop + _RIM_RESERVE
        # The bottom of the carried vessel clears another of equal height.
        support = rig.table_z if destination is None else destination[2]
        # After release the open hand must also clear the translated rim.
        lift_z = max(z + h + 2 * _RIM_RESERVE,
                     pre_z + support - rig.table_z + reach / 2)
        for heading in range(0, 360, 15):
            a = math.radians(heading)
            dx, dy = radial * math.cos(a), radial * math.sin(a)
            x, y = source.x + dx, source.y + dy
            above = place = None
            if destination is not None:
                tx, ty, tz = destination
                above = (tx + dx, ty + dy, lift_z)
                place = (tx + dx, ty + dy, tz + z - rig.table_z + reach / 2)
            # Point down and inward along the wall. A quarter turn about
            # link6 x makes the closing axis its radial normal (either sign).
            for roll in (-90., 90.):
                angles = (90. - tilt, wrap_deg(heading + 90.), roll)
                yield Plan((x, y, pre_z), (x, y, z), (x, y, lift_z), angles, above, place)


def _arm_state(host, arm):
    driver = host.driver
    chain = driver.chains[arm]
    other = next(a for a in host.rig.arms if a != arm)
    readings = driver.now.arms
    q, other_q = readings[arm].joints, readings[other].joints
    if not np.isfinite(q).all() or not np.isfinite(other_q).all():
        raise ValueError("Check both arm positions before moving.")
    other_points = link_points(driver.chains[other], other_q)
    if arm_gap(link_points(chain, q), other_points) < _ARM_GAP:
        raise ValueError("Separate the arms before moving.")
    return chain, q, other_points


def _reachable(chain, q, other_points, candidate, *, support=None):
    points = [candidate.pre, candidate.grasp, candidate.lift]
    if candidate.place is not None:
        points.extend([candidate.above, candidate.place, candidate.above])
    return _reachable_points(chain, q, other_points, points, rotation_of(*candidate.angles), support=support)


def placement_reachable(host, arm, points, rotation, *, support=None):
    """Check only the remaining transfer and open-hand retreat from the live joints."""
    return _reachable_points(*_arm_state(host, arm), points, rotation, support=support)


def _reachable_points(chain, q, other_points, points, rotation, *, support):
    # Triangle inequality on the URDF chain rejects distant destinations
    # before running IK at the source.
    limit = sum(np.linalg.norm(j.origin[:3, 3]) for j in chain.joints)
    origin = chain.base[:3, 3] + chain.rig.grasp_reach * rotation[:, 0]
    if any(np.linalg.norm(point - origin) > limit + ik.POS_TOL for point in points):
        return False
    # Same straight-line sampling as gentle=True. Each new leg starts from
    # the final joints of the preceding one, including the empty retreat.
    for point in points:
        target = homogeneous(rotation, point)
        sol = ik.refine(chain, target, q, iterations=30)
        if not (sol.reached and sol.clear):
            return False
        path, _ = ik.line_path(chain, q, sol.q, target, ik.SPEEDS["v1"])
        if path is None:
            return False
        # Check actual solved joint targets. The IK centre-line test alone
        # cannot see a single lowered finger during approach or retreat.
        waypoints = ik.actions_for(path, ik.SPEEDS["v1"])
        samples = [q, *waypoints]
        if not path_clears_table(chain, samples) or (support is not None and not support.clear(chain, samples)):
            return False
        for waypoint in waypoints:
            if arm_gap(link_points(chain, waypoint), other_points) < _ARM_GAP:
                return False
        q = path.waypoints[-1]
        reached = chain.grasp_pose(q)
        if (np.linalg.norm(reached[:3, 3] - point) > ik.POS_TOL
                or angle_between(reached[:3, :3], rotation) > ik.ROT_TOL):
            return False
    return True


def plan(host, arm: str, source: Rim, destination: XYZ | None, *,
         score: Callable[[list[XYZ]], list[float]] | None = None, min_lift_m: float = 0.,
         support=None, accept_path=None) -> Plan:
    """Find one feasible plan without moving. Destination is the support
    beneath the vessel centre. Higher optional scores favour a contact, but
    can never override clearance or path checks.
    """
    rig = support.rig if support is not None else host.rig
    if getattr(source, "support_z", None) != (rig.table_z if support is not None else None):
        raise ValueError("Missing or inconsistent verified source support.")
    if arm not in rig.arms:
        raise ValueError("Unknown arm.")
    if (not np.isfinite([source.x, source.y, source.radius, source.top]).all()
            or source.radius <= 0 or source.top <= rig.table_z):
        raise ValueError("Invalid rim geometry.")
    if destination is not None and (len(destination) != 3 or not np.isfinite(destination).all()
                                    or destination[2] < host.rig.table_z):
        raise ValueError("Expected a finite support point on or above the table.")
    chain, q, other_points = _arm_state(host, arm)
    candidates = [with_lift(p, min_lift_m) for p in _candidates(rig, source, destination)]
    if not candidates:
        raise ValueError("Too little clearance for a deep pinch with the open fingers.")

    # Independent hard gate before model ranking. The robot's physical
    # envelope also covers obstructions below a camera or a finger shoulder.
    clearance, effective, _ = grasp_metrics(
        rig, [p.grasp for p in candidates], [rotation_of(*p.angles) for p in candidates], source.top)
    depths = {p: d for p, d, h in zip(candidates, effective, clearance) if h >= TABLE_MARGIN_M}
    candidates = list(depths)
    if not candidates:
        raise ValueError("No rim grasp clears the table with the full gripper.")
    # Score each contact once, sharing the result between wrist flips.
    contacts = list(dict.fromkeys(p.grasp for p in candidates))
    scores = {}
    if score is not None:
        values = np.asarray(score(contacts), float)
        if values.shape != (len(contacts),) or not np.isfinite(values).all():
            raise ValueError("Expected a finite score per rim contact.")
        # A weak, shallow proposal must not become a maximal vote just
        # because the other contacts received no supporting evidence.
        scores = dict(zip(contacts, np.clip(values, 0., 1.)))
    current = chain.grasp_pose(q)[:3, :3]
    base = chain.base[:2, 3]
    preferred = candidates[0].angles[0]

    def cost(p):
        # Prefer a near-side contact at both ends and a short wrist turn.
        rot = rotation_of(*p.angles)
        offset = rig.grasp_reach * rot[:2, 0]
        extension = max(np.linalg.norm(pt[:2] - offset - base) for pt in (p.grasp, p.place or p.grasp))
        # Aim for two pad lengths of immersion. A degree of additional
        # tilt can consume almost 1 mm of depth with the jaws fully open.
        shortfall = max(0., 2 * PAD_LENGTH_M - depths[p])
        return (extension + 0.025 * angle_between(current, rot) + 8 * shortfall
                + 0.005 * (p.angles[0] - preferred) - 0.06 * scores.get(p.grasp, 0.))

    for candidate in sorted(candidates, key=cost):
        if (_reachable(chain, q, other_points, candidate, support=support)
                and (accept_path is None or accept_path(candidate))):
            return candidate
    raise ValueError("No clear, straight rim approach and carry. Try repositioning the arm.")
