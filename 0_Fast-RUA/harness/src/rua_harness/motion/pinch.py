"""Plan external grasps from a fresh measurement and optional wrist proposals."""
from __future__ import annotations

from collections import Counter
import math

import numpy as np

from ..geometry import angle_between, wrap_deg
from ..robot.results import Thing
from .chain import arm_gap, link_points
from .grasp_geometry import PAD_LENGTH_M
from .ik import POS_TOL
from .pinch_contact import pinch_contact, pinch_heights
from .pose import angles_of, rotation_of
from .rig import Rig
from .rim import Plan, XYZ, _ARM_GAP, _RIM_RESERVE, _reachable, with_lift


def fits_pinch(rig: Rig, thing: Thing) -> bool:
    """Whether the centered vertical family has any feasible contact height."""
    return bool(pinch_heights(rig, thing))


def _xyz(point):
    return tuple(map(float, point))


def _analytic(rig, thing):
    """Keep the jaw axis across opposite faces while varying the approach."""
    length, width, height = thing.size
    centre = np.array([*thing.center[:2], rig.table_z + height / 2])
    reach = rig.tip_reach - rig.grasp_reach
    pre_z = thing.top + reach + _RIM_RESERVE
    if thing.round:
        headings = range(-180, 180, 30)
    else:
        headings = (thing.grip_yaw, thing.grip_yaw + 180)
        if length < rig.gripper.open_gap_m:
            headings += (thing.grip_yaw + 90, thing.grip_yaw - 90)
    heights = pinch_heights(rig, thing)
    for heading in headings:
        yaw = wrap_deg(heading)
        for z in heights:
            point = (*thing.center[:2], z)
            yield "vertical", (*point[:2], pre_z), point, (90., yaw, 0.), 0.
        # Pitch changes the direction of approach, not the camera inspection
        # angle. A side entry must clear the near side of the measured solid.
        for pitch in (70., 45., 0.):
            angles = (pitch, yaw, 0.)
            forward = rotation_of(*angles)[:, 0]
            along = length if thing.round or abs(math.cos(math.radians(yaw - thing.grip_yaw))) > .5 else width
            offset = min(along / 4, max(0., along / 2 - PAD_LENGTH_M)) if pitch == 0. else 0.
            pad = centre - forward * (reach - PAD_LENGTH_M / 2 + offset)
            if pitch:
                pad[2] = max(pad[2], rig.table_z + reach + _RIM_RESERVE)
            extent = (along * math.hypot(*forward[:2]) + height * abs(forward[2])) / 2
            pre = pad - forward * (extent + reach + _RIM_RESERVE)
            yield ("side" if pitch == 0 else "inclined"), _xyz(pre), _xyz(pad), angles, 0.


def _proposals(rig, thing, evidence):
    if evidence is not None:
        for p in evidence.proposals:
            # Recheck the exact angles that the driver accepts after rounding.
            yield "graspgenx", p.pre, p.pad, angles_of(p.rotation), p.score
    yield from _analytic(rig, thing)


def _path(rig, thing, destination, pre, pad, angles, min_lift_m):
    """Apply the same grasp-to-object offset at pickup and at release."""
    rise = (rig.tip_reach - rig.grasp_reach) / 2
    lift = max(pad[2] + thing.size[2] + 2 * _RIM_RESERVE, pre[2] + rise)
    place = above = None
    if destination is not None:
        dz = destination[2] - rig.table_z + rise
        place = (destination[0] + (pad[0] - thing.center[0]),
                 destination[1] + (pad[1] - thing.center[1]), pad[2] + dz)
        lift = max(lift, pre[2] + dz, place[2] + _RIM_RESERVE)
        above = (*place[:2], lift)
    return with_lift(Plan(pre, pad, (*pad[:2], lift), angles, above, place), min_lift_m)


def plan_pinch(host, arm: str, thing: Thing, destination: XYZ | None, *,
               evidence_provider=None, min_lift_m=0., support=None, accept_path=None) -> Plan:
    """Check opposed contacts and local obstacles, then run standard path preflight."""
    rig, driver = (support.rig if support is not None else host.rig), host.driver
    if (arm not in rig.arms or not thing.found or not thing.size or thing.center_xyz is None
            or thing.top is None or thing.err_mm is None
            or not np.isfinite([*thing.size, *thing.center_xyz, thing.top, thing.err_mm]).all()
            or min(thing.size) <= 0 or not 0 <= thing.err_mm / 1000 <= (rig.tip_reach - rig.grasp_reach) / 2
            or not thing.round and (thing.grip_yaw is None or not math.isfinite(thing.grip_yaw))):
        raise ValueError("No reliable exterior pinch measurement. Check size, closing axis and uncertainty.")
    if (thing.seq != host.snap.seq or thing.step != host.snap.step or thing.warning
            or "head" not in thing.views or f"{arm}_wrist" not in thing.views
            or any(mask.seq != thing.seq or mask.cam != cam or not 0 <= mask.robot_share <= .25
                   for cam, mask in thing.masks.items()) or thing.on != "table"):
        raise ValueError("Remeasure a free-standing source with clear head and wrist views.")
    error = thing.err_mm / 1000 + POS_TOL
    if (abs(thing.top - rig.table_z - thing.size[2]) > error or
            (thing.on_z is not None and not abs(thing.on_z - rig.table_z) <= error)):
        raise ValueError("The measured base does not match the table.")
    span = max(thing.size[:2]) if thing.round else min(thing.size[:2])
    if span + 2 * error >= rig.gripper.open_gap_m:
        raise ValueError("No reliable exterior pinch. Required opening exceeds the usable gap.")
    if destination is not None:
        if (np.shape(destination) != (3,) or not np.isfinite(destination).all()
                or destination[2] < host.rig.table_z):
            raise ValueError("Supply a finite support point on or above the table.")
        if math.dist(destination[:2], thing.center[:2]) < max(thing.size[:2]) / 2:
            raise ValueError("Source and destination overlap.")
    chain = driver.chains[arm]
    q = driver.now.arms[arm].joints
    other = next(a for a in rig.arms if a != arm)
    obstacles = link_points(driver.chains[other], driver.now.arms[other].joints)
    if arm_gap(link_points(chain, q), obstacles) < _ARM_GAP:
        raise ValueError("Separate the arms before approaching.")
    evidence = evidence_provider() if evidence_provider is not None else None
    current = chain.grasp_pose(q)[:3, :3]
    ranked, rejected, counts = [], Counter(), Counter()
    for kind, pre, pad, angles, confidence in _proposals(rig, thing, evidence):
        counts[kind] += 1
        rot = rotation_of(*angles)
        contact = pinch_contact(rig, thing, pad, rot)
        if not contact.ok:
            rejected[contact.reason] += 1
            continue
        # Model confidence cannot offset failed contact or collision checks.
        path = _path(rig, thing, destination, pre, pad, angles, min_lift_m)
        turn = angle_between(current, rot) / math.pi
        score = contact.score + .25 * confidence - .05 * turn - .1 * (1. + float(rot[2, 0]))
        ranked.append((score, path, kind, contact, rot))

    def record(**info):
        if hasattr(host, "log"):
            host.log(dict(kind="pinch_candidates", arm=arm, source=thing.id, generated=dict(counts),
                          rejected=dict(rejected), min_lift_m=min_lift_m, **info))

    for score, path, kind, contact, rot in sorted(ranked, key=lambda x: -x[0]):
        if evidence is not None and not evidence.clear(path.pre, path.grasp, rot):
            rejected["background"] += 1
            continue
        if not _reachable(chain, q, obstacles, path, support=support):
            rejected["path"] += 1
            continue
        if accept_path is not None and not accept_path(path):
            rejected["placement"] += 1
            continue
        record(selected=kind, score=float(score), overlap_m=contact.overlap,
               clearance_m=contact.clearance, lift_m=path.lift[2] - path.grasp[2])
        return path
    record(selected=None)
    if rejected["placement"]:
        raise ValueError("No reachable pinch also satisfies the requested placement path.")
    if rejected["background"]:
        message = "Background points overlap the planned finger motion. Review the wrist and head views "
        if rejected["path"]:
            message = "Some poses fail the arm path check and others intersect background points. " \
                      "Review the wrist and head views "
        raise ValueError(message + "for a separate object at the target edge. Use another viewing angle "
                         "or an empty arm before retrying.")
    if rejected["path"]:
        raise ValueError("No reachable collision-free pinch and lift. Try another empty arm or waypoint.")
    raise ValueError("No reliable exterior pinch after contact and clearance checks. "
                     f"Rejections: {dict(rejected)}. Change the wrist view.")
