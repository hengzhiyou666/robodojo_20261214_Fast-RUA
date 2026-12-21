"""Straight top-down transfers of compact objects measured on the table."""
from __future__ import annotations

import math

import numpy as np

from ..geometry import angle_between, wrap_deg
from ..robot.results import Thing
from .chain import arm_gap, link_points
from .grasp_geometry import PAD_LENGTH_M, TABLE_MARGIN_M, grasp_metrics
from .ik import POS_TOL, ROT_TOL
from .pose import rotation_of
from .rig import Rig
from .rim import Plan, XYZ, _ARM_GAP, _RIM_RESERVE, _SHOULDER_X, _reachable


def fits_pinch(rig: Rig, thing: Thing) -> bool:
    """Allow space on both sides for centring error and imperfect yaw."""
    if (not thing.found or thing.size is None or not all(map(math.isfinite, thing.size))
            or min(thing.size) <= 0 or thing.err_mm is None
            or not 0 <= thing.err_mm / 1000 <= (rig.tip_reach - rig.grasp_reach) / 2):
        return False
    length, width, height = thing.size
    if thing.round:
        span = max(length, width)
    elif thing.grip_yaw is not None and math.isfinite(thing.grip_yaw) and width <= length:
        span = width + length * math.sin(ROT_TOL)
    else:
        return False
    margin = thing.err_mm / 1000 + POS_TOL
    return (span + 2 * margin < rig.gripper.open_gap_m
            and width > rig.gripper.gap(rig.gripper.closed, True) + 2 * margin
            and height > rig.tip_reach - rig.grasp_reach + TABLE_MARGIN_M + PAD_LENGTH_M + margin)


def plan_pinch(host, arm: str, thing: Thing, destination: XYZ | None) -> Plan:
    """Dry-run the lift and, when a support is known, the transfer and retraction."""
    rig, driver = host.rig, host.driver
    if arm not in rig.arms or not fits_pinch(rig, thing):
        raise ValueError("No reliable exterior pinch within the open gap and finger reach.")
    if (thing.seq != host.snap.seq or thing.step != host.snap.step or thing.warning
            or "head" not in thing.views or f"{arm}_wrist" not in thing.views
            or any(mask.seq != thing.seq for mask in thing.masks.values())
            or thing.on != "table" or thing.center_xyz is None or thing.top is None
            or not all(map(math.isfinite, (*thing.center_xyz, thing.top)))):
        raise ValueError("Remeasure a free-standing source with clear head and wrist views.")
    x, y, _ = thing.center_xyz
    error = thing.err_mm / 1000 + POS_TOL
    height = thing.top - rig.table_z
    if (abs(height - thing.size[2]) > error or
            (thing.on_z is not None and not abs(thing.on_z - rig.table_z) <= error)):
        raise ValueError("The measured base does not match the table.")
    if destination is not None:
        if (np.shape(destination) != (3,) or not np.isfinite(destination).all()
                or destination[2] < rig.table_z):
            raise ValueError("Supply a finite support point on or above the table.")
        if math.dist(destination[:2], (x, y)) < max(thing.size[:2]) / 2:
            raise ValueError("Source and destination overlap.")
    reach = rig.tip_reach - rig.grasp_reach
    # Centre the usable pad length vertically and keep the shoulders above the top.
    depth = min(height / 2 - reach + PAD_LENGTH_M / 2, rig.grasp_reach - _SHOULDER_X - _RIM_RESERVE)
    z = thing.top - depth
    pre = thing.top + reach + _RIM_RESERVE
    support = rig.table_z if destination is None else destination[2]
    release = support + z - rig.table_z + reach / 2
    lift = max(z + height + 2 * _RIM_RESERVE, release + pre - z)
    above = place = None
    if destination is not None:
        tx, ty, _ = map(float, destination)
        above, place = (tx, ty, lift), (tx, ty, release)
    chain = driver.chains[arm]
    q = driver.now.arms[arm].joints
    other = next(a for a in rig.arms if a != arm)
    obstacles = link_points(driver.chains[other], driver.now.arms[other].joints)
    if arm_gap(link_points(chain, q), obstacles) < _ARM_GAP:
        raise ValueError("Separate the arms before approaching.")
    yaws = range(-180, 180, 30) if thing.round else (thing.grip_yaw, wrap_deg(thing.grip_yaw + 180))
    current = chain.grasp_pose(q)[:3, :3]
    for yaw in sorted(yaws, key=lambda v: angle_between(current, rotation_of(90., v, 0.))):
        angles = (90., float(yaw), 0.)
        plan = Plan((x, y, pre), (x, y, z), (x, y, lift), angles, above, place)
        gap, effective, _ = grasp_metrics(rig, [plan.grasp], [rotation_of(*angles)], thing.top)
        if gap[0] < TABLE_MARGIN_M + error or effective[0] < PAD_LENGTH_M / 2 + error:
            continue
        if _reachable(chain, q, obstacles, plan):
            return plan
    raise ValueError("No clear, reachable straight pinch transfer. Try the other arm.")
