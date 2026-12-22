"""Short, position-limited strokes with one finger of an already open X5 hand.

The return value describes motion feedback. Neither contact force nor object
motion is measured by the arm encoders.
"""
from __future__ import annotations

from math import ceil, cos, dist, radians, sin

import numpy as np

from ..geometry import angle_between, homogeneous
from ..kernel.host import CallFailed
from ..motion import ik
from ..motion.chain import arm_gap, link_points
from ..motion.driver import NEAR_ARM_M, SETTLE_ACTIONS
from ..motion.grasp_geometry import (PAD_BACK_M, PAD_LENGTH_M, TABLE_MARGIN_M, _PAD_HALF_WIDTH_M,
                                     _hand_vertices, path_clears_table)
from ..motion.pose import rotation_of
from .return_home import check_empty_hand_path
from .scene_review import _finite, _free

_LIMIT = {"push": .030, "press": .008, "tap": .004}
_AXIS = {"x+": (1, 0, 0), "x-": (-1, 0, 0), "y+": (0, 1, 0), "y-": (0, -1, 0), "down": (0, 0, -1)}
_STEP = .005  # contact=True disables the driver's stall stop. Check feedback at each short stroke.


def _hands(api, arm):
    if api.session.manipulation.carries:
        raise CallFailed("NotExecuted", "Finish the active grasp before contact.")
    hands = api._dispatch("state").arms
    if (not all(_free(hands.get(a)) for a in api.session.host.rig.arms)
            or min(hands[arm].goal, hands[arm].gripper) < .98):
        raise CallFailed("NotExecuted", "Verify both hands are empty and open the selected hand fully.")


def _bounds(solid):
    angle = radians(solid.heading)
    c, s = abs(cos(angle)), abs(sin(angle))
    half = np.array([[c, s], [s, c]]) @ solid.half if not solid.round else np.array(solid.half)
    return np.r_[solid.center - half, solid.bottom], np.r_[solid.center + half, solid.top]


def _scene(host, item, axis, distance, support):
    rig = host.rig
    floor = support.rig.table_z if support else rig.table_z
    if (item.warning or item.seq != host.snap.seq or item.step != host.snap.step
            or not _finite(item.err_mm) or not 0 <= item.err_mm <= 4
            or "head" not in item.views or not any(f"{a}_wrist" in item.views for a in rig.arms)
            or not set(item.views).issubset(item.masks)
            or any(m.seq != item.seq or m.cam != cam or not 0 <= m.robot_share <= .25
                   for cam, m in item.masks.items())
            or (not item.round and not _finite(item.grip_yaw))):
        raise CallFailed("NotExecuted", "Inspect a tabletop target with current clear head and wrist views.")
    solids = host._solids()
    targets = [s for s in solids if s.id == item.id]
    margin = item.err_mm / 1000 + ik.POS_TOL
    if (len(targets) != 1 or targets[0].step != item.step
            or not abs(targets[0].bottom - floor) <= margin
            or abs(item.top - item.size[2] - floor) > margin
            or abs(item.top - item.size[2] / 2 - item.center[2]) > margin):
        raise CallFailed("NotExecuted", "Remeasure the target and its support.")
    low, high = _bounds(targets[0])
    delta = axis * distance
    swept_low = np.minimum(low, low + delta) - margin
    swept_high = np.maximum(high, high + delta) + margin
    if (np.any(swept_low[:2] <= [rig.table_x[0], rig.table_y[0]])
            or np.any(swept_high[:2] >= [rig.table_x[1], rig.table_y[1]])):
        raise CallFailed("NotExecuted", "The target could leave the table.")
    # Keep different instances even when their labels match. Inflate the
    # measured boxes to cover tracking error and the interpolation interval.
    obstacles = []
    for solid in solids:
        if solid.id == item.id or (support and any(layer.id == solid.id for layer in support.layers)):
            continue
        a, b = _bounds(solid)
        gap = max(solid.margin, margin)
        if not np.isfinite([a, b]).all() or (np.all(swept_low <= b + gap) and np.all(a - gap <= swept_high)):
            raise CallFailed("NotExecuted", "Another measured object may obstruct the stroke.")
        obstacles.append((a - gap, b + gap))
    return (high - low) / 2, obstacles, margin


def _side(item, axis, half):
    """Where a finite leading finger edge first meets the oriented footprint."""
    extent = abs(axis) @ half
    if not item.round:
        yaw = radians(item.grip_yaw)
        # Intersect projection intervals along both object axes. A long
        # diagonal object's outermost corner can be well outside the finger.
        for normal, length in zip(((sin(yaw), -cos(yaw)), (cos(yaw), sin(yaw))), item.size):
            along = abs(axis[:2] @ normal)
            if along > 1e-8:
                across = abs(axis[:2] @ (-normal[1], normal[0]))
                extent = min(extent, (length / 2 + _PAD_HALF_WIDTH_M * across) / along)
    return extent


def _routes(rig, item, axis, distance, half, margin):
    reach = rig.tip_reach - rig.grasp_reach
    gap = rig.gripper.open_gap_m / 2
    center = np.array([*item.center[:2], item.top + reach])
    down = bool(axis[2])
    if down:
        if item.top - distance < rig.table_z + TABLE_MARGIN_M + margin:
            return
    else:
        # Use only the distal finger face. Keep the shoulder clear of the top.
        depth = min(.010, PAD_LENGTH_M - margin, item.size[2] / 2)
        if depth <= margin or item.top - depth < rig.table_z + TABLE_MARGIN_M + margin:
            return
        center[2] -= depth
    for yaw in (0., 90., -90., 180.):
        rot = rotation_of(90., yaw, 0.)
        jaw = rot[:, 1]
        if down:
            # One finger over the top centre. Keep the other beyond the object.
            if abs(jaw) @ half + margin + PAD_BACK_M >= gap * 2:
                continue
            surface = center - jaw * (gap + PAD_BACK_M / 2)
        else:
            if abs(jaw @ axis) < .99:
                continue
            surface = center - axis * (_side(item, axis, half) + gap + PAD_BACK_M)
        stand = surface - axis * (margin + .005)
        above = np.array([*stand[:2], item.top + reach + margin + .025])
        legs = [("approach", above), ("align", stand)]
        n = ceil((distance + margin + .005) / _STEP)
        legs += [("stroke", p) for p in np.linspace(stand, surface + axis * distance, n + 1)[1:]]
        legs += [("withdraw", stand), ("retreat", above)]
        yield yaw, surface, legs


def _preflight(host, arm, yaw, legs, obstacles, support):
    """Preview all legs including withdrawal before allowing any arm movement."""
    driver = host.driver
    chain = driver.chains[arm]
    other = next(a for a in host.rig.arms if a != arm)
    theirs = link_points(driver.chains[other], host.snap.arms[other].joints)
    q = host.snap.arms[arm].joints
    rot = rotation_of(90., yaw, 0.)
    try:
        check_empty_hand_path(driver, host._solids(), arm, homogeneous(rot, legs[0][1]))
    except CallFailed:
        return False
    steps = 0
    speed = ik.SPEEDS["v1"]
    for _, point in legs:
        goal = homogeneous(rot, point)
        sol, _ = ik.solve(chain, goal, q, extra_seeds=[driver.start_q[arm]])
        if not (sol.reached and sol.clear):
            return False
        path, _ = ik.line_path(chain, q, sol.q, chain.grasp_pose(sol.q), speed)
        if path is None:
            return False
        actions = ik.actions_for(path, speed, empty=True)
        steps += len(actions) + SETTLE_ACTIONS
        positions = [q, *actions, sol.q]
        if (not path_clears_table(chain, positions) or (support and not support.clear(chain, positions))
                or any(arm_gap(link_points(chain, joints), theirs) < NEAR_ARM_M for joints in positions)):
            return False
        if obstacles:
            # Swept world bounds include the camera, palm and both open fingers.
            poses = np.stack([chain.flange(joints) for joints in positions])
            hand = poses[:, :3, 3, None] + poses[:, :3, :3] @ _hand_vertices().T
            low, high = hand.min(axis=2), hand.max(axis=2)
            low = np.minimum(low[:-1], low[1:])
            high = np.maximum(high[:-1], high[1:])
            if any(np.any(np.all((low <= b) & (a <= high), axis=1)) for a, b in obstacles):
                return False
        q = sol.q
    return host.snap.steps_left is None or steps < host.snap.steps_left


def _move(api, arm, target_id, yaw, phase, point):
    _hands(api, arm)
    if (phase == "stroke"
            and not dist(api.session.host.driver.grasp_pose(arm)[:3, 3], point) <= _STEP + ik.POS_TOL):
        raise CallFailed("NotExecuted", "Hand drifted before the next contact increment.")
    opts = dict(pitch=90., yaw=yaw, roll=0., path="line", gentle=True,
                check_hand_clearance=True, contact=phase == "stroke")
    xyz = tuple(map(float, point))
    trial = api._dispatch("goto", arm, xyz, dry_run=True, **opts)
    if trial.notes and phase in ("stroke", "withdraw"):
        # A planned push may overlap the target's original box. Check again
        # excluding only that box, preserving all non-target warnings.
        host = api.session.host
        others = [s for s in host._solids() if s.id != target_id]
        trial = host.driver.goto(arm, xyz, dry_run=True, things=others, **opts)
    if (not trial.dry_run or not trial.ok or trial.notes or not dist(trial.at, xyz) <= ik.POS_TOL
            or trial.steps_left is not None and trial.steps - 2 + SETTLE_ACTIONS >= trial.steps_left):
        raise CallFailed("NotExecuted", f"Unsafe or unreachable contact {phase}, or insufficient steps.")
    return api._dispatch("goto", arm, xyz, **opts)


def contact_move(api, *, target_id, arm, mode, direction, distance_m):
    """Perform one short stroke relative to the measured surface, then withdraw."""
    host = api.session.host
    if (arm not in host.rig.arms or type(target_id) is not int or target_id <= 0
            or not isinstance(mode, str) or mode not in _LIMIT
            or not isinstance(direction, str) or direction not in _AXIS
            or (mode == "push") == (direction == "down")
            or type(distance_m) not in (int, float) or not 0 < distance_m <= _LIMIT[mode]):
        raise CallFailed("ValueError", "Use a horizontal push up to .030 m, downward press up to .008 m "
                         "or downward tap up to .004 m. Supply a positive distance.")
    _hands(api, arm)
    item = api._object(target_id)
    axis = np.array(_AXIS[direction], float)
    support = None
    if item.on != "table":
        from .source_support import verify_support

        if mode == "push":
            raise CallFailed("NotExecuted", "Push only a verified tabletop object.")
        try:
            item, support = verify_support(host, item, arm, None)
        except ValueError as exc:
            raise CallFailed("NotExecuted", str(exc)) from None
    half, obstacles, margin = _scene(host, item, axis, distance_m, support)
    rig = support.rig if support else host.rig
    for yaw, surface, legs in _routes(rig, item, axis, distance_m, half, margin):
        if _preflight(host, arm, yaw, legs, obstacles, support):
            break
    else:
        raise CallFailed("NotExecuted", "No clear, reachable contact and retreat within the step budget.")
    report = dict(arm=arm, mode=mode, direction=direction, target_id=target_id, requested_m=distance_m,
                  status="stopped", stop_reason=None, stroke_at_m=None, hand_travel_from_surface_m=None,
                  lag_mm=None, withdrawn=False, effect="unverified")
    for phase, point in legs:
        if phase == "stroke" and report["stop_reason"]:
            continue
        try:
            move = _move(api, arm, target_id, yaw, phase, point)
        except CallFailed as exc:
            if phase == "approach" and exc.kind == "NotExecuted":
                raise
            reason = f"{phase}: {exc.kind}"
            report.update(stop_reason=report["stop_reason"] or reason, detail=str(exc))
            if phase in ("withdraw", "retreat"):
                report["withdrawal_stop"] = reason
            break
        if phase == "stroke":
            report.update(stroke_at_m=move.at, hand_travel_from_surface_m=float((move.at - surface) @ axis),
                          lag_mm=move.lag_mm)
        pose = host.driver.grasp_pose(arm)
        if (not move.ok or not move.moved or not dist(move.at, point) <= ik.POS_TOL
                or not angle_between(pose[:3, :3], rotation_of(90., yaw, 0.)) <= ik.ROT_TOL):
            reason = f"{phase}: " + ("blocked" if move.blocked else "pose error")
            report.update(stop_reason=report["stop_reason"] or reason)
            if phase in ("withdraw", "retreat"):
                report["withdrawal_stop"] = reason
            if phase == "stroke" and move.moved and not move.dropped:
                continue  # stop advancing, attempt only the checked withdrawal
            break
        if phase == "retreat":
            report.update(withdrawn=True)
            if not report["stop_reason"]:
                report.update(status="motion_complete", stop_reason="commanded distance reached")
    report["hand_at_m"] = api._dispatch("state").arms[arm].at
    return report
