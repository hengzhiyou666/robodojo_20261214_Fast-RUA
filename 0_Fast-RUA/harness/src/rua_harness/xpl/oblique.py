"""Close RGB inspection for the X5. All viewing angles are relative to vertical."""
from __future__ import annotations

from math import atan2, degrees, dist, hypot

import numpy as np

from ..geometry import homogeneous
from ..motion.pose import rotation_of
from ..vision.cameras import Camera, HEIGHT, WRIST_FOCAL, WRIST_MOUNT, wrist_pose


def _wrist(arm, rig, at, angles):
    rot = rotation_of(*angles)
    flange = homogeneous(rot, np.asarray(at) - rig.grasp_reach * rot[:, 0])
    return Camera(f"{arm}_wrist", WRIST_FOCAL, wrist_pose(flange))


def _tilt(ray):
    return degrees(atan2(hypot(*ray[:2]), -ray[2]))


def overhead_inspection(flange, things, step):
    """Catch direct high, downward inspection commands on currently measured objects.

    A low approach or a vertical gripper (whose lens is inclined by 30 degrees)
    remains available for manipulation. The dedicated view tool checks both
    the target ray and the lens axis more strictly.
    """
    pose = wrist_pose(flange)
    lens, axis = pose[:3, 3], -pose[:3, 2]
    if _tilt(axis) >= 25:
        return None
    for thing in things:
        if thing.step != step or lens[2] - thing.top < .15:
            continue
        if thing.over(lens) and _tilt(np.array([*thing.center, thing.top]) - lens) < 25:
            return (f"Overhead wrist inspection of Thing#{thing.id} is disabled. "
                    "Use robot.side_view(arm, obj) with an empty hand.")
    return None


def view_geometry(wrist, head, target):
    """Check the lens position, viewing axis, parallax and top contour in the same frame."""
    center = np.array([target.x, target.y, target.top])
    ray = center - wrist.position
    lateral = hypot(*ray[:2])
    tilt = _tilt(ray)
    if not (25 <= tilt <= 50 and 25 <= _tilt(wrist.axis) <= 50
            and lateral >= target.radius + .015):
        return None
    other = center - head.position
    separation = degrees(atan2(np.linalg.norm(np.cross(ray, other)), ray @ other))
    if not 18 <= separation <= 150:
        return None
    theta = np.arange(48) * (2 * np.pi / 48)
    rim = center + target.radius * np.column_stack((np.cos(theta), np.sin(theta), np.zeros_like(theta)))
    pixels, depth = wrist.project(rim)
    size = np.array([wrist.width, wrist.height])
    if not ((depth > 0).all() and (pixels >= .05 * size).all() and (pixels <= .95 * size).all()):
        return None
    return dict(tilt_deg=round(tilt, 2), axis_tilt_deg=round(_tilt(wrist.axis), 2),
                lateral_m=round(lateral, 4), separation_deg=round(separation, 2))


def _poses(rig, arm, target, view_index=0):
    """Aim the mounted lens, then convert its centre to the commanded pad centre."""
    center = np.array([target.x, target.y, target.top])
    # Fit a bounding sphere in the central 60% of the vertical field of view.
    distance = max(.20, target.radius * hypot(1., WRIST_FOCAL / (.30 * HEIGHT)))
    side = -1 if arm == "left" else 1
    # With zero roll the mounted lens points vertically down at pitch 60°.
    yaws = (side * 45., side * 75., 0., -side * 45., -side * 75.)
    start = view_index % len(yaws)
    for axis_tilt in (35., 45., 30.):
        pitch = 60. - axis_tilt
        for yaw in yaws[start:] + yaws[:start]:
            angles = (pitch, yaw, 0.)
            rot = rotation_of(*angles)
            lens = center + distance * (rot @ WRIST_MOUNT[:3, 2])
            flange = lens - rot @ WRIST_MOUNT[:3, 3]
            point = flange + rig.grasp_reach * rot[:, 0]
            yield tuple(map(float, point)), angles


def observe(host, target, arm, *, view_index=0):
    """Move once to a verified side view. Never fall back to a vertical view."""
    if arm not in host.rig.arms:
        raise ValueError("Unknown arm.")
    state = host.dispatch("state", (), {})[arm]
    if state.holding or state.goal <= .05:
        raise ValueError("Use an empty, open hand for a new observation.")
    name = f"{arm}_wrist"
    head = host.cameras_now(["head"])["head"]
    for xyz, angles in _poses(host.rig, arm, target, view_index):
        if not view_geometry(_wrist(arm, host.rig, xyz, angles), head, target):
            continue
        opts = dict(pitch=angles[0], yaw=angles[1], roll=angles[2], grip="open")
        check = host.dispatch("goto", (arm, xyz), dict(opts, dry_run=True))
        if not check.reached or dist(check.at, xyz) >= .01:
            continue
        if not view_geometry(_wrist(arm, host.rig, check.at, check.angles), head, target):
            continue
        move = host.dispatch("goto", (arm, xyz), opts)
        if move.blocked or dist(move.at, xyz) > .015:
            raise ValueError("Wrist view stopped short. Inspect the scene before retrying.")
        cameras = host.cameras_now([name, "head"])
        wrist, head = cameras[name], cameras["head"]
        metrics = view_geometry(wrist, head, target)
        if not metrics:
            raise ValueError("The measured wrist view is not a clear side view. Reposition before using it.")
        host.log(dict(kind="wrist_view", arm=arm, seq=host.snap.seq, **metrics))
        host.dispatch("look", ([name, "head"],), {"tile": True, "note": "oblique wrist and head"})
        return wrist, head, metrics
    raise ValueError("No reachable oblique wrist view. Try the other arm or a clear waypoint.")
