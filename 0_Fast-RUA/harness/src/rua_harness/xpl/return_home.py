"""Checked return of one open, empty arm to its own initial end-effector pose."""
from __future__ import annotations

from math import dist

import numpy as np

from ..geometry import slerp
from ..kernel.host import CallFailed
from ..motion.driver import SETTLE_ACTIONS
from ..motion.pose import angles_of
from .scene_review import _finite, _free


def at_home(hand) -> bool:
    """Use the driver's motion tolerances, measured relative to the first observation."""
    distance = getattr(hand, "home_dist_m", None)
    turn = getattr(hand, "home_turn_deg", None)
    return (_finite(distance) and 0 <= distance <= .005
            and _finite(turn) and 0 <= turn <= 2.)


def _empty_hand(session, dispatch, arm):
    if arm in session.manipulation.carries:
        raise CallFailed("NotExecuted", f"Cannot return {arm} while a grasp is active.")
    hand = dispatch("state", (), {}).arms.get(arm)
    if (not _free(hand) or min(hand.goal, hand.gripper) < session.host.rig.gripper.jammed
            or not all(_finite(v) and v >= 0 for v in (getattr(hand, "home_dist_m", None),
                                                        getattr(hand, "home_turn_deg", None)))):
        raise CallFailed("NotExecuted", f"Verify the {arm} pose and empty, open hand before returning.")
    return hand


def check_empty_hand_path(driver, solids, arm, goal):
    """Check an open-hand linear move, including its endpoint, from this driver's pose."""
    standing = driver._standing(solids)
    # The general grasp planner deduplicates old boxes by label. Preserve
    # distinct objects measured together, including ones with the same noun.
    seen = {(s.label, s.step) for s in standing}
    obstacles = [s for s in solids if (s.label, s.step) in seen]
    if not obstacles:
        return
    start = driver.grasp_pose(arm)
    fractions = np.linspace(0., 1., max(16, int(dist(start[:3, 3], goal[:3, 3]) / .005) + 2))
    rotations = np.stack([slerp(start[:3, :3], goal[:3, :3], t) for t in fractions])
    pads = np.linspace(start[:3, 3], goal[:3, 3], len(fractions))
    tips = pads + (driver.rig.tip_reach - driver.rig.grasp_reach) * rotations[:, :, 0]
    half_gap = driver.rig.gripper.open_gap_m / 2 * rotations[:, :, 1]
    points = np.stack([p + sign * half_gap for p in (pads, tips) for sign in (-1, 0, 1)], axis=1)
    for solid in obstacles:
        near = (solid.gap(points) < .005).any(axis=1)
        # An initially adjacent hand may move clear, never enter or re-enter.
        if near[-1] or np.any(near[1:] & ~near[:-1]):
            raise CallFailed("NotExecuted", f"An object occupies the {arm} hand path.")


def _move(host, dispatch, arm, pose):
    check_empty_hand_path(host.driver, host._solids(), arm, pose)
    point = tuple(map(float, pose[:3, 3]))
    pitch, yaw, roll = angles_of(pose[:3, :3])
    options = dict(pitch=pitch, yaw=yaw, roll=roll, path="line", gentle=True, check_hand_clearance=True)
    trial = dispatch("goto", (arm, point), dict(options, dry_run=True))
    # The driver reports predicted object and inter-arm collisions in notes.
    if not trial.dry_run or not trial.ok or trial.notes or not dist(trial.at, point) <= .005:
        raise CallFailed("NotExecuted", f"No clear return path for {arm}.")
    # The estimate includes two settling steps. Reserve the full settling window.
    if trial.steps_left is not None and trial.steps - 2 + SETTLE_ACTIONS >= trial.steps_left:
        raise CallFailed("NotExecuted", f"Insufficient steps for a controlled return of {arm}.")
    result = dispatch("goto", (arm, point), options)
    if not result.ok or not result.moved or not dist(result.at, point) <= .005:
        raise CallFailed("Blocked", f"{arm} stopped short during return.")


def return_arm_home(session, dispatch, arm) -> None:
    """Preflight each leg against measured obstacles, the table and the stationary arm."""
    hand = _empty_hand(session, dispatch, arm)
    if at_home(hand):
        return
    driver = session.host.driver
    start = driver.start_pose[arm]
    current = driver.grasp_pose(arm)
    if not np.isfinite([start, current]).all() or any(
            not np.isfinite(reading.joints).all() for reading in session.host.snap.arms.values()):
        raise CallFailed("NotExecuted", f"Invalid pose for {arm}.")
    # Lift a low hand before crossing the work surface. Do not swing blindly
    # through a released object if the linear path is unavailable.
    if current[2, 3] < start[2, 3] - .02:
        raised = current.copy()
        raised[2, 3] = start[2, 3]
        _move(session.host, dispatch, arm, raised)
        if at_home(_empty_hand(session, dispatch, arm)):
            return
    _move(session.host, dispatch, arm, start)
    if not at_home(_empty_hand(session, dispatch, arm)):
        raise CallFailed("Blocked", f"{arm} did not reach its initial position and orientation.")
