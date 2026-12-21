"""Head-camera surveys and empty-hand clearance using observed arm geometry."""
from __future__ import annotations

from math import dist, radians

import numpy as np

from ..geometry import slerp
from ..kernel.host import CallFailed
from ..motion.grasp_geometry import TABLE_MARGIN_M, table_clearance
from ..motion.pose import angles_of
from ..state import ArmReading
from ..vision.robotmask import fingers_mask, robot_mask
from .scene_review import _free


def _coverage(camera, arm, reading):
    """Projected finger and whole-arm pixel counts, including the usual mask margin."""
    state = {arm: reading}
    return (int(fingers_mask(camera, state, arm=arm).sum()), int(robot_mask(camera, state).sum()))


def _parking_plan(host, dispatch, arm, camera, before, floor=None):
    """Try outward, raised X5 poses relative to the episode's starting joints."""
    driver = host.driver
    chain = driver.chains[arm]
    limits = np.asarray(host.rig.joint_ranges)
    for yaw, lift in ((35, .40), (45, .40), (55, .25)):
        q = driver.start_q[arm].copy()
        q[0] += radians(yaw if arm == "left" else -yaw)
        q[2] += lift
        if not np.all((limits[:, 0] <= q) & (q <= limits[:, 1])):
            continue
        candidate = ArmReading(q, chain.flange(q), host.snap.arms[arm].gripper)
        fingers, area = _coverage(camera, arm, candidate)
        if fingers or area >= before:
            continue
        pose = chain.grasp_pose(q)
        point = tuple(map(float, pose[:3, 3]))
        pitch, yaw_deg, roll = angles_of(pose[:3, :3])
        opts = dict(pitch=pitch, yaw=yaw_deg, roll=roll, path="line", gentle=True,
                    check_hand_clearance=True)
        check = dispatch("goto", (arm, point), dict(opts, dry_run=True))
        # The driver reports possible object and inter-arm contact as notes.
        # A survey may not override these warnings or spend the last step.
        if not check.ok or check.notes or dist(check.at, point) >= .01:
            continue
        if check.steps_left is not None and check.steps + 1 >= check.steps_left:
            continue
        if floor is not None:
            # The just-released object may not yet have a measured obstacle
            # in the scene. Also check the rotating open hand above its top.
            start = driver.grasp_pose(arm)
            t = np.linspace(0., 1., max(2, check.steps + 1))
            pads = np.linspace(start[:3, 3], point, len(t))
            rotations = [slerp(start[:3, :3], pose[:3, :3], f) for f in t]
            if not np.all(table_clearance(host.rig, pads, rotations) >= floor):
                continue
        return point, opts
    return None


def _park(host, dispatch, arm, camera, area, floor=None):
    plan = _parking_plan(host, dispatch, arm, camera, area, floor)
    if plan is None:
        return "no_clear_path"
    point, opts = plan
    move = dispatch("goto", (arm, point), opts)
    if not move.ok or dist(move.at, point) > .015:
        return "stopped_short"
    return "moved"


def _settle_camera(host, dispatch, start):
    # A delayed camera can remain one step behind indefinitely. Advance
    # once after moving, never poll for a zero lag flag.
    if host.snap.seq != start and host.snap.pictures_behind and host.snap.steps_left not in (0, 1):
        dispatch("wait", (1,), {})


def clear_after_release(host, arm, above, pre):
    """Clear only the released arm, immediately after its verified retreat."""
    if "head" not in getattr(host.snap, "images", {}):
        return "no_head_image"
    try:
        hands = host.dispatch("state", (), {}).arms
        if not all(_free(hands.get(a)) for a in host.rig.arms):
            return "load_or_uncertain_hand"
        hand = hands[arm]
        if min(hand.goal, hand.gripper) < host.rig.gripper.jammed:
            return "incomplete_open"
        if dist(hand.at, above) > (host.rig.tip_reach - host.rig.grasp_reach) / 2:
            return "off_retreat_pose"
        camera = host.cameras_now(["head"]).get("head")
        if camera is None:
            return "no_head_image"
        fingers, area = _coverage(camera, arm, host.snap.arms[arm])
        if not fingers:
            return "fingers_already_out"
        # Both grasp planners leave the open fingertips above the source
        # at pre-grasp. Preserve that clearance translated to the support,
        # allowing one position tolerance for the measured retreat.
        pose = host.driver.grasp_pose(arm)
        floor = table_clearance(host.rig, [pre], [pose[:3, :3]])[0] - TABLE_MARGIN_M
        start = host.snap.seq
        result = _park(host, host.dispatch, arm, camera, area, floor)
        _settle_camera(host, host.dispatch, start)
        return result
    except CallFailed as exc:
        # Optional motion must not turn a completed release into a retry.
        # Episode termination (Stop) is separate and always propagates.
        return exc.kind
    except ValueError:
        return "invalid_geometry"


def clear_view(tools):
    """Move only open, empty arms. Re-read state before moving the next arm."""
    session = tools.session
    host = session.host
    camera = host.cameras_now(["head"])["head"]
    blocker = tools.review.inventory(host).get("occlusion")
    arms = (blocker["arm"],) if blocker else host.rig.arms
    moved, skipped = [], {}
    protected = set(session.manipulation.carries)
    start = host.snap.seq
    for arm in arms:
        hand = tools._dispatch("state").arms.get(arm)
        if arm in protected or arm in session.manipulation.carries or not _free(hand):
            skipped[arm] = "load_or_uncertain_hand"
            continue
        fingers, area = _coverage(camera, arm, host.snap.arms[arm])
        if not fingers and not blocker:
            skipped[arm] = "fingers_already_out"
            continue
        try:
            result = _park(host, tools.dispatch, arm, camera, area)
        except CallFailed as exc:
            if exc.kind not in ("NotExecuted", "Blocked"):
                raise
            skipped[arm] = exc.kind
            break
        if result == "no_clear_path":
            skipped[arm] = result
            continue
        if result != "moved":
            skipped[arm] = result
            break
        moved.append(arm)

    _settle_camera(host, tools.dispatch, start)
    visible = [a for a in host.rig.arms
               if fingers_mask(camera, host.snap.arms_in_pictures, arm=a).any()]
    return dict(moved_arms=moved, skipped_arms=skipped, fingers_in_view=visible)


def scan_scene(tools, query=None):
    """Clear the head view and search it once per selected noun, with a single overlay."""
    host = tools.session.host
    if "head" not in host.snap.images:
        raise CallFailed("NotExecuted", "No head RGB image. Use observe_scene to check available cameras.")
    review = tools.review
    if query is not None:
        review.searched(query)
    queries = [query] if query else list(review.queries) or ["object"]
    # A missing perception service should not cause unnecessary arm motion.
    if host.scene is None:
        tools._dispatch("look", "head")
        return dict(status="perception_unavailable", visible_ids=[], objects=[], moved_arms=[],
                    skipped_arms={arm: "perception_unavailable" for arm in host.rig.arms})

    motion = clear_view(tools)
    found, missed, errors = {}, 0, []
    for noun in queries:
        try:
            result = tools._find(noun, remember=False, overlay=False)
        except CallFailed as exc:
            errors.append(exc.kind)
            continue
        missed += result["unmeasured"]
        for obj in result["objects"]:
            found[obj["object_id"]] = obj

    # Never label an object from an old frame, a wrist-only outline, or a
    # different search on the same frame. A merged outline can be ambiguous.
    inv = review.inventory(host)
    current = {}
    for obj in host._things():
        if obj.id not in found or obj.id not in inv["visible_ids"]:
            continue
        mask = obj.masks.get("head")
        if mask is not None and mask.seq == host.snap.seq and mask.cam == "head":
            current[obj.id] = obj
    ids = sorted(current)
    tools._dispatch("look", "head", masks=[current[k] for k in ids] or None)
    review.record_scan(host, ids, complete=not errors and not missed and len(found) == len(ids))
    status = ("partial" if errors else "scanned") if ids else ("search_failed" if errors else "no_matches")
    report = dict(status=status, visible_ids=ids, objects=[found[k] for k in ids],
                  unmeasured=missed, search_errors=errors, **motion)
    host.log(dict(kind="scan_scene", seq=host.snap.seq, step=host.snap.step,
                  **{k: v for k, v in report.items() if k != "objects"}))
    return report
