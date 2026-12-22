"""Read-only placement review from two separately observed RGB objects.

The release command, carried solid and intended contact are never observations.
True describes the visible spatial relation, not stability or task completion.
"""
from __future__ import annotations

from dataclasses import asdict
from math import atan2, cos, degrees, dist, hypot, radians, sin

import numpy as np

from ..kernel.host import CallFailed
from .scene_review import _finite


def _observed(host, obj):
    """Require both silhouettes on this frame. Single-view heights may be historical."""
    scene = getattr(host, "scene", None)
    record = getattr(scene, "records", {}).get(obj.id)
    if (getattr(record, "set_down", False) or getattr(record, "held_by", None)
            or any(obj.id in held for held in getattr(scene, "carried", {}).values())):
        return False
    if (not obj.found or obj.warning or not obj.on or obj.on.startswith("held")
            or getattr(host.snap, "pictures_behind", 0)
            or (obj.seq, obj.step) != (host.snap.seq, host.snap.step)
            or obj.center_xyz is None or len(obj.center_xyz) != 3 or obj.size is None or len(obj.size) != 3
            or not all(map(_finite, (*obj.center_xyz, obj.top, *obj.size, obj.err_mm)))
            or min(obj.size) <= 0 or not 0 <= obj.err_mm / 1000 <= min(.008, min(obj.size) / 4)
            or abs(obj.top - obj.size[2] / 2 - obj.center[2]) > obj.err_mm / 1000 + .001):
        return False
    views = set(obj.views)
    if "head" not in views or not views.intersection({"left_wrist", "right_wrist"}):
        return False
    for name in views:
        mask = obj.masks.get(name)
        if (mask is None or mask.cam != name or mask.seq != obj.seq or not 0 <= mask.robot_share <= .25
                or mask.frame_id != obj.frame_ids.get(name, mask.frame_id)
                or not isinstance(mask.pixels, np.ndarray) or mask.pixels.dtype != bool
                or mask.pixels.ndim != 2 or not mask.pixels.any()):
            return False
    return True


def _distinct(a, b):
    # A merged outline can receive another ID when the description changes.
    for cam in set(a.views).intersection(b.views):
        left, right = a.masks[cam], b.masks[cam]
        if (left.frame_id != right.frame_id or left.pixels.shape != right.pixels.shape
                or np.count_nonzero(left.pixels & right.pixels) >= .5 * min(
                    np.count_nonzero(left.pixels), np.count_nonzero(right.pixels))):
            return False
    return True


def _axis(obj):
    # grip_yaw lies across the short side. Near-square shapes have no reliable long axis.
    if (obj.round or not _finite(obj.grip_yaw)
            or obj.size[0] - obj.size[1] <= max(2 * obj.err_mm / 1000, .05 * obj.size[0])):
        return None
    return obj.grip_yaw - 90.


def _angle(a, b):
    return abs((a - b + 90.) % 180. - 90.)


def _radius(obj):
    return (max(obj.size[:2]) if obj.round else hypot(*obj.size[:2])) / 2


def _extent(obj, angle):
    """Upper bound on half the footprint projected onto a world axis."""
    yaw = _axis(obj)
    if yaw is None:
        return _radius(obj)
    delta = radians(yaw - angle)
    return (obj.size[0] * abs(cos(delta)) + obj.size[1] * abs(sin(delta))) / 2


def _opening(host, support, release, error):
    # The object may now cover the floor. Reuse a measured opening only if the
    # outer support can be independently registered again in the current views.
    opening = release.get("opening")
    if isinstance(opening, dict) and opening:
        xy, top = release.get("support_xy"), release.get("support_top")
        uncertainty, yaw = release.get("uncertainty_m"), release.get("yaw_deg")
        center = opening.get("center_xy")
        if (not isinstance(xy, (tuple, list)) or len(xy) != 2 or not all(map(_finite, (*xy, top, uncertainty)))
                or not isinstance(center, (tuple, list)) or len(center) != 2 or not all(map(_finite, center))
                or uncertainty < 0 or dist(xy, support.center[:2]) > error + uncertainty
                or abs(top - support.top) > error + uncertainty):
            return None, error
        # A measured long axis is ambiguous modulo 180 degrees. An off-centre
        # slot could now be on the opposite side. Require a current cloud then.
        if dist(center, xy) <= error + uncertainty and (
                opening.get("round") is True or (_finite(yaw) and _axis(support) is not None
                                                 and _angle(yaw, _axis(support)) <= 5.)):
            return opening, error + uncertainty
    if not hasattr(getattr(host, "scene", None), "mask_and_view"):
        return None, error
    from ..vision.placement_cloud import placement_cloud
    try:
        cloud = placement_cloud(host, support)
    except (CallFailed, ValueError, OSError, RuntimeError):
        return None, error
    return (asdict(cloud.opening) if cloud.opening else None), error + cloud.uncertainty_m


def _inserted(host, source, support, release, error, slot):
    opening, error = _opening(host, support, release, error)
    if not opening or not isinstance(opening, dict):
        return None, "Need a measured opening registered to the current target."
    xy, size = opening.get("center_xy"), opening.get("size_xy")
    yaw, floor = opening.get("yaw_deg"), opening.get("floor_z")
    circular = opening.get("round")
    if (not all(isinstance(v, (list, tuple)) and len(v) == 2 for v in (xy, size)) or type(circular) is not bool
            or not all(map(_finite, (*xy, *size, yaw, floor, error)))
            or min(size) <= 2 * error or not host.rig.table_z < floor < support.top - error
            or dist(xy, support.center[:2]) > _radius(support)):
        return None, "Opening boundary or floor is uncertain."
    if slot and not circular and size[0] - size[1] > 2 * error:
        axis = _axis(source)
        if axis is not None and _angle(yaw, axis) > 5.:
            return None, "Cannot confirm alignment with the slot."
    x, y = source.center[0] - xy[0], source.center[1] - xy[1]
    if circular:
        clearance = min(size) / 2 - hypot(x, y) - _radius(source)
    else:
        def clearance_at(axis, width):
            offset = abs(x * cos(radians(axis)) + y * sin(radians(axis)))
            return width / 2 - offset - _extent(source, axis)
        clearance = min(clearance_at(yaw, size[0]), clearance_at(yaw + 90., size[1]))
    bottom = source.top - source.size[2]
    if (clearance <= error or abs(bottom - floor) > error or bottom + error >= support.top
            or source.top < floor + error or source.on == "table"):
        return None, "Cannot confirm the footprint and seating depth within the opening."
    return True, "The observed footprint fits inside the opening and the base reaches its measured floor."


def _threaded(host, source, support, error):
    bottom = source.top - source.size[2]
    if source.on == "table" and abs(bottom - host.rig.table_z) <= error:
        return False, "The object still rests on the table."
    if (source.on == "table" or bottom <= host.rig.table_z + error
            or not hasattr(getattr(host, "scene", None), "mask_and_view")):
        return None, "Need a visible loop and peg clear of the table."
    from ..motion.hanging import hanging_approach
    from ..vision.placement_cloud import placement_cloud
    try:
        obj = placement_cloud(host, source)
        rack = placement_cloud(host, support)
        # Identity checks engagement *as seen*, without replaying any planned displacement.
        hanging_approach(obj.xyz_m, rack.xyz_m, np.eye(4),
                         uncertainty_m=max(obj.uncertainty_m, rack.uncertainty_m))
    except (CallFailed, ValueError, OSError, RuntimeError):
        return None, "Cannot verify a supported peg through a visible loop."
    return True, "A supported peg crosses the observed loop. Check that it stays in place."


def _check(host, source, support, release, relation):
    error = .001 + (source.err_mm + support.err_mm) / 1000
    bottom = source.top - source.size[2]
    distance = dist(source.center[:2], support.center[:2])
    gap = distance - _radius(source) - _radius(support)
    if relation == "beside":
        table = host.rig.table_z
        if any(t.on != "table" or abs(t.top - t.size[2] - table) > error for t in (source, support)):
            return None, "Need both bases visible at the table."
        if gap > max(min(source.size[:2]), min(support.size[:2])) + error:
            return False, "More than one object width separates the footprints."
        angle = degrees(atan2(source.center[1] - support.center[1], source.center[0] - support.center[0]))
        if distance > _extent(source, angle) + _extent(support, angle) + error:
            return True, "Distinct exterior footprints on the same table."
        return None, "The outer footprints are not clearly separated."
    if gap > error:
        return False, "The observed footprints are separated."
    if relation == "hang":
        return _threaded(host, source, support, error)
    if relation in ("inside", "slot"):
        return _inserted(host, source, support, release, error, relation == "slot")
    if relation not in ("on", "aligned"):
        return None, "Unknown spatial relation."
    if (source.on != f"Thing#{support.id}" or not _finite(source.on_z)
            or abs(source.on_z - support.top) > error or abs(bottom - support.top) > error
            or distance + error >= min(support.size[:2]) / 2):
        return None, "Need direct support evidence and a clear footprint over the target."
    if relation == "aligned":
        axes = _axis(source), _axis(support)
        if None in axes:
            return None, "Need two distinguishable long axes."
        delta = _angle(*axes)
        if delta > 15.:
            return False, "Observed long axes disagree."
        if delta > 5.:
            return None, "Angular alignment is uncertain."
    return True, "The observed contact, footprint and requested orientation agree."


def verify_relation(api, support, *, relation=None, source_id=None):
    """Only use identities re-established by observation after the move.

    Never refresh a stale pre-grasp source by ID. Such a jump violates the
    stationary tracking guard, and the source may now share a silhouette.
    """
    host, manager = api.session.host, api.session.manipulation
    release = getattr(manager, "last_release", None) or {}
    if release.get("target") != support.id:
        release = {}
    relation = relation or release.get("relation") or "on"
    key = source_id if source_id is not None else release.get("source")
    if type(key) is not int or key <= 0:
        key = None

    def result(verified, reason):
        return dict(source=key, target=support.id, relation=relation, relation_verified=verified, reason=reason)

    if (not key or key == support.id or {key, support.id} & api._ambiguous
            or any(c.source in (key, support.id) for c in manager.carries.values())):
        return result(None, "Find the released object and target separately with current IDs.")
    if release and (type(release.get("seq")) is not int or release["seq"] >= host.snap.seq):
        return result(None, "Need a new observation after release.")
    sources = [obj for obj in host._things() if obj.id == key]
    if (len(sources) != 1 or not _observed(host, sources[0]) or not _observed(host, support)
            or not _distinct(sources[0], support)):
        return result(None, "Need distinct current head and wrist outlines. Refresh both objects.")
    checked = _check(host, sources[0], support, release, relation)
    if (support.seq, support.step) != (host.snap.seq, host.snap.step):
        return result(None, "The scene changed during verification.")
    return result(*checked)
