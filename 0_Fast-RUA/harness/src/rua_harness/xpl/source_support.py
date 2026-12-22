"""Verify a pickup surface from current, independent RGB measurements."""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import cos, dist, hypot, isfinite, radians, sin
import re

import numpy as np

from ..motion.grasp_geometry import TABLE_MARGIN_M, _hand_vertices, table_clearance
from ..motion.ik import POS_TOL
from ..motion.rig import Rig
from ..robot.results import Thing
from ..vision.matching import SAME_IOU, iou
from .support import _measure
from .support_fit import fit_base, possible_base


def support_id(rig, source: Thing) -> int | None:
    """An on_z estimate alone cannot distinguish a support from an occlusion."""
    if source.on == "table":
        if source.on_z is not None and not abs(source.on_z - rig.table_z) <= POS_TOL:
            raise ValueError("Inconsistent source table height. Remeasure the source.")
        return None
    match = re.fullmatch(r"Thing#([1-9][0-9]*)", source.on or "")
    if (not match or int(match[1]) == source.id or source.on_z is None
            or not isfinite(source.on_z) or not source.on_z > rig.table_z):
        raise ValueError("Measure the source and its supporting object separately before grasping.")
    return int(match[1])


def contact_frame(rig: Rig, source: Thing, support_z: float | None):
    """Use a local contact plane only. All coordinates stay in world metres."""
    if support_z is None:
        if support_id(rig, source) is not None:
            raise ValueError("Missing source support height.")
        return rig, source
    if (not isfinite(support_z) or support_z <= rig.table_z or support_id(rig, source) is None
            or source.on_z != support_z):
        raise ValueError("Unverified source support height.")
    return rig.on_table(support_z), replace(source, on="table")


def _check(host, item, cameras):
    reach = (host.rig.tip_reach - host.rig.grasp_reach) / 2
    if (not item.found or item.seq != host.snap.seq or item.step != host.snap.step or item.warning
            or item.size is None or len(item.size) != 3 or item.center_xyz is None or len(item.center) != 3
            or item.top is None or item.err_mm is None
            or not all(map(isfinite, (*item.size, *item.center, item.top))) or min(item.size) <= 0
            or not 0 <= item.err_mm / 1000 <= min(min(item.size[:2]) / 4, reach)
            or not set(cameras).issubset(item.views) or not set(cameras).issubset(item.masks)
            or any(m.seq != item.seq or m.cam != c or not 0 <= m.robot_share <= .25
                   or not isinstance(m.pixels, np.ndarray) or m.pixels.dtype != bool or not m.pixels.any()
                   for c, m in item.masks.items())):
        raise ValueError("Need clear current head and wrist measurements of each layer.")
    floor = host.rig.table_z if support_id(host.rig, item) is None else item.on_z
    tolerance = POS_TOL + item.err_mm / 1000
    if (abs(item.top - item.size[2] - floor) > tolerance
            or abs(item.center[2] - item.top + item.size[2] / 2) > tolerance):
        raise ValueError("Layer geometry disagrees with its measured support height.")


def _radius(item):
    return (max(item.size[:2]) if item.round else hypot(*item.size[:2])) / 2


def _supported(layer, child, margin):
    """Check the projected centre with a measurement margin on each edge."""
    delta = np.subtract(child.center[:2], layer.center[:2])
    if layer.round or layer.grip_yaw is None:
        return np.linalg.norm(delta) + margin < min(layer.size[:2]) / 2
    if not isfinite(layer.grip_yaw):
        return False
    angle = radians(layer.grip_yaw)
    across = np.array([cos(angle), sin(angle)])
    along = np.array([-across[1], across[0]])
    return (abs(delta @ across) + margin < layer.size[1] / 2
            and abs(delta @ along) + margin < layer.size[0] / 2)


@dataclass(frozen=True)
class SourceSupport:
    rig: Rig  # local plane for generating contacts, never the physical chain
    layers: tuple[Thing, ...]

    def clear(self, chain, joints):
        """Permit a descent to a lower goal only clear of each measured layer."""
        poses = np.stack([chain.grasp_pose(q) for q in joints])
        lowest = table_clearance(chain.rig, poses[:, :3, 3], poses[:, :3, :3]) + chain.rig.table_z
        for layer in self.layers:
            margin = TABLE_MARGIN_M + layer.err_mm / 1000
            for pose in poses[lowest < layer.top + margin]:
                # Separate the full open/closed hand envelope from a cylinder
                # containing the layer, along a horizontal separating axis.
                delta = pose[:2, 3] - layer.center[:2]
                distance = np.linalg.norm(delta)
                radius = _radius(layer) + margin
                if distance <= radius:
                    return False
                normal = delta @ pose[:2, :3] / distance
                near = (_hand_vertices() @ normal).min() - chain.rig.grasp_reach * normal[0]
                if distance + near <= radius:
                    return False
        return True


def verify_support(host, item: Thing, arm: str, goal):
    """Confirm every named layer down to the table after the last wrist move."""
    unassigned = possible_base(host, item)
    if unassigned is not None:
        item = replace(item, on=f"Thing#{unassigned}")
    key = support_id(host.rig, item)
    if key is None:
        return item, None
    cameras = ["head", f"{arm}_wrist"]
    _check(host, item, cameras)
    known = {t.id: t for t in host._things()} if hasattr(host, "_things") else {}
    visited = {item.id}
    child, layers = item, []
    while key is not None:
        if key in visited or key not in known:
            raise ValueError("Missing or ambiguous supporting object. Measure each layer separately.")
        visited.add(key)
        layer = _measure(host, known[key], cams=cameras)
        _check(host, layer, cameras)
        if key == unassigned:
            layer = fit_base(host, layer, child, cameras)
        margin = POS_TOL + max(child.err_mm, layer.err_mm) / 1000
        if (abs(layer.top - child.on_z) > margin or abs(layer.top + child.size[2] - child.top) > margin
                or not _supported(layer, child, margin)
                or any(iou(layer.masks[c].pixels, child.masks[c].pixels) >= SAME_IOU for c in cameras)):
            raise ValueError("Inconsistent or merged supporting object. Remeasure both layers.")
        if (goal is not None and goal[2] < layer.top + margin and
                dist(goal[:2], layer.center[:2]) <= _radius(layer) + _radius(item) + margin):
            raise ValueError("The lower destination overlaps the source support.")
        layers.append(layer)
        child, key = layer, support_id(host.rig, layer)
    # Use the newly observed support, never the old height stored in on_z.
    base = layers[0]
    fresh = replace(item, on_z=base.top, err_mm=max(item.err_mm, base.err_mm))
    host.log(dict(kind="source_support", source=item.id, seq=item.seq,
                  layers=[t.id for t in layers], support_z=base.top, fitted=unassigned is not None))
    return fresh, SourceSupport(host.rig.on_table(base.top), tuple(layers))
