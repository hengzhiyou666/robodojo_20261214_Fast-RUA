"""Exterior X5 pinch feasibility using the two inner pad faces and a measured solid.

A candidate is expressed at the commanded grasp point, in world metres. The
object model is an upright oriented box or cylinder on its measured support.
This local check does not certify friction, object identity or path clearance.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np

from ..robot.results import Thing
from .grasp_geometry import PAD_BACK_M, PAD_LENGTH_M, TABLE_MARGIN_M, table_clearance
from .ik import POS_TOL, ROT_TOL
from .pose import rotation_of
from .rig import Rig
from .rim import _RIM_RESERVE, _SHOULDER_X


@dataclass(frozen=True)
class PinchContact:
    ok: bool
    reason: str
    clearance: float = 0.
    overlap: float = 0.
    score: float = 0.


@lru_cache(maxsize=1)
def _pad_faces():
    """Half-planes of the two tapered X5 working faces in flange X,Z.

    Sliding the fingers changes only Y. The innermost vertices on each
    finger define the contact face, whose tip is narrower than its root.
    """
    import cv2
    from ..vision.robotmask import load_model

    model = load_model()
    faces = []
    for part in model.parts:
        if part.link not in model.finger_origins:
            continue
        origin = model.finger_origins[part.link]
        points = part.verts.T @ origin[:3, :3].T + origin[:3, 3]
        y = np.abs(points[:, 1])
        inner = points[y <= y.min() + 1e-6][:, [0, 2]]
        hull = cv2.convexHull(inner.astype(np.float32)).reshape(-1, 2).astype(float)
        if len(hull) < 3:
            raise ValueError("Missing finger contact face.")
        faces.append(hull)
    if len(faces) != 2:
        raise ValueError("Expected two X5 finger pads.")
    edge = np.vstack([np.roll(face, -1, axis=0) - face for face in faces])
    normals = np.column_stack((edge[:, 1], -edge[:, 0]))
    vertices = np.vstack(faces)
    limits = (normals * vertices).sum(axis=1)
    return normals, limits, vertices[:, 0].min(), vertices[:, 0].max()


def _overlap(rig, pad, rotation, points, height, margin):
    """Clip a common vertical strip on both object sides against both pads.

    points contains the strip's bottom corners at the support height. Each
    edge implies an upper or lower bound on contact height. Both fingers
    must have contact at the same heights, even on a tilted approach.
    """
    normals, limits, _, _ = _pad_faces()
    local = (points - pad) @ rotation[:, [0, 2]]
    local[:, 0] += rig.grasp_reach
    slack = limits - (local @ normals.T).max(axis=0)
    slopes = normals @ rotation[2, [0, 2]]
    upper, lower = slopes > 1e-10, slopes < -1e-10
    if np.any(slack[~(upper | lower)] < -1e-10):
        return 0.
    bottom = (slack[lower] / slopes[lower]).max(initial=margin)
    top = (slack[upper] / slopes[upper]).min(initial=height - margin)
    return float(max(0., top - bottom))


def _margin(rig, thing):
    if (not thing.found or thing.size is None or len(thing.size) != 3 or thing.center_xyz is None
            or len(thing.center_xyz) != 3 or thing.top is None or thing.err_mm is None
            or not all(map(math.isfinite, (*thing.size, *thing.center_xyz, thing.top, thing.err_mm, rig.table_z)))
            or min(thing.size) <= 0 or not 0 <= thing.err_mm / 1000 <= (rig.tip_reach - rig.grasp_reach) / 2
            or not thing.round and (thing.grip_yaw is None or not math.isfinite(thing.grip_yaw))):
        return None
    margin = POS_TOL + thing.err_mm / 1000
    if (thing.on != "table" or abs(thing.top - rig.table_z - thing.size[2]) > margin
            or thing.on_z is not None and not abs(thing.on_z - rig.table_z) <= margin):
        return None
    return margin


def pinch_contact(rig: Rig, thing: Thing, pad, rotation) -> PinchContact:
    """Check an actual or proposed world-from-link6 rotation at a world pad point."""
    margin = _margin(rig, thing)
    pad, rotation = np.asarray(pad, float), np.asarray(rotation, float)
    if margin is None:
        return PinchContact(False, "measurement")
    if (pad.shape != (3,) or rotation.shape != (3, 3) or not np.isfinite(pad).all()
            or not np.isfinite(rotation).all() or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
            or np.linalg.det(rotation) < 0):
        return PinchContact(False, "pose")
    clearance = float(table_clearance(rig, [pad], [rotation])[0])
    if clearance < TABLE_MARGIN_M + margin:
        return PinchContact(False, "table", clearance)
    approach, close = rotation[:, 0], rotation[:, 1]
    if approach[2] > math.sin(ROT_TOL) or np.linalg.norm(close[:2]) < .9:
        return PinchContact(False, "orientation", clearance)

    length, width, _ = thing.size
    height = thing.top - rig.table_z
    base = np.array([*thing.center[:2], rig.table_z])
    centre = base + (0., 0., height / 2)
    # A rectangular solid can be pinched across either pair of opposing
    # faces. A cylinder contacts each finger along a vertical generator.
    yaw = math.atan2(close[1], close[0]) if thing.round else math.radians(thing.grip_yaw)
    normal = np.array([math.cos(yaw), math.sin(yaw), 0.])
    tangent = np.array([-normal[1], normal[0], 0.])
    if not thing.round and abs(close @ tangent) > abs(close @ normal):
        normal, tangent = tangent, normal
        width, length = length, width
    if thing.round:
        width, length = max(width, length), min(width, length)
    # Excess skew would put first contact on an edge or a single corner.
    skew = height * abs(close[2]) + (0. if thing.round else length * abs(close @ tangent))
    if skew > 2 * PAD_BACK_M:
        return PinchContact(False, "alignment", clearance)
    span = width * abs(close @ normal) + skew
    reserve = margin + abs((pad - centre) @ close)
    closed = rig.gripper.gap(rig.gripper.closed, True)
    if (span + 2 * reserve + math.hypot(length, height) * math.sin(ROT_TOL) >= rig.gripper.open_gap_m
            or min(width, length) <= closed + 2 * reserve):
        return PinchContact(False, "opening", clearance)

    # Project the full measured solid towards the palm to keep the bulky
    # finger shoulders outside it. This also matters on side approaches.
    extent = (width * np.linalg.norm(approach[:2]) if thing.round else
              length * abs(approach @ tangent) + width * abs(approach @ normal))
    rear = (centre - pad) @ approach - (extent + height * abs(approach[2])) / 2
    if rear + rig.grasp_reach < _SHOULDER_X + _RIM_RESERVE:
        return PinchContact(False, "shoulder", clearance)

    _, _, start, end = _pad_faces()
    offset = (pad - centre + ((start + end) / 2 - rig.grasp_reach) * approach) @ tangent
    half_strip = PAD_LENGTH_M / 4
    if thing.round:
        along = [0.]
    else:
        bound = length / 2 - margin - half_strip
        if bound < 0:
            return PinchContact(False, "face", clearance)
        middle = np.clip(offset, -bound, bound)
        along = [middle - half_strip, middle + half_strip]
    points = np.array([base + u * tangent + v * normal for u in along for v in (-width / 2, width / 2)])
    overlap = _overlap(rig, pad, rotation, points, height, margin)
    if overlap < PAD_LENGTH_M / 2:
        return PinchContact(False, "contact", clearance, overlap)
    score = min(1., overlap / PAD_LENGTH_M) / (1 + (2 * offset / length) ** 2)
    return PinchContact(True, "ok", clearance, overlap, float(score))


def pinch_heights(rig: Rig, thing: Thing) -> tuple[float, ...]:
    """Feasible vertical pad-reference heights in metres, best contact first."""
    margin = _margin(rig, thing)
    if margin is None:
        return ()
    _, _, start, end = _pad_faces()
    zmin = max(rig.table_z + rig.tip_reach - rig.grasp_reach + TABLE_MARGIN_M + margin,
               thing.top - (rig.grasp_reach - _SHOULDER_X) + _RIM_RESERVE)
    zmax = thing.top - margin + end - rig.grasp_reach - PAD_LENGTH_M / 2
    if zmax < zmin:
        return ()
    # Keep some tolerance for the final IK residual near the table.
    zmin = min(zmin + POS_TOL, (zmin + zmax) / 2)
    centered = (thing.top + rig.table_z + start + end) / 2 - rig.grasp_reach
    rotation = rotation_of(90., 0. if thing.round else thing.grip_yaw, 0.)
    heights = dict.fromkeys((float(np.clip(centered, zmin, zmax)), zmin, (zmin + zmax) / 2))
    return tuple(z for z in heights if pinch_contact(rig, thing, (*thing.center[:2], z), rotation).ok)
