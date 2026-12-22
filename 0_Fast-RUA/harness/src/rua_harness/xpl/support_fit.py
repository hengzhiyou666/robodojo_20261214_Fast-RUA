"""Independent two-view verification of an occluded, planar box top."""
from __future__ import annotations

from dataclasses import replace
from math import dist, isfinite
import re

import numpy as np

from ..motion.ik import POS_TOL
from ..vision.matching import SAME_IOU, iou
from ..vision.scene import ON_TABLE, silhouette, solid_points
from .oblique import view_geometry
from .rim_fit import _arc
from .rim_vision import Rim


def possible_base(host, source):
    """A named object under an unassigned elevated source is only a search prior."""
    match = re.fullmatch(r"something at z (-?[0-9]+\.[0-9]{3})", source.on or "")
    if not match:
        return None
    if (source.on_z is None or not isfinite(source.on_z) or source.on_z <= host.rig.table_z + ON_TABLE
            or abs(float(match[1]) - source.on_z) > .0006 or source.center_xyz is None
            or getattr(host, "scene", None) is None or not hasattr(host, "_things")):
        raise ValueError("Need an independently measured supporting surface.")
    bases = [t for t in host._things() if t.id != source.id and t.found and t.size and t.center_xyz is not None
             and not t.on.startswith("held") and dist(t.center[:2], source.center[:2]) < max(t.size[:2]) / 2]
    if len(bases) != 1 or bases[0].on != "table":
        raise ValueError("Missing or ambiguous independent support. Measure the lower object separately.")
    return bases[0].id


def fit_base(host, base, source, cameras):
    """Cross-check an upper hull's bottom against a separately segmented lower box.

    The lower hull can extend into the upper object's occluded volume. Its top
    is therefore fitted from exposed tangents, without using the upper object's
    height in the solve. Both full visible silhouettes must agree afterwards.
    """
    if base.on != "table" or base.round or base.grip_yaw is None or not isfinite(base.grip_yaw):
        raise ValueError("The lower object has no identifiable rectangular top.")
    prior = Rim(*base.center[:2], max(base.size[:2]) / 2, base.top)
    views, blocks = [], []
    for cam in cameras:
        for item in (source, base):
            outline = item.masks[cam]
            known, view = host.scene.mask_and_view(outline)
            if (view.cam != cam or view.camera.name != cam or known.cam != cam or view.seq != host.snap.seq
                    or known.seq != view.seq or known.frame_id != outline.frame_id
                    or not np.array_equal(known.pixels, outline.pixels)):
                raise ValueError("Stale support masks. Remeasure both objects.")
        views.append(view.camera)
        blocks.append(_arc(view.camera, base.masks[cam].pixels, prior)[0])
    if not view_geometry(views[1], views[0], Rim(*source.center[:2], max(source.size[:2]) / 2, source.top)):
        raise ValueError("Need an independent oblique view of the supporting object.")

    # A rectangle's tangent offset is its half-size weighted by the absolute
    # projections of the tangent normal onto the two footprint axes.
    yaw = np.deg2rad(base.grip_yaw)
    c, s = np.cos(yaw), np.sin(yaw)
    rows = np.vstack(blocks)
    axes = np.array([[c, -s], [s, c]])
    a = np.column_stack((rows[:, :2], np.abs(rows[:, :2] @ axes), rows[:, 3]))
    b, weights = rows[:, 4], np.ones(len(rows))
    for _ in range(5):
        result, _, _, singular = np.linalg.lstsq(a * weights[:, None], b * weights, rcond=None)
        residual = a @ result - b
        weights = 1 / np.hypot(1, residual / 2)
    x, y, w, length, top = map(float, result)
    floor = host.rig.table_z
    margin = POS_TOL + base.err_mm / 1000
    if (not np.isfinite(result).all() or singular[-1] < .01 * singular[0]
            or min(w, length) <= margin or not floor + ON_TABLE < top < min(v.position[2] for v in views)
            or dist((x, y), base.center[:2]) > margin
            or max(abs(2 * length - base.size[0]), abs(2 * w - base.size[1])) > 2 * margin
            or any(np.quantile(abs(r), .9) > 2 for r in np.split(residual, [len(blocks[0])]))):
        raise ValueError("No reliable two-view fit of the support top.")
    size = (2 * length, 2 * w, top - floor)
    box = solid_points((x, y), size, base.grip_yaw - 90, False, floor, top)
    for view in views:
        outline, visible = silhouette(view, box)
        if (outline is None or visible < 1 or
                iou(outline & ~source.masks[view.name].pixels, base.masks[view.name].pixels) < SAME_IOU):
            raise ValueError("The fitted support does not match the observed silhouettes.")
    return replace(base, top=top, size=size, center_xyz=(x, y, (top + floor) / 2))
