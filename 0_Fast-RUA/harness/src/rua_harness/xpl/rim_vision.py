"""RGB-only, active two-view measurement of an upright circular opening.

A measurement from the policy identifies *which* object to observe. It is
only a search prior. Both silhouettes and camera poses used in the final
fit come from the observation *after* moving the wrist.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from math import dist

import numpy as np

from ..robot.results import Mask, Thing
from .oblique import observe, view_geometry
from .rim_fit import fit as _fit


@dataclass(frozen=True)
class Rim:
    x: float
    y: float
    radius: float
    top: float
    label: str = ""
    support_z: float | None = None  # populated only after independent layer verification


def initial(host, obj: Mask | Thing) -> Rim:
    """Estimate the viewing distance from a selected mask or known object."""
    if not isinstance(obj, (Mask, Thing)):
        raise ValueError("Select a Mask from find() or a Thing from measure().")
    if isinstance(obj, Mask) and obj.seq != host.snap.seq:
        raise ValueError("Old outline. Run find() again after the arm moved.")
    if isinstance(obj, Mask) or obj.seq != host.snap.seq:
        obj = host.dispatch("measure", (obj,), {})
    if (not obj.found or obj.seq != host.snap.seq or obj.center_xyz is None
            or obj.size is None or obj.top is None or obj.on.startswith("held")):
        raise ValueError("No current measurement of a free-standing object.")
    x, y, _ = obj.center_xyz
    # Partial occlusion typically shortens the minor axis of an opening.
    radius = max(obj.size[:2]) / 2
    top = obj.top
    if (not np.isfinite([x, y, radius, top]).all() or not 0 < radius <= 0.5
            or top <= host.rig.table_z):
        raise ValueError("Invalid measured position or size.")
    return Rim(float(x), float(y), float(radius), float(top), obj.label)


def _outline(host, cam, rim):
    """Associate an instance in a fresh image by reprojection, not detector order."""
    pixel = cam.pixel((rim.x, rim.y, rim.top))
    if pixel is None:
        raise ValueError(f"Target outside {cam.name}.")
    points = [{"at": pixel}]
    if rim.label and not rim.label.startswith(("at (", "box (")):
        points.insert(0, {"text": rim.label})
    for query in points:
        matches = []
        for mask in host.dispatch("find", (cam.name,), query):
            if mask.seq != host.snap.seq or mask.robot_share > 0.25:
                continue
            xy = cam.on_plane(mask.centroid, rim.top)[0, :2]
            offset = dist(xy, (rim.x, rim.y))
            # In an oblique view a tall wall can move the silhouette centroid
            # well below the mouth. The projected top centre remains inside.
            u, v = np.rint(pixel).astype(int)
            covers = 0 <= v < cam.height and 0 <= u < cam.width and mask.pixels[v, u]
            if np.isfinite(offset) and (offset < 0.8 * rim.radius or covers):
                matches.append((offset, mask))
        if matches:
            return min(matches, key=lambda pair: pair[0])[1]
    raise ValueError(f"No fresh matching outline in {cam.name}. Re-observe before grasping.")


def refine(host, rim: Rim, arm: str, *, view_index=0) -> tuple[Rim, Mask]:
    """Take an active close view and localize a circular rim without depth."""
    wrist, head, _ = observe(host, rim, arm, view_index=view_index)
    near, side = _outline(host, wrist, rim), _outline(host, head, rim)
    result = _fit(rim, wrist, head, near.pixels, side.pixels, host.rig.table_z)
    metrics = view_geometry(wrist, head, result)
    if not metrics:
        raise ValueError("The fitted rim requires a new oblique wrist view.")
    host.log({"kind": "rim_observation", **metrics, "arm": arm, "seq": host.snap.seq,
              "prior": asdict(rim), "rim": asdict(result), "masks": [near.id, side.id]})
    return result, near


def wrist_scene(host, mask: Mask):
    """Use the exact registered wrist image that supplied the target outline."""
    if not mask.cam.endswith("_wrist"):
        raise ValueError("The wrist observation is stale or belongs to another camera.")
    return rgb_scene(host, mask)


def rgb_scene(host, mask: Mask):
    """Scale RGB depth on the physical table, even for objects on a support."""
    from ..vision.cloud import build_grasp_scene
    from ..vision.wrist_depth import predict

    known, view = host.scene.mask_and_view(mask)
    if (view.cam not in ("head", "left_wrist", "right_wrist")
            or view.cam != mask.cam or known.cam != mask.cam
            or not (view.seq == known.seq == mask.seq == host.snap.seq)):
        raise ValueError("The RGB observation is stale or belongs to another camera.")
    # SAM's tabletop mask sets the metric scale only. Other objects remain in
    # the collision cloud even when the table segmentation excludes them.
    clear = ~(known.pixels | view.robot)
    for prompt in dict.fromkeys(("tabletop", host.scene.table_words)):
        regions = host.scene.segment(view, text=prompt, min_score=.1, max_masks=8)
        support = np.zeros_like(clear)
        for region in regions:
            support |= np.asarray(region.mask, bool)
        if np.count_nonzero(support & clear) >= 256:
            break
    else:
        raise ValueError("No visible support for RGB depth calibration.")
    relative = predict(view.image, view.camera)
    return build_grasp_scene(view.image, relative, known.pixels, support, view.robot,
                             view.camera, host.rig.table_z)
