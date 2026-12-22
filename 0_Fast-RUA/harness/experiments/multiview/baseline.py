"""Offline replay of the existing two-outline hull and right-wrist placement cloud.

The caller supplies aligned observations and a support height. Registration
uses the normal Scene machinery, with no robot in these rendered views and
no online detector. No reference shape, object class or dimensions enter.
"""
from __future__ import annotations

from contextlib import closing
from dataclasses import asdict
from types import SimpleNamespace

import cv2
import numpy as np

from rua_harness.motion.rig import ROBODOJO
from rua_harness.vision.cloud import build_grasp_scene
from rua_harness.vision.placement_cloud import _rectangle, placement_cloud
from rua_harness.vision.scene import Scene, View


def _register(scene, cameras, images, masks):
    views, registered = {}, []
    for i, name in ((0, "head"), (2, "right_wrist")):
        cam, image, mask = cameras[i], images[i], masks[i]
        if (cam.name != name or not np.isfinite(cam.pose).all() or cam.pose.shape != (4, 4)
                or not np.isfinite([cam.fx, cam.fy, cam.cx, cam.cy]).all() or min(cam.fx, cam.fy) <= 0
                or image.shape != (cam.height, cam.width, 3) or image.dtype != np.uint8):
            raise ValueError(f"Invalid calibrated RGB for {name}")
        if mask.dtype != bool or mask.shape != image.shape[:2] or not mask.any():
            raise ValueError(f"Empty or invalid target mask for {name}")
        view = View(name, scene.host.snap.seq, cam, image, arms={}, _robot=np.zeros_like(mask))
        views[name] = view
        registered.append(scene.register(view, mask, "object", 1., {}))
    scene._views = scene.host.snap.seq, views
    # Scene.measure calls hull.shape with both supplied masks. Never count
    # its one-view fallback, which may guess object height from footprint.
    thing = scene.measure(registered, cams=list(views))
    if not thing.found or set(thing.views) != set(views):
        raise ValueError(thing.why_missing or thing.warning or "No two-view hull")
    return thing, views["right_wrist"]


def measure(cameras, images, masks, supports, depths, table_z):
    """Return (hull, placement, diagnostics) using only head and right wrist.

    All observation sequences are in head, left, right order. Depth is
    independent single-image DA3 relative optical Z. Missing data or a failed
    check returns None for the affected stage and a reason in diagnostics.
    """
    info = dict(hull_error=None, placement_error=None)
    hull = None
    try:
        if not np.isfinite(float(table_z)):
            raise ValueError("Invalid table height")
        offline = SimpleNamespace(health=lambda: {"ok": True}, close=lambda: None)
        with closing(Scene("", client=offline, oblique_views=True, refine_oblique=False)) as scene:
            host = SimpleNamespace(scene=scene, snap=SimpleNamespace(seq=1, step=0),
                                   rig=ROBODOJO.on_table(table_z))
            scene.bind(host)
            thing, view = _register(scene, cameras, images, masks)
            if thing.err_mm is None or not np.isfinite([*thing.center, thing.top, *thing.size, thing.err_mm]).all():
                raise ValueError("No finite two-view measurement")
            yaw = None if thing.grip_yaw is None else thing.grip_yaw % 180. - 90.
            hull = dict(center_xy=list(thing.center[:2]), size_xy=list(thing.size[:2]), top_z=thing.top,
                        yaw_deg=yaw, uncertainty_mm=thing.err_mm, opening=None)
            info["hull_warning"] = thing.warning
            if thing.warning:
                raise ValueError(thing.warning)

            target = thing.masks[view.cam].pixels
            depth, support = depths[2], supports[2]
            if (support.dtype != bool or support.shape != target.shape or depth.shape != target.shape
                    or not np.issubdtype(depth.dtype, np.floating)):
                raise ValueError("Invalid right-wrist depth or support mask")
            evidence = build_grasp_scene(view.image, depth, target, support, view.robot, view.camera, host.rig.table_z)
            p90 = float(evidence.target.plane_p90_abs_m * 1000)
            info.update(plane_p90_mm=p90 if np.isfinite(p90) else None,
                        background_points=len(evidence.background), target_points=len(evidence.target.xyz_m))
            cloud = placement_cloud(host, thing, cam=view.cam, scene=evidence)
            _, size, _ = _rectangle(cloud.xyz_m[:, :2])
            placement = dict(center_xy=list(cloud.center_xy), size_xy=size.tolist(), top_z=cloud.top_z,
                             yaw_deg=cloud.yaw_deg, uncertainty_mm=cloud.uncertainty_m * 1000,
                             opening=asdict(cloud.opening) if cloud.opening is not None else None)
            return hull, placement, info
    except (ValueError, TypeError, AttributeError, LookupError, ArithmeticError, cv2.error, np.linalg.LinAlgError) as exc:
        if hull is None:
            info["hull_error"] = str(exc)
            info["placement_error"] = "Missing two-view hull"
        else:
            info["placement_error"] = str(exc)
        return hull, None, info
