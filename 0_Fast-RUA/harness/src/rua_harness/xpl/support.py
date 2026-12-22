"""Measure the top of a selected support, including an existing stack, from current RGB."""

from __future__ import annotations

from math import dist, isfinite

from ..robot.results import Mask, Thing
from .oblique import observe, view_geometry
from .rim_vision import initial


def _measure(host, target: Mask | Thing, *, cams="auto") -> Thing:
    if isinstance(target, Mask) and target.seq != host.snap.seq:
        raise ValueError("Old support outline. Find it again before placing.")
    obj = host.dispatch("measure", (target,), {"cams": cams})
    if (not obj.found or obj.seq != host.snap.seq or obj.step != host.snap.step
            or obj.on.startswith("held") or obj.center_xyz is None or obj.size is None
            or obj.top is None or not all(map(isfinite, (*obj.center_xyz, *obj.size, obj.top)))
            or min(obj.size) <= 0 or obj.top <= host.rig.table_z):
        raise ValueError("No current support measurement. Find the support again.")
    if any(cam != mask.cam or mask.seq != obj.seq for cam, mask in obj.masks.items()):
        raise ValueError("Support outlines are from different observations. Measure again.")
    if isinstance(target, Thing):
        # Scene.measure can reassign an old ID to a similar-looking neighbour.
        # A taller stack may change top and centroid z but should stay over its base.
        if (not target.found or target.id != obj.id or target.center_xyz is None or target.size is None
                or not all(map(isfinite, (*target.center, *target.size))) or min(target.size) <= 0
                or dist(target.center[:2], obj.center[:2]) > max(target.size[:2]) / 2):
            raise ValueError("Support moved or identity is ambiguous. Select a fresh outline.")
    return obj


def observed_support(
    host, destination: Mask | Thing, *, inspect_arm: str | None = None, view_index: int = 0,
) -> Thing:
    """Return the verified object. Only an explicitly selected empty arm may move.

    Even a current Thing is remeasured through the host. A single camera can
    reuse the previous object's height, which is unsafe after a placement.
    Use the multi-view hull for the top, without fitting a single rim to a stack.
    """
    if not isinstance(destination, (Mask, Thing)):
        raise ValueError("Select a support Thing or current Mask.")
    obj = _measure(host, destination)
    metrics = {}
    if inspect_arm is not None:
        wrist, head, _ = observe(host, initial(host, obj), inspect_arm, view_index=view_index)
        obj = _measure(host, obj, cams=["head", wrist.name])
        metrics = view_geometry(wrist, head, initial(host, obj))
        if not metrics:
            raise ValueError("Support moved outside the oblique view. Inspect from another side.")

    views = set(obj.views)
    wrists = {f"{arm}_wrist" for arm in host.rig.arms} if inspect_arm is None else {f"{inspect_arm}_wrist"}
    # Reject estimates less precise than the release clearance or a quarter
    # of the narrow footprint, whichever is smaller.
    tolerance = min((host.rig.tip_reach - host.rig.grasp_reach) / 2, min(obj.size[:2]) / 4)
    if ("head" not in views or not views.intersection(wrists) or not views.issubset(obj.masks)
            or obj.warning or obj.err_mm is None or not 0 <= obj.err_mm <= tolerance * 1000
            or any(not 0 <= obj.masks[cam].robot_share <= .25 for cam in views)):
        raise ValueError("Uncertain support height. Obtain clear head and wrist views and remeasure.")
    goal = tuple(map(float, (*obj.center[:2], obj.top)))
    host.log(dict(kind="support_measurement", seq=obj.seq, arm=inspect_arm, target=obj.id,
                  support=goal, views=obj.views, err_mm=obj.err_mm, **metrics))
    return obj


def measure_support(host, destination, *, inspect_arm=None, view_index=0) -> tuple[float, float, float]:
    obj = observed_support(host, destination, inspect_arm=inspect_arm, view_index=view_index)
    return tuple(map(float, (*obj.center[:2], obj.top)))
