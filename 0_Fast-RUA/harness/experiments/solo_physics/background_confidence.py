"""Offline comparison of single-view edge evidence.

This experiment tests a reduced closure cloud against the raw hard check.
The production grasp planner uses the raw point cloud throughout.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from rua_harness.vision.cameras import Camera
from rua_harness.vision.cloud import ObjectCloud, build_grasp_scene as build_raw_scene
from rua_harness.vision.pinch_proposals import _AXES, _bounds


@dataclass(frozen=True)
class MixedEdge:
    """Possible subpixel object boundaries, indexed into the raw background."""
    camera: Camera
    indices: np.ndarray
    uv: np.ndarray


@dataclass(frozen=True)
class GraspScene:
    """Raw RGB reconstruction plus optional evidence for finger closure."""
    target: ObjectCloud
    background: np.ndarray
    _corrected_background: np.ndarray | None = None
    table_edge_corrections: int = 0
    mixed_edge: MixedEdge | None = None

    @property
    def collision_background(self) -> np.ndarray:
        """Table spill corrected along its camera rays. Raw points still guard approach."""
        return self.background if self._corrected_background is None else self._corrected_background


def _blend_fraction(pixel, source, table):
    """Position on the RGB segment from table to object. Reject foreign colours."""
    delta = source - table
    span = (delta * delta).sum(axis=1)
    alpha = ((pixel - table) * delta).sum(axis=1) / np.maximum(span, 1.)
    residual = pixel - table - alpha[:, None] * delta
    valid = (span >= 40**2) & (np.abs(residual).max(axis=1) <= 6)
    return np.where(valid, alpha, np.nan)


def _edge_evidence(rgb, target, support, robot, height, tolerance):
    """Check short profiles across the edge against two independent table samples.

    The first two exterior pixels may contain a tapering depth tail or
    an anti-aliased transition between two surfaces. A flat elevated strip
    or a separate colour discontinuity remains obstacle evidence.
    """
    spill = np.zeros_like(target)
    mixed = np.zeros_like(target)
    clear = ~(robot | target)
    border = cv2.dilate(target.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)))
    y, x = np.nonzero(clear & (border > 0) & (height > tolerance))
    h, w = height.shape
    inside = (x >= 5) & (x < w - 5) & (y >= 5) & (y < h - 5)
    y, x = y[inside], x[inside]
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        def at(offset):
            return y + offset * dy, x + offset * dx

        inner, face, first, second, outside, near, far = map(at, (-2, -1, 0, 1, 2, 3, 5))
        profile = (target[inner] & target[face] & ~robot[inner] & ~robot[face]
                   & clear[second] & clear[outside] & clear[near] & clear[far]
                   & support[near] & support[far]
                   & (abs(height[near]) <= tolerance) & (abs(height[far]) <= tolerance)
                   & (abs(height[outside]) <= tolerance)
                   & (height[inner] > tolerance) & (height[face] > tolerance)
                   & (height[first] <= height[inner] + tolerance)
                   & (height[first] > height[second] + tolerance)
                   & (height[second] >= -tolerance))
        if not profile.any():
            continue
        table = rgb[near].astype(np.float32)
        source = rgb[inner].astype(np.float32)
        profile &= ((np.max(abs(rgb[far] - table), axis=1) <= 8)
                    & (np.max(abs(rgb[outside] - table), axis=1) <= 8)
                    & (np.max(abs(rgb[face] - source), axis=1) <= 8))
        a = _blend_fraction(rgb[first], source, table)
        b = _blend_fraction(rgb[second], source, table)
        # Two raised table pixels with decreasing heights, both labelled
        # support by SAM3. A single thin step does not meet this test.
        taper = (profile & support[first] & support[second] & (height[second] > tolerance)
                 & (abs(a) <= .05) & (abs(b) <= .05))
        spill[first] |= taper
        spill[second] |= taper
        # Require a visibly mixed sample, even when the first pixel is pure
        # foreground. The final check against the measured object is in pinch_proposals.
        transition = ((a >= .2) & (a <= .8)) | ((b >= .2) & (b <= .8))
        mixed[first] |= (profile & ~support[first] & transition & (a <= 1.05)
                         & (b >= -.05) & (a > b + .15))
    return spill, mixed


def build_grasp_scene(rgb, relative, target, support, robot, camera: Camera, plane_z: float):
    raw = build_raw_scene(rgb, relative, target, support, robot, camera, plane_z)
    cloud, background = raw.target, raw.background
    target, support, robot = (np.asarray(mask, bool) for mask in (target, support, robot))
    z = np.asarray(relative, np.float32) * cloud.scale
    y, x = np.nonzero(~(target | robot) & np.isfinite(z) & (z > 0))
    shape = target.shape
    if (not camera.name.endswith("_wrist") or camera.position[2] <= plane_z
            or not 0 <= cloud.plane_p90_abs_m <= .004):
        return GraspScene(cloud, background)
    height = np.full(shape, np.nan, np.float32)
    height[y, x] = background[:, 2] - plane_z
    u, v = cloud.uv.T
    height[v, u] = cloud.xyz_m[:, 2] - plane_z
    spill, mixed = _edge_evidence(rgb, target, support, robot, height, max(.0015, cloud.plane_p90_abs_m))
    indices = np.flatnonzero(spill[y, x])
    corrected = None
    if len(indices):
        uv = np.column_stack((x[indices], y[indices]))
        points = camera.on_plane(uv, plane_z)
        valid = np.isfinite(points).all(axis=1)
        indices = indices[valid]
        corrected = background.copy()
        corrected[indices] = points[valid]
    boundary = np.flatnonzero(mixed[y, x])
    edge = None
    if len(boundary):
        edge = MixedEdge(camera, boundary, np.column_stack((x[boundary], y[boundary])))
    return GraspScene(cloud, background, corrected, len(indices), edge)


@dataclass
class DiagnosticEvidence:
    _obstacles: np.ndarray | None = field(default=None, repr=False)
    _reach: float = 0.
    _closure_mask: np.ndarray | None = field(default=None, repr=False)

    @property
    def observed(self) -> bool:
        return self._obstacles is not None

    def clear(self, pre, pad, rotation) -> bool:
        """Extra veto for analytic and generated candidates, independent of table geometry.

        For constant rotation, each moving vertex projects linearly onto every
        axis. Endpoint extrema bound the entire translation. At the final pose,
        also check the swept finger volume through closure.
        """
        if self._obstacles is None or not len(self._obstacles):
            return True
        local = (self._obstacles - pad) @ rotation
        local[:, 0] += self._reach
        approach = (np.asarray(pre) - pad) @ rotation @ _AXES
        # The Cartesian axes cheaply exclude distant points before the
        # diagonal tests. Use the same projections for all parts and sweeps.
        parts, lower, upper = _bounds()
        low = lower + np.minimum(approach[:3], 0)
        high = upper + np.maximum(approach[:3], 0)
        nearby = ((low <= local) & (local <= high)).all(axis=1)
        if not nearby.any():
            return True
        projected = local[nearby] @ _AXES
        closure = projected if self._closure_mask is None else projected[self._closure_mask[nearby]]
        for lo, hi, close in parts:
            # Every elevated point still vetoes the open hand's approach.
            if _intersects(projected, lo, hi, approach):
                return False
            if close is not None and _intersects(closure, lo, hi, close):
                return False
        return True


def _intersects(projected, lo, hi, delta):
    inside = (projected >= lo + np.minimum(delta, 0)) & (projected <= hi + np.maximum(delta, 0))
    return inside.all(axis=1).any()


def _closure_evidence(scene, thing, threshold, reach):
    """Only discount mixed silhouettes corroborated by the measured top outline."""
    high = scene.background[:, 2] > threshold
    obstacles = scene.background[high]
    observed = scene.collision_background[high, 2] > threshold
    count = 0
    edge = scene.mixed_edge
    if edge is not None and "head" in thing.views and edge.camera.name in thing.views:
        # A partial-depth pixel can be far outside the object in 3-D. Test
        # its ray at the independently measured top, within one pixel.
        hits = edge.camera.on_plane(edge.uv, thing.top)
        depth = edge.camera.project(hits)[1]
        tolerance = np.minimum(depth / min(edge.camera.fx, edge.camera.fy), thing.err_mm / 1000)
        xy = hits[:, :2] - thing.center[:2]
        if thing.round:
            gap = np.linalg.norm(xy, axis=1) - thing.size[0] / 2
        else:
            yaw = np.radians(thing.grip_yaw)
            c, s = np.cos(yaw), np.sin(yaw)
            extent = np.abs(xy @ np.array([[-s, c], [c, s]]))
            gap = (extent - np.asarray(thing.size[:2]) / 2).max(axis=1)
        supported = (np.abs(gap) <= tolerance) & (depth > 0)
        mask = np.zeros(len(high), bool)
        mask[edge.indices[supported]] = True
        discount = mask[high] & observed
        count = int(discount.sum())
        observed &= ~discount
    return DiagnosticEvidence(_obstacles=obstacles, _reach=reach, _closure_mask=observed), count
