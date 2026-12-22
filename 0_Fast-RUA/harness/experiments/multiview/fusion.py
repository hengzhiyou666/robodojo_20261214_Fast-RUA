"""Observation-only fusion. Neither mesh metadata nor shape nouns enter this module."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np

from rua_harness.vision.cloud import build_cloud
from rua_harness.vision.placement_cloud import _rectangle

from .contours import fit_contours

PAIRS = {"head_right": (0, 2), "head_left": (0, 1), "wrists": (1, 2), "triple": (0, 1, 2)}
EMPTY = np.empty((0, 6), np.float32)


@dataclass(frozen=True)
class Cloud:
    points: np.ndarray  # XYZ metres and RGB on 0..255
    p90_mm: float
    scale: float
    sample_mm: float

    @property
    def weight(self):
        # Favour finer sampling and smaller local support residuals. This
        # only blends voxels and does not define an error bound.
        return 1. / (1. + self.sample_mm**2 + self.p90_mm**2)


def reconstruct(camera, image, mask, support, relative, table_z):
    if mask.sum() < 50 or mask.mean() > .7:
        raise ValueError("Missing or oversized mask")
    item = build_cloud(image, relative, mask, support & ~mask, camera, table_z)
    x, y = item.uv.T
    pixels = np.column_stack((item.xyz_m, image[y, x])).astype(np.float32)
    residual = 1000. * item.plane_p90_abs_m
    spacing = np.median(camera.project(item.xyz_m)[1]) * 1000. / min(camera.fx, camera.fy)
    if len(x) < 50 or not np.isfinite([residual, spacing, item.scale]).all() or spacing <= 0:
        raise ValueError("Unverifiable depth")
    return Cloud(pixels, float(residual), item.scale, float(spacing))


def reproject(points, cameras, masks):
    """Require support from all selected silhouettes, allowing two pixels at the boundary."""
    if len(cameras) < 2 or len(cameras) != len(masks):
        raise ValueError("Need distinct calibrated views")
    keep = np.ones(len(points), bool)
    for cam, mask in zip(cameras, masks):
        allowed = cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8))
        uv, z = cam.project(points[:, :3])
        x, y = np.rint(uv).astype(int).T
        inside = (0 < z) & (x >= 0) & (x < cam.width) & (y >= 0) & (y < cam.height)
        keep &= inside
        idx = np.flatnonzero(keep)
        keep[idx] &= allowed[y[idx], x[idx]] != 0
    return keep


def fuse(clouds, cell=.001, *, clip=None):
    """One vote per camera per world voxel. Return visible samples, never fill holes."""
    if not clouds or not np.isfinite(cell) or cell <= 0:
        raise ValueError("Need clouds and a positive voxel size")
    rows, weights = [], []
    for cloud in clouds:
        points = cloud.points
        if points.ndim != 2 or points.shape[1] != 6 or not np.isfinite(points).all():
            raise ValueError("Invalid XYZRGB points")
        if clip is not None:
            points = points[reproject(points, *clip)]
        if len(points) < 20:
            raise ValueError("Insufficient common silhouette support")
        bins = np.floor(points[:, :3] / cell).astype(np.int64)
        _, idx = np.unique(bins, axis=0, return_index=True)
        rows.append(points[idx])
        weights.append(np.full(len(idx), cloud.weight))
    points = np.vstack(rows)
    bins = np.floor(points[:, :3] / cell).astype(np.int64)
    _, inverse = np.unique(bins, axis=0, return_inverse=True)
    w, inverse = np.concatenate(weights), inverse.ravel()
    total = np.bincount(inverse, w)
    result = [np.bincount(inverse, w * column) / total for column in points.T]
    return np.column_stack(result).astype(np.float32)


def cloud_shape(points, table_z):
    """Same simple readout on every depth ablation, with no contour prior."""
    if len(points) < 50:
        raise ValueError("Too few observed points")
    top = float(np.percentile(points[:, 2], 98))
    if top <= table_z:
        raise ValueError("Top below support")
    center, size, yaw = _rectangle(points[:, :2])
    if min(size) <= .001:
        raise ValueError("Footprint unresolved")
    return dict(center_xy=center, size_xy=size, top_z=top,
                yaw_deg=None if size[0] - size[1] < .05 * size[0] else yaw)


def consistent_colour(images, masks):
    # A coarse identity veto only. Matching colours do not establish identity.
    chroma = []
    for rgb, mask in zip(images, masks):
        if mask.sum() < 50:
            return False
        med = np.median(rgb[mask], axis=0)
        chroma.append(med / max(1., med.sum()))
    return all(np.linalg.norm(a - b) < .15 for a, b in combinations(chroma, 2))


def fit_views(cameras, images, masks, ids, table_z):
    selected = [masks[i] for i in ids]
    if not consistent_colour([images[i] for i in ids], selected):
        raise ValueError("Missing mask or inconsistent colour")
    result = fit_contours([cameras[i] for i in ids], selected, table_z)
    result["views"] = list(ids)
    return result


def choose_fit(fits, *, economical=False):
    """Prefer the fixed head + right wrist for a cheap outer-only measurement.

    For local apertures prefer the triple or both wrists. Incoherent pair-only
    alternatives veto a fallback. This is a simulated observation choice and
    never moves an arm.
    """
    first = fits["head_right"]
    if economical and first is not None and first["residual_px"] <= 1.5:
        return first
    if fits["triple"] is not None:
        return fits["triple"]
    candidates = [fits[key] for key in ("wrists", "head_right", "head_left") if fits[key] is not None]
    if not candidates:
        return None
    for a, b in combinations(candidates, 2):
        if (np.linalg.norm(np.subtract(a["center_xy"], b["center_xy"])) > .005
                or abs(a["top_z"] - b["top_z"]) > .006 or a["kind"] != b["kind"]):
            return None
    return candidates[0]
