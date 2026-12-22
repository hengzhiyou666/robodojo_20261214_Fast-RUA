"""Optional offline registration ablation for clouds already in world coordinates.

Fit a small rigid correction to the moving target, retaining the camera prior on
failure. Agreement with the reference can't detect scale drift shared by both
views and must never be used as a bound on the absolute placement error.
"""
from __future__ import annotations

import cv2
import numpy as np


# Work in millimetres about the object, so rotations don't appear as large
# translations about the robot base. These limits only govern this experiment.
_RADIUS = 6.
_MAX_SHIFT = 4.
_MAX_ANGLE = 3.
_MIN_OVERLAP = .4


def _split(xyz):
    # One sample per voxel. Reserve disjoint voxels for checking the fit.
    _, keep = np.unique(np.floor(xyz / .8), axis=0, return_index=True)
    sample = np.random.default_rng(409).permutation(keep)[:5200]
    n = len(sample) // 5
    return xyz[sample[n:]], xyz[sample[:n]]


def _search(points):
    # OpenCV FLANN's single KD-tree avoids randomized tree construction.
    tree = cv2.flann_Index(np.ascontiguousarray(points, np.float32), dict(algorithm=4))

    def knn(query, k=1):
        idx, d2 = tree.knnSearch(np.ascontiguousarray(query, np.float32), k)
        return idx, np.sqrt(d2)
    return knn


def _normals(points, search):
    idx, _ = search(points, 12)
    local = points[idx]
    local -= local.mean(axis=1, keepdims=True)
    vals, vecs = np.linalg.eigh(local.transpose(0, 2, 1) @ local)
    planar = (vals[:, 0] <= .2 * vals[:, 1]) & (vals[:, 1] > .06 * vals[:, 2])
    return vecs[:, :, 0], planar


def register(reference, moving):
    """Return (aligned world XYZ in metres, JSON diagnostics). No input mutation.

    On rejection, return the original moving array. shift_mm and rotation_deg
    describe the trial correction about the moving median, even if rejected.
    """
    a, b = np.asarray(reference), np.asarray(moving)
    diag = dict(accepted=False, reason="", shift_mm=0., rotation_deg=0.,
                overlap=0., before_mm=None, after_mm=None, iterations=0)

    def reject(reason):
        diag["reason"] = reason
        return b, diag

    for p in (a, b):
        if p.ndim != 2 or p.shape[1] != 3 or p.dtype.kind not in "fiu" or not np.isfinite(p).all():
            return reject("invalid_input")
        if len(p) < 120:
            return reject("too_few_points")
        if p.min() < -1000 or p.max() > 1000:  # extreme values overflow the float32 search
            return reject("invalid_input")
    origin = np.median(b.astype(float), axis=0)
    x, vx = _split((a - origin) * 1000.)
    y, vy = _split((b - origin) * 1000.)
    for cloud in (x, y):
        if len(cloud) < 96:
            return reject("too_few_voxels")
        if np.linalg.eigvalsh(np.cov(cloud.T))[0] < .5**2:
            return reject("degenerate_geometry")
    near_x, near_y = _search(x), _search(y)
    diag["overlap"] = float(min((near_x(y)[1] < _RADIUS).mean(),
                                (near_y(x)[1] < _RADIUS).mean()))
    if diag["overlap"] < _MIN_OVERLAP:
        return reject("low_overlap")

    normals, stable = _normals(x, near_x)
    r, t = np.eye(3), np.zeros(3)
    for i in range(12):
        diag["iterations"] = i + 1
        moved = y @ r.T + t
        idx, distances = near_x(moved)
        idx = idx[:, 0]
        keep = (distances[:, 0] < _RADIUS) & stable[idx]
        if keep.sum() < max(60, .2 * len(y)):
            return reject("insufficient_surface")
        p, q, n = moved[keep], x[idx[keep]], normals[idx[keep]]
        residual = ((q - p) * n).sum(axis=1)
        # Cauchy-weighted point-to-plane update. Normalise the rotational
        # columns by the object's radius for a dimensionless rank test.
        radius = max(1., np.median(np.linalg.norm(p, axis=1)))
        design = np.column_stack([np.cross(p, n) / radius, n])
        weight = 1. / np.hypot(1., residual / 2.)
        step, _, _, s = np.linalg.lstsq(design * weight[:, None], residual * weight, rcond=None)
        if s[-1] < .035 * s[0]:
            return reject("unobservable_motion")
        dr = cv2.Rodrigues(step[:3] / radius)[0]
        r, t = dr @ r, dr @ t + step[3:]
        diag.update(shift_mm=float(np.linalg.norm(t)),
                    rotation_deg=float(np.rad2deg(np.arccos(np.clip((np.trace(r) - 1.) / 2., -1., 1.)))))
        if diag["shift_mm"] > _MAX_SHIFT or diag["rotation_deg"] > _MAX_ANGLE:
            return reject("correction_limit")
        if np.linalg.norm(step) < .01:
            break
    else:
        return reject("no_convergence")

    # Both directions must improve on points excluded from fitting. A
    # nearest-neighbour check in only one direction rewards partial overlap.
    def score(rotation, offset):
        fwd = near_x(vy @ rotation.T + offset)[1]
        rev = near_y((vx - offset) @ rotation)[1]
        return np.array([np.minimum(d, _RADIUS).mean() for d in (fwd, rev)])

    before, after = score(np.eye(3), np.zeros(3)), score(r, t)
    diag.update(before_mm=float(before.mean()), after_mm=float(after.mean()))
    if np.any(after >= before) or diag["before_mm"] - diag["after_mm"] < .05:
        return reject("no_validation_gain")
    diag.update(accepted=True, reason="validated", rotation=r.tolist(),
                translation_m=(origin - r @ origin + t / 1000.).tolist())
    return (b - origin) @ r.T + origin + t / 1000., diag
