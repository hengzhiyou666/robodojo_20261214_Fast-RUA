"""Recover an upright circular rim from two calibrated RGB silhouettes."""

from dataclasses import replace
from math import dist

import cv2
import numpy as np


_DISAGREE = "Head and wrist disagree on the rim. Re-measure from another view."
_ANGLES = np.arange(128) * (2 * np.pi / 128)
_NORMALS = np.column_stack((np.cos(_ANGLES), np.sin(_ANGLES)))


def _arc(camera, mask, prior, *, wrist=False):
    """Return tangent equations for the exposed upper arc, in pixel units."""
    edges, _ = cv2.findContours(mask.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not edges:
        raise ValueError("Empty wrist view." if wrist else _DISAGREE)
    contour = max(edges, key=cv2.contourArea)[:, 0, :]
    if (len(contour) < 24 or (contour <= 0).any()
            or (contour >= [camera.width - 1, camera.height - 1]).any()):
        raise ValueError("Incomplete rim in the wrist view. Increase observation distance."
                         if wrist else _DISAGREE)

    # Normalize rays to one metre of vertical drop. In direction n, each
    # horizontal section has support (n·(center - camera_xy) + radius) / drop.
    # Where the maximum is positive, a lower section of equal or smaller
    # radius cannot attain it. This excludes the side wall and the base.
    rays = camera.rays(cv2.convexHull(contour))
    if not np.isfinite(rays).all() or (rays[:, 2] >= -1e-6).any():
        raise ValueError("Invalid wrist projection." if wrist else _DISAGREE)
    support = ((rays[:, :2] / -rays[:, 2:]) @ _NORMALS.T).max(axis=0)
    n, h = _NORMALS[support > 0], support[support > 0]
    # n·center + radius + h*top = n·camera_xy + h*camera_z.
    design = np.column_stack((n, np.ones(len(n)), h))
    if wrist:
        circle = np.linalg.lstsq(design[:, :3], h, rcond=None)[0]
        errors = abs(design[:, :3] @ circle - h)
        if circle[2] <= 0 or np.quantile(errors, .9) > .08 * circle[2]:
            raise ValueError("Wrist outline does not support an upright circular rim.")

    # Each supporting plane passes through the camera and is tangent to
    # the rim. Normalize its residual by the projected line's pixel scale.
    planes = np.column_stack((n, h))
    xy = (prior.x, prior.y) + prior.radius * n
    _, depth = camera.project(np.column_stack((xy, np.full(len(n), prior.top))))
    gradient = (planes @ camera.pose[:3, :2]) / [camera.fx, camera.fy]
    scale = depth * np.linalg.norm(gradient, axis=1)
    if not (scale > 0).all():
        raise ValueError(_DISAGREE)
    equations = np.column_stack((design, planes @ camera.position)) / scale[:, None]
    return equations, n, contour


def fit(prior, wrist, side, wrist_mask, side_mask, table_z):
    """Fit (x, y, radius, top) jointly. Use the prior only for scale and gating."""
    if wrist.position[2] <= prior.top:
        raise ValueError("Wrist camera must be above the rim.")
    near = _arc(wrist, wrist_mask, prior, wrist=True)
    far = _arc(side, side_mask, prior)
    rows = np.vstack((near[0], far[0]))
    a, b = rows[:, :4], rows[:, 4]
    # Downweight isolated segmentation errors beyond two image pixels.
    weight = np.ones(len(rows))
    for _ in range(5):
        result, _, _, singular = np.linalg.lstsq(a * weight[:, None], b * weight, rcond=None)
        weight = 1 / np.hypot(1, (a @ result - b) / 2)
    x, y, radius, top = map(float, result)
    # Nearly coincident views can trade height for radius at tiny pixel cost.
    if (singular[-1] < .01 * singular[0]
            or not table_z < top < min(wrist.position[2], side.position[2])
            or abs(top - prior.top) >= .6 * prior.radius
            or not .55 * prior.radius < radius < 1.55 * prior.radius
            or dist((x, y), (prior.x, prior.y)) > .8 * prior.radius):
        raise ValueError(_DISAGREE)

    # Check the actual contour too. Tangent lines alone could bridge gaps
    # across a missing arc or a concave, unrelated object.
    for camera, (_, n, contour) in ((wrist, near), (side, far)):
        arc = np.column_stack(((x, y) + radius * n, np.full(len(n), top)))
        uv, depth = camera.project(arc)
        distances = np.linalg.norm(uv[:, None] - contour, axis=2).min(axis=1)
        if (depth <= 0).any() or np.quantile(distances, .8) > 3:
            raise ValueError(_DISAGREE)
    return replace(prior, x=x, y=y, radius=radius, top=top)
