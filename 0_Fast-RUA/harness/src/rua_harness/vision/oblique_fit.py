"""Outer geometry of a stationary object resting on a calibrated plane.

Each direction in an image gives a tangent plane through that camera's
optical centre. In the world frame the allowed half-space is n·(p-o) <= 0.
For a specified horizontal axis the support of a box or horizontal cylinder
is linear in its half-sizes. An upright round rim can also be fitted when
the lower body flares. Internal gaps are deliberately ignored here.
"""
from __future__ import annotations

from dataclasses import replace
from itertools import combinations
from math import atan2, degrees, dist, hypot
from typing import TYPE_CHECKING

import cv2
import numpy as np

from .cameras import Camera, triangulate
from .hull import Shape, TOP_OUTWARD_PX

if TYPE_CHECKING:
    from ..robot.results import Mask
    from .scene import View


_ANGLES = np.arange(128) * (np.pi / 64)
_DIRECTIONS = np.stack((np.cos(_ANGLES), np.sin(_ANGLES)), axis=1)


def _centre(cameras, masks, table_z):
    """A rough point for pixel-scale normalization and a parallax check."""
    if len(cameras) < 2 or len(cameras) != len(masks) or not np.isfinite(table_z):
        raise ValueError("Need corresponding views and a known support")
    rays = []
    for cam, mask in zip(cameras, masks):
        if (not isinstance(mask, np.ndarray) or mask.dtype != bool or mask.shape != (cam.height, cam.width)
                or np.shape(cam.pose) != (4, 4) or not np.isfinite(cam.pose).all()
                or not np.allclose(cam.pose[:3, :3].T @ cam.pose[:3, :3], np.eye(3), atol=1e-5)
                or np.linalg.det(cam.pose[:3, :3]) <= 0
                or not np.isfinite([cam.fx, cam.fy, cam.cx, cam.cy]).all()
                or min(cam.fx, cam.fy) <= 0 or cam.position[2] <= table_z):
            raise ValueError("Invalid camera or outline")
        if any(np.linalg.norm(cam.position - origin) < .001 for origin, _ in rays):
            raise ValueError("Repeated optical centre")
        y, x = np.nonzero(mask)
        if len(x) < 50:
            raise ValueError("Insufficient visible area")
        rays.append(cam.ray([x.mean(), y.mean()]))
    point, gap, separation = max(
        (triangulate(*a, *b) for a, b in combinations(rays, 2)),
        key=lambda row: min(row[2], 180 - row[2]),
    )
    if not 12 <= separation <= 168 or gap > .06:
        raise ValueError("Insufficient parallax or inconsistent object identity")
    return point


def _planes(cameras, masks, table_z, point):
    blocks = []
    for cam, mask in zip(cameras, masks):
        edges, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        contour = max(edges, key=cv2.contourArea)[:, 0, :]
        if (len(contour) < 24 or (contour <= 0).any()
                or (contour >= [cam.width - 1, cam.height - 1]).any()):
            raise ValueError("Incomplete silhouette")
        hull = cv2.convexHull(contour)[:, 0, :]
        if (cam.rays(hull)[:, 2] >= -1e-6).any():
            raise ValueError("Invalid viewing direction")
        if cv2.contourArea(contour) < .7 * max(mask.sum(), cv2.contourArea(hull)):
            raise ValueError("Disconnected silhouettes")
        support = ((_DIRECTIONS @ (hull - [cam.cx, cam.cy]).T).max(axis=1)
                   + TOP_OUTWARD_PX)
        normal = np.column_stack((_DIRECTIONS * [cam.fx, -cam.fy], support)) @ cam.pose[:3, :3].T
        depth = (point - cam.position) @ cam.axis
        if depth < .02:
            raise ValueError("Invalid viewing direction")
        normal /= depth
        # Use the table as the vertical datum. Residuals are in approximate
        # pixels, so a wide-field image does not outweigh a close observation.
        blocks.append(np.column_stack((normal, normal @ (cam.position - [0., 0., table_z]))))
    return np.vstack(blocks)


def _solve(a, b, steps=5):
    """Refine a linear support model with Cauchy weights for occluded edges."""
    if len(b) < a.shape[1]:
        raise ValueError("Insufficient tangent constraints")
    w = np.ones(len(b))
    for _ in range(steps):
        result, _, _, sv = np.linalg.lstsq(a * w[:, None], b * w, rcond=None)
        w = 1 / np.hypot(1., (a @ result - b) / 1.5)
    if sv[-1] < .006 * sv[0]:
        raise ValueError("Poorly conditioned silhouette fit")
    return result


def _loss(err):
    return float(np.log1p((err / 1.5)**2).mean())


def _round(planes):
    nx, ny, nz, b = planes.T
    rho = np.hypot(nx, ny)
    a = np.column_stack((nx, ny, rho, nz))
    # The upper arc is independent of any taper below the rim. On lower
    # tangents, support is the larger of the top and bottom disc supports.
    choose = nz >= 0
    initial = _solve(a[choose], b[choose])
    r, h = initial[2:]
    near = (nz < 0) & (rho > 0)
    if not near.any() or r <= 0 or h <= 0 or rho.min() < 1e-8:
        raise ValueError("Missing round footprint")
    effective = (b[near] - a[near, :2] @ initial[:2]) / rho[near]
    lower = np.clip(np.percentile(effective, 25), 0, r)
    for _ in range(3):
        choose = (r - lower) * rho + nz * h >= 0
        if (~choose).sum() < 8:
            break
        # Estimate the bottom independently. If hidden, only the top is used.
        q = _solve(a[choose], b[choose])
        r, h = q[2:]
        effective = (b[~choose] - a[~choose, :2] @ q[:2]) / rho[~choose]
        lower = np.clip(np.median(effective), 0, r)
        initial = q
    if lower >= r * .98:
        # A vertical-sided cylinder constrains both its footprint and rim.
        a[:, 3] = np.maximum(0., nz)
        initial = _solve(a, b)
        r, h = initial[2:]
        lower = r
    err = a[:, :2] @ initial[:2] + np.maximum(r * rho + h * nz, lower * rho) - b
    return err, initial[:2], 2 * r, 2 * r, h, None, lower


def _oriented(planes, rod):
    nx, ny, nz, b = planes.T
    z = np.maximum(nz, 0.)

    def trial(yaw, steps):
        c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
        long, cross = np.abs(c * nx + s * ny), np.abs(c * ny - s * nx)
        if rod:
            # Radius moves the axis above the table by that same radius.
            a = np.column_stack((nx, ny, long, np.hypot(cross, nz) + nz))
        else:
            a = np.column_stack((nx, ny, long, cross, z))
        q = _solve(a, b, steps)
        err = a @ q - b
        return _loss(err), yaw, q, err

    # A rectangle repeats every 90 degrees, a horizontal cylinder every 180.
    # A coarse-to-fine search avoids relying on a possibly foreshortened axis.
    angles = np.arange(0., 180. if rod else 90., 6.)
    for step, iterations in ((1., 2), (.2, 4), (.04, 5), (0., 6)):
        _, yaw, q, err = min((trial(angle, iterations) for angle in angles), key=lambda t: t[0])
        angles = yaw + step * np.arange(-5, 6)
    length, width = 2 * q[2:4]
    height = width if rod else q[4]
    if length < width:
        if rod:
            raise ValueError("Horizontal cylinder lacks a dominant axis")
        length, width = width, length
        yaw += 90.
    return err, q[:2], length, width, height, (yaw + 90.) % 180. - 90., None


def fit_contours(cameras, masks, table_z):
    """Fit a simple outer envelope. Distances in metres, long axis modulo 180°.

    Accept contemporaneous calibrated views of one object. The fit has no
    RGB, object label or dimension prior. Its residual is not an uncertainty
    bound and says nothing about free space behind or inside the silhouette.
    """
    estimate, _ = _fit(cameras, masks, table_z)
    return estimate


def _fit(cameras, masks, table_z, *, require_base=False):
    """Keep the fitted lower radius for reprojection of flared bodies."""
    point = _centre(cameras, masks, table_z)
    planes = _planes(cameras, masks, table_z, point)
    options = []
    for kind in ("round", "rect", "rod"):
        try:
            err, center, length, width, height, yaw, lower = (
                _round(planes) if kind == "round" else _oriented(planes, kind == "rod"))
        except ValueError:
            continue
        if (min(width, height) <= .001 or min(c.position[2] for c in cameras) <= table_z + height
                or not np.isfinite([*center, length, width, height]).all()):
            continue
        per_view = np.abs(err.reshape(len(cameras), -1))
        if np.max(np.median(per_view, axis=1)) > 3 or np.mean(per_view <= 2.) < .75:
            continue
        options.append((_loss(err), dict(
            kind=kind, center_xy=list(map(float, center)), top_z=float(table_z + height),
            size_xy=[float(length), float(width)], yaw_deg=None if yaw is None else float(yaw),
            residual_px=float(np.quantile(per_view, .9)),
        ), lower))
    if not options:
        raise ValueError("No coherent outer shape across the selected views")
    _, best, lower = min(options, key=lambda row: row[0])
    if require_base and lower is not None:
        # A rim alone is compatible with a vessel elevated above the table.
        # Require the base to extend the silhouette visibly beyond the rim.
        nx, ny, nz, _ = planes.T
        excess = (lower - best["size_xy"][0] / 2) * np.hypot(nx, ny) - (best["top_z"] - table_z) * nz
        if np.count_nonzero(excess > 1.) < 8:
            raise ValueError("Unobserved lower body")
    return best, lower


def _oblique(head: Camera, wrist: Camera, shape: Shape) -> bool:
    """Use the same angular limits as the inspection planner, including off-axis targets."""
    target = np.array([*shape.center[:2], shape.top])
    ray, other = target - wrist.position, target - head.position
    separation = degrees(atan2(np.linalg.norm(np.cross(ray, other)), ray @ other))

    def tilt(direction):
        return degrees(atan2(hypot(*direction[:2]), -direction[2]))

    return (25 <= tilt(wrist.axis) <= 50 and 25 <= tilt(ray) <= 50
            and hypot(*ray[:2]) >= shape.size[0] / 2 + .015 and 18 <= separation <= 150)


def _chroma(view: View, mask: Mask) -> np.ndarray:
    """Reject stale, clipped or obstructed masks. Colour is only an identity veto."""
    camera, pixels = view.camera, mask.pixels
    if (mask.seq != view.seq or mask.cam != view.cam or view.cam != camera.name
            or mask.robot_share != 0 or not isinstance(pixels, np.ndarray) or pixels.dtype != bool
            or pixels.shape != (camera.height, camera.width) or view.image.shape != (*pixels.shape, 3)
            or mask.area < 50 or mask.area != np.count_nonzero(pixels)):
        raise ValueError("Unusable mask")
    margin = cv2.dilate(pixels.astype(np.uint8), np.ones((5, 5), np.uint8))
    if (margin[[0, -1]].any() or margin[:, [0, -1]].any() or np.any(margin & view.blind)
            or cv2.connectedComponents(pixels.astype(np.uint8))[0] != 2):
        raise ValueError("Occluded silhouette")
    median = np.median(view.image[pixels], axis=0)
    return median / max(1., median.sum())


def _boundary(fit, lower, table_z):
    """Vertices on the two end faces of the fitted envelope, for forward projection."""
    length, width = fit["size_xy"]
    top = fit["top_z"]
    if fit["kind"] == "round":
        return np.vstack([np.column_stack((fit["center_xy"] + r * _DIRECTIONS, np.full(len(_DIRECTIONS), z)))
                          for r, z in ((width / 2, top), (lower, table_z))])

    angle = np.radians(fit["yaw_deg"])
    along = np.array([np.cos(angle), np.sin(angle)])
    cross = np.array([-along[1], along[0]])
    section = _DIRECTIONS if fit["kind"] == "rod" else np.array([[-1, -1], [-1, 1], [1, 1], [1, -1]])
    sides = section[:, :1] * cross * width / 2
    z = table_z + (section[:, 1] + 1) * (top - table_z) / 2
    return np.vstack([np.column_stack((fit["center_xy"] + x * along + sides, z))
                      for x in (-length / 2, length / 2)])


def _reprojects(camera: Camera, points, pixels) -> bool:
    # Tangents ignore holes, occlusions and non-convex gaps. Check the actual
    # pixels as well, allowing for rasterization on the lower-resolution view.
    xy, depth = camera.project(points)
    if ((depth <= .02).any() or (xy < 1).any() or (xy >= [camera.width - 1, camera.height - 1]).any()):
        return False
    # Render a small crop at subpixel resolution, then sample the pixel centres.
    # Rounding vertices before filling can thicken a thin object by a whole pixel.
    x, y = np.floor(xy.min(axis=0)).astype(int)
    w, h = np.ceil(xy.max(axis=0)).astype(int) + 1 - [x, y]
    sub = 4
    projected = np.zeros((sub * h, sub * w), dtype=np.uint8)
    vertices = np.rint((xy - [x, y]) * sub).astype(np.int32)
    cv2.fillConvexPoly(projected, cv2.convexHull(vertices), 1)
    predicted = projected[::sub, ::sub]
    overlap = np.count_nonzero(predicted & pixels[y:y + h, x:x + w])
    union = np.count_nonzero(predicted) + np.count_nonzero(pixels) - overlap
    return overlap / union >= (.85 if camera.name == "head" else .90)


def refine_tabletop(head: View, wrist: View, head_mask: Mask, wrist_mask: Mask,
                    shape: Shape, table_z: float) -> Shape | None:
    """Refine a stationary tabletop object's outer dimensions from a synchronized pair.

    The caller must rule out held, moved and stacked objects using scene history.
    Silhouettes alone cannot establish that a hidden base touches the table.
    Return None on disagreement. Keep the original uncertainty, classification
    and visual-hull evidence. This does not measure openings or inner depth.
    """
    if (head.cam != "head" or wrist.cam not in ("left_wrist", "right_wrist") or head.seq != wrist.seq
            or len(shape.views) != 2 or set(shape.views) != {head.cam, wrist.cam}
            or not shape.ok or shape.single or shape.guessed or shape.kind not in ("stands", "hangs")
            or shape.size is None or shape.top is None or shape.bottom is None or table_z is None
            or (shape.yaw is not None and not np.isfinite(shape.yaw))
            or not np.isfinite([table_z, *shape.center, *shape.size, shape.bottom, shape.top]).all()
            or min(shape.size) <= 0 or shape.top <= table_z or abs(shape.bottom - table_z) > .002
            or any(not scores.get(cam, 0.) >= .80 for cam in shape.views
                   for scores in (shape.explained, shape.judged, shape.confirmed))):
        return None

    cameras = (head.camera, wrist.camera)
    masks = (head_mask.pixels, wrist_mask.pixels)
    try:
        if not np.linalg.norm(_chroma(head, head_mask) - _chroma(wrist, wrist_mask)) < .15:
            return None
        if not _oblique(*cameras, shape):
            return None
        fit, lower = _fit(cameras, masks, table_z, require_base=True)
    except (ValueError, np.linalg.LinAlgError, cv2.error):
        return None

    xy, top, size = fit["center_xy"], fit["top_z"], fit["size_xy"]
    if (fit["residual_px"] > 1.5 or (fit["kind"] == "round") != shape.round
            or dist(xy, shape.center[:2]) > .008 or abs(top - shape.top) > .012
            or any(abs(a - b) > min(.012, .25 * b) for a, b in zip(size, shape.size[:2]))):
        return None
    yaw = shape.yaw if shape.round else fit["yaw_deg"]
    if not shape.round and (shape.yaw is None or abs((yaw - shape.yaw + 90) % 180 - 90) > 15):
        return None
    points = _boundary(fit, lower, table_z)
    if not all(_reprojects(c, points, m) for c, m in zip(cameras, masks)):
        return None
    return replace(shape, top=top, bottom=table_z, center=(*xy, (table_z + top) / 2),
                   size=(*size, top - table_z), yaw=yaw)
