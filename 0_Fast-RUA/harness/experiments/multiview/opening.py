"""Offline aperture measurements from calibrated oblique views.

Fits a circular lip or a slot aligned with its rectangular support, and tests
for a lower, concentric boundary. A floor estimate describes a visible rim
at the bottom of a cavity. It does not certify that the interior is clear.
Coordinates are world metres. No object class or reference mesh is needed.
"""

import cv2
import numpy as np

from rua_harness.vision.placement_cloud import _enclosed


def _edges(camera, image, mask, top, center, rotation, half, rounded):
    """Backproject interior edges to the lip plane, including mask holes."""
    y, x = np.nonzero(mask)
    if len(x) < 80:
        return None
    rows, cols = slice(y.min(), y.max() + 1), slice(x.min(), x.max() + 1)
    mask = mask[rows, cols]
    holes = _enclosed(mask)
    kernel = np.ones((3, 3), np.uint8)
    inside = cv2.erode((mask | holes).astype(np.uint8), kernel, iterations=2,
                       borderType=cv2.BORDER_CONSTANT, borderValue=0)
    gray = cv2.cvtColor(image[rows, cols], cv2.COLOR_RGB2GRAY)
    edge = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), .6), 12, 25, L2gradient=True)
    edge |= cv2.morphologyEx(holes.astype(np.uint8), cv2.MORPH_GRADIENT, kernel)
    y, x = np.nonzero((edge != 0) & (inside != 0))
    xy = camera.on_plane(np.column_stack((x + cols.start, y + rows.start)), top)[:, :2]
    local = (xy - center) @ rotation
    room = half.min() - np.linalg.norm(local, axis=1) if rounded else (half - abs(local)).min(axis=1)
    local = local[room > .0016]
    if len(local) < 24:
        return None
    y, x = np.nonzero(holes)
    gap = camera.on_plane(np.column_stack((x + cols.start, y + rows.start)), top)[:, :2]
    return local, (gap - center) @ rotation


def _peak(values, limit, tol):
    """Find an edge offset with independent support in every view."""
    if limit < .004 or any(len(v) < 6 for v in values):
        return None
    bins = np.linspace(.003, limit, max(12, int(limit / (tol / 4))))
    scores = []
    for v in values:
        order = np.sort(v)
        scores.append(np.searchsorted(order, bins + tol) - np.searchsorted(order, bins - tol))
    score = np.min(scores, axis=0)
    if score.max() < 6:
        return None
    # Prefer a complete outer arc over an occasional sharp edge on the floor.
    offset = bins[np.flatnonzero(score >= .80 * score.max())[-1]]
    v = np.concatenate(values)
    for _ in range(3):
        offset = np.median(v[abs(v - offset) <= tol])
    return offset


def _fit_lip(edges, half, rounded, tol):
    if rounded:
        radius = _peak([np.linalg.norm(p, axis=1) for p in edges], half.min(), tol)
        if radius is None:
            return None
        points = np.vstack(edges)
        offset = np.zeros(2)
        for _ in range(5):
            delta = points - offset
            length = np.linalg.norm(delta, axis=1)
            close = (abs(length - radius) < tol) & (length > 1e-6)
            if close.sum() < 16:
                return None
            normal = delta[close] / length[close, None]
            jac = np.column_stack((normal, np.ones(len(normal))))
            step = np.linalg.lstsq(jac, length[close] - radius, rcond=None)[0]
            offset += step[:2]
            radius += step[2]
        sizes = np.repeat(radius, 2)
    else:
        bounds = []
        for i in (0, 1):
            for sign in (-1, 1):
                coord = [sign * p[:, i] for p in edges]
                v = _peak(coord, half[i], tol)
                if v is None:
                    return None
                bounds.append(sign * v)
        lower, upper = np.asarray(bounds).reshape(2, 2).T
        offset = (lower + upper) / 2
        sizes = (upper - lower) / 2
    if min(sizes) <= 3 * tol or np.any(abs(offset) + sizes > half - .0008):
        return None
    residuals = []
    for xy in edges:
        p = xy - offset
        if rounded:
            err = abs(np.linalg.norm(p, axis=1) - sizes[0])
            close = p[err < tol]
            sectors = np.histogram(np.arctan2(close[:, 1], close[:, 0]), 20, (-np.pi, np.pi))[0]
            if np.count_nonzero(sectors) < 14:
                return None
        else:
            err = abs((abs(p) - sizes).max(axis=1))
            for i in (0, 1):
                for sign in (-1, 1):
                    near = abs(p[:, i] - sign * sizes[i]) < tol
                    bins = np.histogram(p[near, 1-i] / sizes[1-i], 8, (-1, 1))[0]
                    if np.count_nonzero(bins) < 5:
                        return None
        residuals.extend(err[err < tol])
    return offset, sizes, float(np.percentile(residuals, 90))


def _lower_boundaries(views, half, rounded, top, table, tol):
    """Sweep parallel planes, fitting the same boundary to both images.

    Along a pixel ray, local XY is affine in the drop below the lip. The
    actual floor edge should agree in each view at ONE depth, not at the
    table, the lip, or over a wide range of heights. Round cavities may taper.
    """
    drops = np.arange(0., top - table + .001, .0005)
    radii = []
    for p, camera_xy, camera_height in views:
        inset = half[0] - np.linalg.norm(p, axis=1) if rounded else (half - abs(p)).min(axis=1)
        p = p[inset > 2 * tol]
        if len(p) < 12:
            return None
        # Keep the plane sweep bounded even on densely textured surfaces.
        p = p[::max(1, (len(p) + 1023) // 1024)]
        projected = p + drops[:, None, None] * (p - camera_xy) / camera_height
        if rounded:
            radii.append(np.linalg.norm(projected, axis=2))
        else:
            radii.append((abs(projected) - half).max(axis=2))
    if rounded:
        radius = np.median(np.hstack(radii), axis=1).clip(.25 * half[0], half[0])
    else:
        radius = np.zeros(len(drops))
    err = [abs(r - radius[:, None]) for r in radii]
    cost = np.maximum.reduce([np.minimum(e, 3 * tol).mean(axis=1) for e in err])
    best = int(np.argmin(cost))
    if drops[best] < .004 or top - drops[best] <= table + .0015 or cost[best] > tol:
        return None
    # A texture edge at the upper surface or on the table cannot identify a floor.
    if min(cost[0], cost[-1]) < cost[best] + .25 * tol:
        return None
    if np.ptp(drops[cost <= cost[best] + .1 * tol]) > .006:
        return None
    return float(top - drops[best])


def _relief(points, center, rotation, half, rounded, top):
    """Use local depth contrast rather than treating a DA3 scale error as a hole."""
    if not points.size:
        return None
    local = (points[:, :2] - center) @ rotation
    scale = np.linalg.norm(local, axis=1) / half[0] if rounded else np.max(abs(local) / half, axis=1)
    rim = points[(scale >= 1.02) & (scale <= 1.2), 2]
    core = points[scale < .55, 2]
    if len(core) < 16 or len(rim) < 16:
        return None
    return float(min(top, np.percentile(rim, 80)) - np.median(core))


def refine_opening(cameras, images, masks, clouds, outer, table_z):
    """Estimate an aperture from distinct oblique views of a stationary object.

    The supplied external outline defines a working frame, not an aperture.
    A common inner border alone might be mere paint. Require an enclosed gap,
    a second lower boundary or independent depth relief in both views.
    """
    if not len(cameras) == len(images) == len(masks) == len(clouds):
        raise ValueError("Mismatched opening inputs")
    if len(cameras) < 2 or outer is None:
        return None
    clouds = [np.asarray(p, float) for p in clouds]
    if any(p.size and (p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all()) for p in clouds):
        raise ValueError("Opening clouds must contain finite world XYZ")
    top = float(outer["top_z"])
    center = np.asarray(outer["center_xy"], float)
    half = np.asarray(outer["size_xy"], float) / 2
    if (center.shape != (2,) or half.shape != (2,) or not np.isfinite([*center, *half, top, table_z]).all()
            or top - table_z <= .003 or min(half) < .006):
        return None
    yaw = outer.get("yaw_deg")
    if yaw is not None and not np.isfinite(yaw):
        return None
    rounded = outer.get("kind") == "round" or yaw is None
    angle = 0. if rounded else np.deg2rad(yaw)
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[c, -s], [s, c]])
    edges, gaps, directions, pixels = [], [], [], []
    for camera, image, mask in zip(cameras, images, masks):
        shape = (camera.height, camera.width)
        if mask.shape != shape or image.shape != (*shape, 3) or image.dtype != np.uint8 or mask.dtype != bool:
            raise ValueError("Expected registered RGB and boolean masks")
        ray = camera.position - [*center, top]
        if not np.isfinite(ray).all() or ray[2] <= 0:
            return None
        directions.append(ray / np.linalg.norm(ray))
        pixels.append(np.linalg.norm(ray) / min(camera.fx, camera.fy))
        result = _edges(camera, image, mask, top, center, rotation, half, rounded)
        if result is None:
            return None
        edges.append(result[0])
        gaps.append(result[1])
    if np.min(np.array(directions) @ np.array(directions).T) > np.cos(np.deg2rad(15)):
        return None
    tol = max(.0013, 2.3 * max(pixels))
    lip = _fit_lip(edges, half, rounded, tol)
    if lip is None:
        return None
    offset, size, residual = lip
    center = center + rotation @ offset
    hole = [np.count_nonzero((abs(gap - offset) < .85 * size).all(axis=1)) >= 16 for gap in gaps]
    if any(hole) and not all(hole):
        return None
    depth = [_relief(p, center, rotation, size, rounded, top) for p in clouds]
    floor = None
    if not all(hole):
        views = [(p - offset, (cam.position[:2] - center) @ rotation, cam.position[2] - top)
                 for cam, p in zip(cameras, edges)]
        floor = _lower_boundaries(views, size, rounded, top, table_z, tol)
        if floor is None and not all(z is not None and z > .004 for z in depth):
            return None
    return dict(kind="round" if rounded else "rect", center_xy=center.tolist(), size_xy=(2 * size).tolist(),
                yaw_deg=None if rounded else float(yaw), floor_z=floor, through=all(hole),
                residual_px=float(residual / np.mean(pixels)), depth_relief_m=depth)
