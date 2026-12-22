"""Current RGB placement evidence. Coordinates are world metres.

Yaw is the long axis measured counterclockwise from +X towards +Y modulo
180 degrees, independent of the hand. A hole without a measured floor can
guide another observation but never authorizes a descent.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..robot.results import Thing
from .cloud import GraspScene


@dataclass(frozen=True)
class Opening:
    center_xy: tuple[float, float]
    size_xy: tuple[float, float]  # inscribed length and width, before measurement uncertainty
    yaw_deg: float
    floor_z: float | None
    max_descent_m: float
    round: bool


@dataclass(frozen=True)
class PlacementCloud:
    xyz_m: np.ndarray
    background_m: np.ndarray
    center_xy: tuple[float, float]
    top_z: float
    yaw_deg: float | None
    uncertainty_m: float
    opening: Opening | None


def _points(points, minimum):
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < minimum or not np.isfinite(pts).all():
        raise ValueError("Need finite segmented world XYZ points")
    return pts


def _rectangle(xy):
    center, (a, b), angle = cv2.minAreaRect(np.ascontiguousarray(xy, np.float32))
    if a < b:
        a, b, angle = b, a, angle + 90.
    return center, np.array([a, b]), (angle + 90.) % 180. - 90.


def _local(xy, center, yaw):
    c, s = np.cos(np.deg2rad(yaw)), np.sin(np.deg2rad(yaw))
    return (xy - center) @ np.array([[c, -s], [s, c]])


def _enclosed(filled):
    # Pad so every unbounded gap touches one and the same exterior region.
    image = np.pad(filled.astype(np.uint8), 1)
    cv2.floodFill(image, None, (0, 0), 1, flags=8)
    return image[1:-1, 1:-1] == 0


def _opening(points, top, error, background, table_z, through_xy):
    """Find a unique enclosed gap in the observed lip, then look *below* it.

    Dilation absorbs single-pixel sampling gaps and shrinks the free region.
    An absent return alone could be missing depth on a solid surface.
    """
    xy, z = points[:, :2], points[:, 2]
    cell = max(.001, error / 2, np.ptp(xy, axis=0).max() / 256)
    origin = xy.min(axis=0) - 3 * cell

    def index(coords):
        return np.rint((coords - origin) / cell).astype(int)

    ij = index(xy)
    occupied = np.zeros(tuple(ij.max(axis=0)[::-1] + 4), np.uint8)
    x, y = ij[z >= top - 2 * error].T
    occupied[y, x] = 1
    kernel = np.ones((3, 3), np.uint8)
    holes = _enclosed(cv2.dilate(occupied, kernel))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(holes.astype(np.uint8))
    candidates = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= 25]
    if len(candidates) != 1:
        return None
    gap = labels == candidates[0]
    grid = np.indices(gap.shape)[::-1].reshape(2, -1).T
    center, size, yaw = _rectangle(grid[gap.ravel()])
    if min(size) < 5:
        return None
    # Inscribe the estimate into the observed gap. The bounding rectangle
    # alone can include a tab, a divider, or the corners of a round hole.
    fill = gap.sum() / np.prod(size + 1)
    circular = bool(size[1] >= .9 * size[0] and fill < .89)
    if circular:
        size[:] = min(size)
        yaw = 0.
    center = origin + cell * np.asarray(center)
    half = size * cell / 2

    def extent(coords, radii):
        local = _local(coords, center, yaw) / radii
        return np.linalg.norm(local, axis=1) if circular else np.abs(local).max(axis=1)

    scale = extent(origin + cell * grid[~gap.ravel()], half).min()
    half = half * min(scale, 1.) - cell
    if scale < .8 or min(half) <= max(2 * error, 2 * cell):
        return None
    interior = extent(xy, half) <= 1
    low = interior & (z < top - 2 * error)
    # A positive view through an enclosed mask hole can establish an opening,
    # but a background object or the table beyond is never the target floor.
    visible_hole = through_xy is not None and np.count_nonzero(extent(through_xy, half) <= 1) >= 16
    if low.sum() < 16 and not visible_hole:
        return None
    floor, descent = None, 0.
    if low.sum() >= 16:
        heights = z[interior]
        measured = float(np.median(heights))
        coverage = np.zeros_like(occupied)
        x, y = ij[low].T
        coverage[y, x] = 1
        inside = extent(origin + cell * grid, half) <= 1
        covered = cv2.dilate(coverage, kernel).ravel()[inside]
        blocked = ((background[:, 2] >= measured - error)
                   & (extent(background[:, :2], half + error) <= 1))
        if (len(covered) and covered.all() and not blocked.any()
                and (table_z is None or heights.min() > table_z + error)
                and np.max(np.abs(heights - measured)) <= error):
            floor = measured
            descent = max(0., float(top - heights.max() - 2 * error))
    return Opening(tuple(map(float, center)), tuple(map(float, 2 * half)), yaw, floor, descent, circular)


def analyze_cloud(xyz_m, *, uncertainty_m, background_m=None, table_z=None, through_xy_m=None) -> PlacementCloud:
    """Analyze an already segmented object. Background is cropped for local checks.

    Optional through_xy_m are rays through an enclosed mask hole intersected
    with the top plane, with observed depth behind that plane. Never mix
    them, the local background, or a fitted solid into the object points.
    """
    points = _points(xyz_m, 100)
    if (not np.isfinite(uncertainty_m) or uncertainty_m < 0
            or (table_z is not None and not np.isfinite(table_z))):
        raise ValueError("Invalid cloud measurement uncertainty or support height")
    error = max(.001, float(uncertainty_m))
    center, size, yaw = _rectangle(points[:, :2])
    top = float(np.percentile(points[:, 2], 98))
    if min(size) <= 2 * error or (table_z is not None and top <= table_z + error):
        raise ValueError("Insufficiently resolved object footprint or height")
    if size[0] - size[1] <= max(2 * error, .05 * size[0]):
        yaw = None
    background = np.empty((0, 3))
    if background_m is not None:
        bg = _points(background_m, 0)
        lower, upper = points.min(axis=0), points.max(axis=0)
        # Keep the full column above the aperture for a vertical approach.
        upper[2] = np.inf
        if table_z is not None:
            lower[2] = table_z
        background = bg[((bg >= lower - size[0]) & (bg <= upper + size[0])).all(axis=1)]
    if through_xy_m is not None:
        through_xy_m = np.asarray(through_xy_m, float)
        if through_xy_m.ndim != 2 or through_xy_m.shape[1] != 2 or not np.isfinite(through_xy_m).all():
            raise ValueError("Invalid projected mask hole")
    opening = _opening(points, top, error, background, table_z, through_xy_m)
    return PlacementCloud(points, background, center, top, yaw, error, opening)


def _observation(host, thing, cam):
    if (not isinstance(thing, Thing) or not thing.found or thing.warning
            or (thing.seq, thing.step) != (host.snap.seq, host.snap.step)
            or thing.center_xyz is None or thing.size is None or min(thing.size) <= 0
            or thing.top is None or thing.err_mm is None or thing.err_mm < 0
            or not np.isfinite([*thing.center, *thing.size, thing.top, thing.err_mm, host.rig.table_z]).all()):
        raise ValueError("Need a reliable current measurement before requesting RGB depth")
    views = [name for name in thing.views if name in thing.masks and name in ("head", "left_wrist", "right_wrist")]
    if cam is None and views:
        cam = max(views, key=lambda name: (name != "head", thing.masks[name].area))
    if cam not in views:
        raise ValueError("No registered target outline for the requested camera")
    mask = thing.masks[cam]
    known, view = host.scene.mask_and_view(mask)
    # Scene.mask_and_view also accepts edited pixel arrays from a caller.
    # Placement must use the original registered segmentation.
    registry = getattr(host.scene, "masks", None)
    if registry is not None and (mask.id not in registry or
                                 not np.array_equal(registry[mask.id][0].pixels, known.pixels)):
        raise ValueError("Placement requires the original registered outline")
    shape = view.camera.height, view.camera.width
    if (not (mask.cam == known.cam == view.cam == view.camera.name == cam)
            or not (mask.seq == known.seq == view.seq == thing.seq)
            or not (mask.frame_id == known.frame_id == thing.frame_ids.get(cam, mask.frame_id))
            or known.id != mask.id or not 0 <= known.robot_share <= .25
            or known.pixels.shape != shape or known.pixels.dtype != bool
            or view.robot.shape != shape or view.robot.dtype != bool
            or not np.array_equal(mask.pixels, known.pixels) or not known.pixels.any()
            or view.robot[known.pixels].mean() > .25):
        raise ValueError("Stale, mismatched or occluded RGB outline")
    return known, view


def _registered(scene, mask, view):
    """Recheck a supplied scene before sharing a grasp inference with placement."""
    cloud, camera = scene.target, view.camera
    points = _points(cloud.xyz_m, 100)
    background = _points(scene.background, 1)
    target = mask.pixels & ~view.robot
    uv, depth = camera.project(points)
    pixels = np.rint(uv).astype(int)
    if (not np.array_equal(pixels, cloud.uv) or np.any(depth <= 0)
            or np.any(pixels < 0) or np.any(pixels >= [camera.width, camera.height])
            or not target[pixels[:, 1], pixels[:, 0]].all()
            or len(np.unique(pixels[:, 1] * camera.width + pixels[:, 0])) < .6 * target.sum()):
        raise ValueError("Depth does not match the selected outline and camera")
    uv, depth_bg = camera.project(background)
    x, y = np.rint(uv).astype(int).T
    if (np.any(depth_bg <= 0) or np.any((x < 0) | (x >= camera.width) | (y < 0) | (y >= camera.height))
            or (mask.pixels | view.robot)[y, x].any()):
        raise ValueError("Unregistered background or robot overlap")
    return points, background, depth, x, y


def placement_cloud(host, thing: Thing, *, cam=None, scene: GraspScene | None = None) -> PlacementCloud:
    """Reconstruct one selected Thing using its current outline and registered RGB.

    Pass scene only for a grasp scene built from this exact mask in this
    observation. A fresh measurement and a registered view are still required.
    """
    from ..xpl.rim_vision import rgb_scene

    mask, view = _observation(host, thing, cam)
    if scene is None:
        scene = rgb_scene(host, mask)
    if (thing.seq, thing.step) != (host.snap.seq, host.snap.step):
        raise ValueError("Observation changed while estimating depth")
    data = scene.target
    p90 = data.plane_p90_abs_m
    if (not np.isfinite(data.scale) or data.scale <= 0 or min(data.fit_pixels, data.check_pixels) < 128
            or not 0 <= data.plane_median_abs_m <= p90 < np.inf):
        raise ValueError("Unverified support scale")
    points, background, depth, x, y = _registered(scene, mask, view)
    # Add independent silhouette uncertainty, held-out scale residual and
    # pixel footprint. Scale residuals alone do not bound DA3 object error.
    pixel = np.percentile(depth, 90) / min(view.camera.fx, view.camera.fy)
    error = float(thing.err_mm / 1000 + p90 + pixel)
    length, width, height = thing.size
    if error >= min(length, width, height) / 2:
        raise ValueError("RGB depth too uncertain for the selected object")
    if thing.round or thing.grip_yaw is None:
        radius = (max(length, width) if thing.round else np.hypot(length, width)) / 2
        near = np.linalg.norm(points[:, :2] - thing.center[:2], axis=1) <= radius + error
    else:
        local = _local(points[:, :2], thing.center[:2], thing.grip_yaw + 90)
        near = (np.abs(local) <= np.array([length, width]) / 2 + error).all(axis=1)
    table = host.rig.table_z
    if (near & (points[:, 2] > thing.top + 2 * error)).any():
        raise ValueError("Unexpected surface above the measured object")
    near &= points[:, 2] > max(table, thing.top - height) + data.plane_median_abs_m
    if near.mean() < .7:
        raise ValueError("RGB cloud disagrees with the measured object")
    points = points[near]
    top = float(np.percentile(points[:, 2], 98))
    mismatch = abs(top - thing.top)
    if mismatch > 2 * error:
        raise ValueError("RGB top disagrees with the current measurement")
    error = max(error, mismatch + thing.err_mm / 1000)
    if error >= min(length, width, height) / 2:
        raise ValueError("Object height disagreement leaves too much uncertainty")
    through = _enclosed(mask.pixels)[y, x] & (background[:, 2] < top - 2 * error)
    through_xy = view.camera.on_plane(np.column_stack((x[through], y[through])), top)[:, :2]
    return analyze_cloud(points, uncertainty_m=error, background_m=background, table_z=table,
                         through_xy_m=through_xy)
