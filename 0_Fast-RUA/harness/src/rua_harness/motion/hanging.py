"""Check a proposed world displacement for threading a visible loop onto a peg.

The only supported entry is a straight 50 mm feed to the supplied pose,
without a release offset. Missing depth cannot certify free space, stability
after release, hand clearance, or the preceding transport motion.
"""
from __future__ import annotations

from numbers import Real

import cv2
import numpy as np

from ..geometry import apply
from .ik import POS_TOL
from .placement import _points, _rigid


INSERTION_M = .05
_CELL = .001
_MAX_CELLS = 2048
_MAX_SLOPE = np.sin(np.deg2rad(12.))


def _shafts(points, error):
    """Local PCA on observed slender segments. A rack can have several branches."""
    # Voxelize *only* the fit, retaining the full clouds for interference tests.
    _, idx = np.unique(np.rint(points / (2 * _CELL)), axis=0, return_index=True)
    sample = points[idx]
    seeds = sample[np.linspace(0, len(sample) - 1, min(len(sample), 128), dtype=int)]
    fits = []
    for seed in seeds:
        delta = sample - seed
        local = sample[np.einsum("ij,ij->i", delta, delta) <= (.6 * INSERTION_M) ** 2]
        if len(local) < 24:
            continue
        center = local.mean(axis=0)
        cov = (local - center).T @ (local - center) / len(local)
        values, vectors = np.linalg.eigh(cov)
        axis = vectors[:, -1]
        if (abs(axis[2]) > _MAX_SLOPE or values[0] < max(_CELL**2, .1 * values[1])
                or values[2] < 6 * values[1]):
            continue  # a plane, a line, or a branching junction
        frame = vectors[:, ::-1]
        coords = (local - center) @ frame
        cross = coords[:, 1:]
        mid = (cross.max(axis=0) + cross.min(axis=0)) / 2
        radius = np.linalg.norm(cross - mid, axis=1).max()
        length = np.ptp(coords[:, 0])
        if radius <= error or length < max(5 * radius, INSERTION_M / 2):
            continue
        origin = center + frame[:, 1:] @ mid
        # Prefer the longest slender patch. Close to the root, points from
        # the support can distort a short fit and enlarge the shaft radius.
        fits.append((radius / length, origin, frame, radius))

    seen = []
    for _, origin, frame, radius in sorted(fits, key=lambda fit: fit[0]):
        if any(abs(frame[:, 0] @ axis) > .998 and
               np.linalg.norm((origin - point) @ frame[:, 1:]) < radius / 2 for point, axis in seen):
            continue
        seen.append((origin, frame[:, 0]))
        yield origin, frame, radius


def _directed_peg(target, radius, margin):
    """Resolve sign using a connected support on exactly one end, never a centroid."""
    depth = target[:, 0]
    radial = np.linalg.norm(target[:, 1:], axis=1)
    shaft = np.sort(depth[radial <= radius + _CELL])
    # Follow only the continuous segment through this fit. A gap or occlusion
    # cannot extend the inferred tip farther through the object.
    runs = np.split(shaft, np.flatnonzero(np.diff(shaft) > 4 * _CELL) + 1)
    segment = next((s for s in runs if len(s) >= 24 and s[0] < 0 < s[-1]), None)
    if segment is None or np.ptp(segment) < max(6 * radius, 4 * margin):
        return None
    ends = segment[[0, -1]]
    span = max(2 * radius, .012)
    attached = []
    for end in ends:
        distances = radial[np.abs(depth - end) <= 4 * _CELL]
        # Require a bridge from the shaft to a transverse structure larger
        # than the shaft itself, not simply another nearby object.
        bins = np.linspace(radius, radius + span, 6)
        attached.append(bool(np.all(np.histogram(distances, bins)[0] >= 2)))
    if sum(attached) != 1:
        return None
    tip = ends[int(attached[0])]
    sign = -1. if attached[0] else 1.
    return sign, tip, float(np.ptp(segment))


def _loop(source, length, radius, margin):
    """A closed contour in one narrow depth slice must surround the shaft."""
    depth = source[:, 0]
    transverse = source[:, 1:]
    radial = np.linalg.norm(transverse, axis=1)
    # A sampled hollow cylinder does not make the solid peg traversable.
    if np.any((radial <= radius + margin) & (depth >= -margin)
              & (depth <= length + INSERTION_M + margin)):
        return False
    # At release the tip must protrude past a complete observed cross section.
    # At entry that section must be entirely outside the tip.
    reserve = margin + POS_TOL
    limit = min(length, INSERTION_M) - reserve
    usable = (depth >= reserve) & (depth <= limit) & (radial < INSERTION_M)
    if usable.sum() < 24:
        return False
    ij = np.rint(transverse[usable] / _CELL).astype(int)
    z = depth[usable]
    mid = int(INSERTION_M / _CELL) + 3
    slab = max(.008, 2 * radius)
    for start in np.arange(reserve - slab / 2, limit, slab / 2):
        x, y = ij[(z >= start) & (z <= start + slab)].T
        if len(x) < 24:
            continue
        image = np.zeros((2 * mid + 1, 2 * mid + 1), np.uint8)
        image[mid + y, mid + x] = 1
        # Bridge only sampling gaps at pixel scale. A partial arc or the
        # silhouette of two opposing edges alone is not evidence of a hole.
        image = cv2.dilate(image, np.ones((3, 3), np.uint8))
        cv2.floodFill(image, None, (0, 0), 1, flags=8)
        if image[mid, mid] == 0:
            return True
    return False


def _clear_feed(source, target, margin):
    """Conservative projected depth intervals for the last axial translation."""
    # Dilate the observed target by the clearance budget transverse to the
    # shaft. Depth extrema bound every intermediate pose without time sampling.
    cell = max(_CELL, margin / 4)
    src = np.rint(source[:, 1:] / cell).astype(int)
    dst = np.rint(target[:, 1:] / cell).astype(int)
    base = np.minimum(src.min(axis=0), dst.min(axis=0))
    w, h = np.maximum(src.max(axis=0), dst.max(axis=0)) - base + 1
    if max(w, h) > _MAX_CELLS:
        return False
    x, y = (dst - base).T
    low = np.full((h, w), np.inf, np.float64)
    high = np.full((h, w), -np.inf, np.float64)
    np.minimum.at(low, (y, x), target[:, 0])
    np.maximum.at(high, (y, x), target[:, 0])
    kernel = np.ones((2 * int(np.ceil(margin / cell)) + 1,) * 2, np.uint8)
    x, y = (src - base).T
    hit = ((cv2.erode(low, kernel)[y, x] <= source[:, 0] + margin)
           & (cv2.dilate(high, kernel)[y, x] >= source[:, 0] - INSERTION_M - margin))
    return not hit.any()


def hanging_approach(source_xyz, target_xyz, transform, *, uncertainty_m) -> tuple[float, float, float]:
    """Return a world unit vector from the open tip toward the observed support.

    uncertainty_m bounds each cloud's positional error in metres. The caller
    must use INSERTION_M clearance and zero release offset in plan_placement.
    No transform is corrected or inferred when evidence is inconclusive.
    """
    if (isinstance(uncertainty_m, bool) or not isinstance(uncertainty_m, Real)
            or not 0 <= uncertainty_m <= 3 * POS_TOL):
        raise ValueError("Need a resolved shaft and loop with low positional uncertainty.")
    if any(np.asarray(x).dtype.kind not in "fiu" for x in (source_xyz, target_xyz, transform)):
        raise ValueError("Expected numeric XYZ clouds and a rigid transform.")
    source = apply(_rigid(transform), _points(source_xyz))
    target = _points(target_xyz)
    if min(len(source), len(target)) < 24 or not np.isfinite(source).all():
        raise ValueError("Need two resolved world point clouds in metres.")
    # Bound the local raster, independent of the world origin or axis labels.
    if np.ptp(np.vstack((source, target)), axis=0).max() > _MAX_CELLS * _CELL:
        raise ValueError("Inconsistent world scale for local insertion.")
    margin = POS_TOL + 2 * uncertainty_m
    direction = None
    for origin, frame, radius in _shafts(target, uncertainty_m):
        rack = (target - origin) @ frame
        peg = _directed_peg(rack, radius, margin)
        if peg is None:
            continue
        sign, tip, length = peg
        item = (source - origin) @ frame
        item[:, 0] = sign * (item[:, 0] - tip)
        rack[:, 0] = sign * (rack[:, 0] - tip)
        if not _loop(item, length, radius, margin) or not _clear_feed(item, rack, margin):
            continue
        axis = sign * frame[:, 0]
        if direction is not None and axis @ direction < .99:
            raise ValueError("Ambiguous insertion direction.")
        if direction is None:
            direction = axis
    if direction is None:
        raise ValueError("No clear, supported peg through a visible loop. Obtain a new view.")
    return tuple(map(float, direction))
