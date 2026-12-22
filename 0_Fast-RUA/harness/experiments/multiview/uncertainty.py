"""Per-component error calibration, for diagnostics only.

Use a fixed split, one observation per scene and separate calibrators per mask
source. The quantile is conditional on having obtained a feature. It says
nothing about detection, missing axes, unrelated shapes, slip or actuation.
"""
from __future__ import annotations

from itertools import combinations
from math import atan2, ceil, degrees

import numpy as np


def proxies(cameras, estimate):
    """Observable scale factors in mm (yaw in degrees), independent of labels."""
    if estimate is None:
        return {}
    origin = np.array([*estimate["center_xy"], estimate["top_z"]])
    cams = [cameras[i] for i in estimate["views"]]
    vectors = [origin - c.position for c in cams]
    resolution = [1000. * np.dot(v, c.axis) / min(c.fx, c.fy) for v, c in zip(vectors, cams)]
    if len(cams) < 2 or not np.isfinite(resolution).all() or min(resolution) <= 0:
        raise ValueError("Need calibrated observations")
    directions = [v / np.linalg.norm(v) for v in vectors]
    spread = max(np.linalg.norm(np.cross(a, b)) for a, b in combinations(directions, 2))
    if spread < .1:
        raise ValueError("Too little parallax")
    pitch = np.mean(sorted(resolution)[:2])
    # Pixel pitch and conditioning set a scale, not a guarantee. Do not
    # divide error by sqrt(points) or assume independent camera biases.
    unit = pitch * max(.5, float(estimate["residual_px"]))
    scale = dict(xy_mm=unit, z_mm=unit / spread, size_mm=2 * unit)
    if estimate["yaw_deg"] is not None:
        scale["yaw_deg"] = degrees(atan2(2 * unit, 1000. * max(estimate["size_xy"])))
    op = estimate.get("opening")
    if op is not None:
        edge = unit + pitch * max(.5, op["residual_px"])
        scale.update(opening_xy_mm=edge, opening_size_mm=2 * edge)
        if op.get("floor_z") is not None:
            scale["floor_mm"] = edge / spread
    return {k: float(v) for k, v in scale.items()}


def calibrate(records, level=.90):
    """Split calibration by normalized absolute residuals, conservatively rounded up."""
    if not 0 < level < 1:
        raise ValueError("Expected probability in (0,1)")
    samples = {}
    for row in records:
        if row["split"] != "calibration":
            raise ValueError("Never calibrate on a test observation")
        for key, scale in row["scale"].items():
            error = row["errors"].get(key)
            if error is None:
                continue
            if not np.isfinite([error, scale]).all() or scale <= 0 or error < 0:
                raise ValueError("Invalid calibration sample")
            samples.setdefault(key, []).append(error / scale)
    coeff = {}
    for key, values in samples.items():
        rank = ceil((len(values) + 1) * level)
        value = sorted(values)[rank - 1] if rank <= len(values) else None
        coeff[key] = dict(n=len(values), multiplier=value, rank=rank)
    return dict(nominal_level=level, features=coeff)


def bounds(model, scale):
    result = {}
    for key, val in scale.items():
        factor = model["features"].get(key, {}).get("multiplier")
        if factor is not None:
            result[key] = val * factor
    return result


def coverage(records, model):
    output = {}
    for row in records:
        if row["split"] != "test":
            raise ValueError("Use only independent observations to score coverage")
        for key, width in bounds(model, row["scale"]).items():
            error = row["errors"].get(key)
            if error is not None:
                entry = output.setdefault(key, dict(evaluated=0, covered=0, widths=[]))
                entry["evaluated"] += 1
                entry["covered"] += int(error <= width)
                entry["widths"].append(width)
    for item in output.values():
        item["median_bound"] = float(np.median(item.pop("widths")))
        item["coverage"] = item["covered"] / item["evaluated"]
    return output
