"""One-way analytic distance from saved XYZRGB points to synthetic target surfaces.

Run after all predictions are frozen. This scoring program reads only truth.json,
clouds.npz, and, if present for every scene, native.npz. The score ignores
which surface a camera ray should have hit.
It cannot assess coverage, completeness, occlusion, or mechanical feasibility.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

IDEAL = ("head", "left_wrist", "right_wrist", "fused", "joint", "hybrid")
GUIDED = ("guided_right_wrist", "guided_fused", "guided_joint", "guided_hybrid")
NATIVE = ("native", "guided_native", "guided_rescaled", "guided_common", "guided_kept")


def _rect(x, y, length, width):
    """Signed 2D distance, negative strictly inside a rectangle."""
    u, v = np.abs(x) - length / 2, np.abs(y) - width / 2
    return np.hypot(np.maximum(u, 0.), np.maximum(v, 0.)) + np.minimum(np.maximum(u, v), 0.)


def _side(radius, z, r_top, slope, low, high):
    """Exact distance to a finite conical frustum, including the two rim circles."""
    # In the radial section, project onto the segment starting at the top.
    down = np.clip(((r_top - radius) * slope + high - z) / (1 + slope**2), 0., high - low)
    return np.hypot(radius - r_top + slope * down, z - high + down)


def distances(scene, xyz):
    """Euclidean metres to the nearest exposed geometric surface of the target.

    Count top, sides, lip, cavity walls and cavity floor, excluding the
    tabletop and planar contact underside. Include both end caps of a rod.
    """
    points = np.asarray(xyz, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("Expected finite XYZ points in metres")
    dx, dy, z = (points - [*scene["center_xy"], scene["table_z"]]).T
    angle = np.radians(scene["yaw_deg"] or 0.)
    c, s = np.cos(angle), np.sin(angle)
    x, y = dx * c + dy * s, dy * c - dx * s
    length, width, h = scene["size_xyz"]
    family, opening = scene["family"], scene["opening_xy"]
    floor = None if scene["floor_z"] is None else scene["floor_z"] - scene["table_z"]

    if family == "rod":
        radial = np.hypot(y, z - h / 2) - width / 2
        axial = np.abs(x) - length / 2
        return np.minimum(np.hypot(radial, np.maximum(axial, 0.)),
                          np.hypot(axial, np.maximum(radial, 0.)))

    if family in ("box", "thin", "tray"):
        edge = _rect(x, y, length, width)
        walls = np.hypot(edge, z - np.clip(z, 0., h))
        top_gap = np.maximum(edge, 0.)
        if opening:
            inner = _rect(x, y, *opening)
            top_gap = np.maximum(top_gap, -inner)
            inner_wall = np.hypot(inner, z - np.clip(z, floor, h))
            bottom = np.hypot(np.maximum(inner, 0.), z - floor)
            walls = np.minimum(walls, np.minimum(inner_wall, bottom))
    elif family in ("cylinder", "bowl", "socket", "ring"):
        radius = np.hypot(x, y)
        slope = scene["taper"]
        walls = _side(radius, z, length / 2, slope, 0., h)
        top_gap = np.maximum(radius - length / 2, 0.)
        if opening:
            rim = opening[0] / 2
            top_gap = np.maximum(top_gap, rim - radius)
            walls = np.minimum(walls, _side(radius, z, rim, slope, floor or 0., h))
            if floor is not None:
                bottom_radius = rim - slope * (h - floor)
                bottom = np.hypot(np.maximum(radius - bottom_radius, 0.), z - floor)
                walls = np.minimum(walls, bottom)
    else:
        raise ValueError(f"Unknown surface family {family}")
    return np.minimum(walls, np.hypot(top_gap, z - h))


def _summary(rows, modes, paired):
    if paired:
        rows = [row for row in rows if all(k in row["methods"] for k in modes)]
    out = {}
    for mode in modes:
        values = [row["methods"][mode] for row in rows if mode in row["methods"]]
        out[mode] = dict(n=len(values),
                         median_p90_mm=float(np.median([v["p90_mm"] for v in values])) if values else None,
                         median_within_2mm_fraction=float(np.median([v["within_2mm_fraction"] for v in values]))
                         if values else None)
    return out


def _score_archive(path, scene, modes):
    methods = {}
    with np.load(path, allow_pickle=False) as clouds:
        for mode in modes:
            if mode not in clouds:
                continue
            cloud = clouds[mode]
            if not len(cloud):
                continue
            if cloud.ndim != 2 or cloud.shape[1] != 6:
                raise ValueError(f"Unexpected XYZRGB shape at {path.parent.name}/{mode}")
            mm = distances(scene, cloud[:, :3]) * 1000
            methods[mode] = dict(points=len(mm), p90_mm=float(np.percentile(mm, 90)),
                                 within_2mm_fraction=float(np.mean(mm <= 2.)))
    return methods


def evaluate(root):
    rows = []
    directories = sorted(p for p in (root / "scenes").iterdir() if p.is_dir())
    native = all((directory / "native.npz").is_file() for directory in directories)
    for directory in directories:
        scene = json.loads((directory / "truth.json").read_text())
        split = "test" if scene["index"] >= 6 else "calibration"
        methods = _score_archive(directory / "clouds.npz", scene, IDEAL + GUIDED)
        if native:
            methods.update(_score_archive(directory / "native.npz", scene, NATIVE))
        rows.append(dict(name=directory.name, split=split, methods=methods))
    test = [r for r in rows if r["split"] == "test"]
    if not test:
        raise ValueError("No held-out scenes found")
    report = dict(metric="Unsigned point-to-nearest-target-surface distance, excluding tabletop and planar underside.",
                  limitation="No ray visibility constraint. Point precision cannot establish coverage or completeness.",
                  test_size=len(test), test=_summary(test, IDEAL + GUIDED + (NATIVE if native else ()), False),
                  paired_ideal_test=_summary(test, IDEAL, True), paired_guided_test=_summary(test, GUIDED, True))
    if native:
        report["paired_ideal_native_test"] = _summary(test, IDEAL + NATIVE[:1], True)
        report["paired_guided_native_test"] = _summary(test, GUIDED + NATIVE[1:], True)
    report["rows"] = rows
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    root = parser.parse_args().root
    result = evaluate(root)
    (root / "surface.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
