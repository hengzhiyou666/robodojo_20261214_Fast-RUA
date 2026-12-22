"""Compare centred placement with local AnyPlace on independent synthetic surfaces.

From harness, configure RUA_ANYPLACE_ROOT, RUA_ANYPLACE_CHECKPOINT and
RUA_ANYPLACE_PYTHON. Run with RUA_ANYPLACE_ENABLED=1 PYTHONPATH=src
.venvs/robodojo-policy/bin/python -B scripts/smoke_anyplace.py --output /tmp/anyplace.

Both methods see only the two clouds. Synthetic dimensions are used to check
final fit, not passed to the worker. This is a geometry check, without robot
motion, occlusion, friction, physics, real task data or a success estimate.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import tempfile
from time import monotonic

import numpy as np

from rua_harness.vision.anyplace import AnyPlaceUnavailable, predict_with_stats


_CASES = ("platform", "tray", "socket")
_GAP_M = .002
_TILT_DEG = 5.


@dataclass(frozen=True)
class Fixture:
    source: np.ndarray
    target: np.ndarray
    seat: np.ndarray
    half_span: tuple[float, float] | float


def _box(x, y, z, n=16):
    """Axis-aligned box centred at XY zero with its bottom on Z zero."""
    uv = np.linspace(-.5, .5, n)
    face = np.stack(np.meshgrid(uv, uv), axis=-1).reshape(-1, 2)
    points = np.vstack([np.insert(face, axis, side, axis=1)
                        for axis in range(3) for side in (-.5, .5)])
    return points * [x, y, z] + [0., 0., z / 2]


def _cylinder(radius, height, hole=0.):
    """An upright solid or sleeve, including both annular end faces."""
    phi = np.linspace(0., 2. * np.pi, 64, endpoint=False)
    rings = np.column_stack((np.cos(phi), np.sin(phi), np.zeros_like(phi)))
    walls = [rings * r + [0., 0., z] for z in np.linspace(0., height, 12)
             for r in (radius, hole) if r > 0]
    ends = [rings * r + [0., 0., z] for z in (0., height) for r in np.linspace(hole, radius, 9)]
    return np.vstack(walls + ends)


def fixture(name):
    """A block on a platform, a block inside a tray, or an upright pin in a bore."""
    start = np.array([-.14, -.045, .765])
    base = np.array([.12, .06, .765])
    if name == "platform":
        source = _box(.055, .030, .045)
        support = _box(.110, .090, .035)
        seat, bounds = .035, (.055, .045)
    elif name == "tray":
        source = _box(.063, .040, .045)
        seat, bounds = .008, (.043, .033)
        walls = [box + [dx, dy, seat] for sign in (-1, 1)
                 for box, dx, dy in [(_box(.007, .080, .025, 10), sign * .0465, 0.),
                                     (_box(.086, .007, .025, 10), 0., sign * .0365)]]
        support = np.vstack([_box(.100, .080, seat, 12), *walls])
    elif name == "socket":
        source = _cylinder(.014, .075)
        seat, bounds = .006, .018
        support = np.vstack([_cylinder(.018, seat), _cylinder(.043, seat + .035, hole=bounds)])
    else:
        raise ValueError(name)
    return Fixture(np.unique(source, axis=0) + start, np.unique(support, axis=0) + base,
                   base + [0., 0., seat], bounds)


def centred(source, target):
    """Translate to the highest observed central surface without rotating."""
    centre = (target.max(axis=0) + target.min(axis=0)) / 2
    span = np.ptp(target[:, :2], axis=0)
    middle = np.all(abs(target[:, :2] - centre[:2]) <= .1 * span, axis=1)
    centre[2] = target[middle, 2].max()
    bottom = (source.max(axis=0) + source.min(axis=0)) / 2
    bottom[2] = source[:, 2].min()
    pose = np.eye(4)
    pose[:3, 3] = centre - bottom
    return pose[None]


def fit(case, poses):
    """Same conservative vertical-insertion envelope and seating test for both methods."""
    entries = []
    for i, pose in enumerate(poses):
        relative = case.source @ pose[:3, :3].T + pose[:3, 3] - case.seat
        gap = float(relative[:, 2].min())
        tilt = float(np.degrees(np.arccos(np.clip(pose[2, 2], -1., 1.))))
        xy = relative[:, :2]
        if isinstance(case.half_span, tuple):
            clearance = float(np.min(case.half_span - np.max(abs(xy), axis=0)))
        else:
            clearance = float(case.half_span - np.linalg.norm(xy, axis=1).max())
        violation = max(abs(gap) / _GAP_M, tilt / _TILT_DEG, 1. - clearance / _GAP_M)
        entries.append((violation, dict(index=i, bottom_gap_mm=1000 * gap, tilt_deg=tilt,
                                        footprint_clearance_mm=1000 * clearance)))
    valid = sum(v <= 1. for v, _ in entries)
    return dict(candidates=len(entries), fitting=valid, any_fit=bool(valid),
                closest=min(entries, key=lambda e: e[0])[1])


def compare(name, folder, timeout_s, geometry_only):
    case = fixture(name)
    inputs = dict(source=case.source.astype(np.float32), target=case.target.astype(np.float32))
    start = monotonic()
    baseline = centred(**inputs)
    elapsed = monotonic() - start
    report = dict(case=name, source_points=len(case.source), target_points=len(case.target),
                  geometry=dict(**fit(case, baseline), proposal_s=elapsed, device="cpu"))
    archive = dict(**inputs, geometry_relative=baseline)
    if geometry_only:
        report["anyplace"] = dict(status="skipped")
    else:
        start = monotonic()
        try:
            poses, peak = predict_with_stats(inputs["source"], inputs["target"], timeout_s=timeout_s)
        except AnyPlaceUnavailable as exc:
            report["anyplace"] = dict(status="unavailable", error=str(exc), elapsed_s=monotonic() - start)
        else:
            elapsed = monotonic() - start
            report["anyplace"] = dict(status="inferred", **fit(case, poses), proposal_s=elapsed,
                                      peak_allocated_bytes=peak)
            archive["relative"] = poses
    np.savez(folder / f"{name}.npz", **archive)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Directory for report.json and raw clouds/poses")
    parser.add_argument("--case", choices=(*_CASES, "all"), default="all")
    parser.add_argument("--timeout-s", type=float, default=60.)
    parser.add_argument("--geometry-only", action="store_true", help="Explicitly skip model inference")
    args = parser.parse_args()
    folder = args.output or Path(tempfile.mkdtemp(prefix="anyplace-smoke-"))
    folder.mkdir(parents=True, exist_ok=True)
    names = _CASES if args.case == "all" else (args.case,)
    cases = [compare(name, folder, args.timeout_s, args.geometry_only) for name in names]
    report = dict(check="Synthetic final fit only. No motion or task success evaluated.",
                  thresholds=dict(max_abs_bottom_gap_mm=1000 * _GAP_M,
                                  max_tilt_deg=_TILT_DEG, min_footprint_clearance_mm=0.),
                  timing="Proposal wall time excludes fit checks. AnyPlace includes worker and model startup.",
                  memory="Peak worker CUDA allocation reported by PyTorch, excluding other processes.",
                  cases=cases)
    data = json.dumps(report, indent=2, allow_nan=False)
    (folder / "report.json").write_text(data + "\n")
    print(folder.resolve(), data, sep="\n")
    if any(c["anyplace"]["status"] == "unavailable" for c in cases):
        return 2
    return 0 if all(c["geometry"]["any_fit"] for c in cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
