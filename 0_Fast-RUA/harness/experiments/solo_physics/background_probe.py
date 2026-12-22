"""Compare raw collision checks with an offline experiment on independent fixtures.

Run from the harness directory with PYTHONPATH=src:experiments. In a new
output folder with the recorded candidate arrays, pass --sam3-url to cache
the saved RGB frames' DA3 depth and SAM3 support mask. Once cached, the
comparison needs only NumPy and OpenCV. --diagnostic points to the local
archive made by this independent experiment.
"""
from __future__ import annotations

import argparse
from contextlib import closing
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from rua_harness.motion.grasp_geometry import TABLE_MARGIN_M
from rua_harness.robot.results import Thing
from rua_harness.vision.cameras import Camera
from rua_harness.vision.pinch_proposals import PinchEvidence
from rua_harness.vision.sam3_client import Sam3Client
from rua_harness.vision.wrist_depth import predict

from .background_confidence import _closure_evidence, build_grasp_scene


TABLE_Z = .765
SOURCE_SIZE = np.array([.073, .038, .036])
PEDESTAL_SIZE = np.array([.112, .092, .029])


@dataclass
class Box:
    center: np.ndarray
    rotation: np.ndarray
    size: np.ndarray
    color: tuple[int, int, int]

    def intersect(self, eye, rays):
        origin = (eye - self.center) @ self.rotation
        direction = rays @ self.rotation
        parallel = np.abs(direction) <= 1e-12
        denominator = np.where(parallel, 1., direction)
        a = (-self.size / 2 - origin) / denominator
        b = (self.size / 2 - origin) / denominator
        lower = np.where(parallel, -np.inf, np.minimum(a, b)).max(axis=1)
        upper = np.where(parallel, np.inf, np.maximum(a, b)).min(axis=1)
        outside = (parallel & (np.abs(origin) > self.size / 2)).any(axis=1)
        return np.where(~outside & (upper >= lower) & (lower > 0), lower, np.inf)

    def points(self, spacing=.001):
        """Complete surface in metres, independent of camera and estimated depth."""
        coords = [np.linspace(-size / 2, size / 2, int(np.ceil(size / spacing)) + 1)
                  for size in self.size]
        faces = []
        for axis in range(3):
            sides = list(coords)
            sides[axis] = coords[axis][[0, -1]]
            faces.append(np.stack(np.meshgrid(*sides, indexing="ij"), axis=-1).reshape(-1, 3))
        return np.concatenate(faces, axis=0) @ self.rotation.T + self.center


@dataclass
class Frame:
    rgb: np.ndarray
    relative: np.ndarray
    target: np.ndarray
    support: np.ndarray
    camera: Camera

    @classmethod
    def load(cls, path):
        with np.load(path) as d:
            rgb, k = d["rgb"], d["k"]
            camera = Camera("left_wrist", k[0, 0], d["pose"], rgb.shape[1], rgb.shape[0], k=k)
            return cls(rgb, d["relative"], d["target"], d["support"], camera)

    def cache(self, path):
        camera = self.camera
        k = [[camera.fx, 0., camera.cx], [0., camera.fy, camera.cy], [0., 0., 1.]]
        np.savez_compressed(path, rgb=self.rgb, relative=self.relative, target=self.target,
                            support=self.support, pose=camera.pose, k=k)


def capture(archive, seq, intrinsics, url):
    prefix = str(archive / "replay" / f"{seq:02}-left_wrist")
    rgb = cv2.cvtColor(cv2.imread(prefix + ".png"), cv2.COLOR_BGR2RGB)
    target = cv2.imread(prefix + "-object-1.png", cv2.IMREAD_GRAYSCALE) > 0
    fx, fy, cx, cy = intrinsics["k"]
    camera = Camera("left_wrist", fx, intrinsics["pose"], rgb.shape[1], rgb.shape[0],
                    k=np.array([[fx, 0., cx], [0., fy, cy], [0., 0., 1.]]))
    with closing(Sam3Client(url)) as client:
        for text in ("tabletop", "floor"):
            support = np.zeros_like(target)
            for segment in client.segment(rgb, text=text, min_score=.1, max_masks=8):
                support |= segment.mask
            if np.count_nonzero(support & ~target) >= 256:
                return Frame(rgb, predict(rgb, camera), target, support, camera)
    raise ValueError(f"No SAM3 support for frame {seq}")


def render(camera, source, neighbours, *, mixed_boundary=False, support_overflow=False):
    """Exact RGB, masks and camera depth before optional image-space corruption."""
    height, width = camera.height, camera.width
    y, x = np.indices((height, width))
    uv = np.column_stack((x.ravel(), y.ravel()))
    eye, rays = camera.position, camera.rays(uv)
    with np.errstate(divide="ignore"):
        distance = (TABLE_Z - eye[2]) / rays[:, 2]
    distance[(distance <= 0) | ~np.isfinite(distance)] = np.inf
    boxes = [source, *neighbours]
    intersections = np.column_stack([distance, *(b.intersect(eye, rays) for b in boxes)])
    owner = np.argmin(intersections, axis=1).reshape(height, width)
    distance = np.min(intersections, axis=1)
    table_color = (150, 139, 121)
    rgb = np.full((height, width, 3), table_color, dtype=np.uint8)
    for i, box in enumerate(boxes, start=1):
        rgb[owner == i] = box.color
    # Optical Z is distance along the camera axis, including off-centre rays.
    depth = (distance * (rays @ camera.axis)).reshape(height, width).astype(np.float32)
    depth[~np.isfinite(depth)] = np.nan
    target, support = owner == 1, owner == 0
    kernel = np.ones((5, 5), dtype=np.uint8)
    nearest_foreground = cv2.erode(np.where(target, depth, np.inf), kernel)
    distance_to_source = cv2.distanceTransform((~target).astype(np.uint8), cv2.DIST_L1,
                                               cv2.DIST_MASK_3)
    for band, opacity in ((1, .74), (2, .32)):
        mixed = support & (distance_to_source == band) & np.isfinite(nearest_foreground)
        floor = depth[mixed]
        depth[mixed] = np.minimum(floor, floor * (1 - opacity) + nearest_foreground[mixed] * opacity)
        if mixed_boundary:
            rgb[mixed] = np.rint(np.array(table_color) * (1-opacity) + np.array(source.color) * opacity)
            support[mixed] = False
    if support_overflow:
        # Inaccurate table segmentation can spill over an object at a boundary.
        support = cv2.dilate(support.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & ~target
    return Frame(rgb, depth, target, support, camera), owner


def ambiguous_strip(frame):
    """Interpret a sampled two-pixel taper as a real raised strip of table colour.

    The calibration is exact in this synthetic frame. The same noisy-looking
    image and depth can therefore also describe a real surface along the rays.
    The support mask is assumed to mislabel the strip as table.
    """
    rows, cols = np.nonzero(frame.support & np.isfinite(frame.relative))
    uv = np.column_stack((cols, rows))
    rays = frame.camera.rays(uv)
    distance = frame.relative[rows, cols] / (rays @ frame.camera.axis)
    surface = frame.camera.position + distance[:, None] * rays
    raised = surface[:, 2] > TABLE_Z + TABLE_MARGIN_M
    owner = np.zeros_like(frame.target, dtype=np.uint8)
    owner[rows[raised], cols[raised]] = 2
    return surface[raised], owner


def load_ranked(output, seq):
    with np.load(output / f"{seq:02}-ranked.npz", allow_pickle=False) as record:
        columns = [record[k] for k in ("kind", "pre", "pad", "rotation", "clear", "angles")]
    n = len(columns[0])
    shapes = ((n,), (n, 3), (n, 3), (n, 3, 3), (n,), (n, 3))
    if not n or any(column.shape != shape for column, shape in zip(columns, shapes)):
        raise ValueError(f"Invalid candidate shapes for frame {seq}")
    if not all(np.isfinite(column).all() for column in columns[1:]):
        raise ValueError(f"Invalid candidate values for frame {seq}")
    kind, pre, pad, rotation, clear, angles = columns
    return list(zip(kind.tolist(), pre, pad, rotation, clear.tolist(), angles.tolist()))


def compare(frame, ranked, reach, obstacles, thing, *, baseline_only, recorded=None, owner=None):
    t0 = perf_counter()
    scene = build_grasp_scene(frame.rgb, frame.relative, frame.target, frame.support,
                              np.zeros_like(frame.target), frame.camera, TABLE_Z)
    build_ms = (perf_counter() - t0) * 1000
    threshold = TABLE_Z + max(TABLE_MARGIN_M, scene.target.plane_p90_abs_m)
    high = scene.background[:, 2] > threshold
    before = scene.background[high]
    old = PinchEvidence(_obstacles=before, _reach=reach)
    updated, mixed = (None, None) if baseline_only else _closure_evidence(scene, thing, threshold, reach)
    ideal = PinchEvidence(_obstacles=obstacles, _reach=reach)
    rows = []
    for kind, pre, pad, rot, _, angles in ranked:
        active = not old.clear(pre, pad, rot)
        shadow = None if updated is None else not updated.clear(pre, pad, rot)
        rows.append(dict(kind=kind, angles=angles, reference_block=not ideal.clear(pre, pad, rot),
                         execution_block=active, shadow_block=shadow))

    def counts(method):
        return dict(blocked=sum(r[method] for r in rows),
                    false_rejections=sum(r[method] and not r["reference_block"] for r in rows),
                    missed_obstacles=sum(not r[method] and r["reference_block"] for r in rows))

    stats = dict(execution=counts("execution_block"), candidates=len(rows), obstacle_points_before=len(before),
                 reliable_obstacles=None if updated is None else int(updated._closure_mask.sum()),
                 table_edge_candidates=scene.table_edge_corrections,
                 mixed_edge_points=mixed,
                 reference_blocked=sum(r["reference_block"] for r in rows),
                 shadow=None if updated is None else counts("shadow_block"),
                 build_ms=build_ms, plane_p90_mm=1000 * scene.target.plane_p90_abs_m, rows=rows)
    if updated is not None:
        stats["shadow_newly_missed_obstacles"] = sum(r["reference_block"] and r["execution_block"]
                                                     and not r["shadow_block"] for r in rows)
    if owner is not None:
        uv, _ = frame.camera.project(before)
        x, y = np.rint(uv).astype(int).T
        real_obstacle = owner[y, x] >= 2
        stats["low_confidence_obstacle_pixels"] = (
            None if updated is None else int(np.count_nonzero(real_obstacle & ~updated._closure_mask)))
    if recorded is not None:
        stats["matches_archive_points"] = (before.shape == recorded.shape
                                           and bool(np.allclose(before, recorded, rtol=0., atol=1e-6)))
        stats["matches_archive_decisions"] = all(r["execution_block"] == (not prior[4])
                                                 for r, prior in zip(rows, ranked))
        if not (stats["matches_archive_points"] and stats["matches_archive_decisions"]):
            raise ValueError("Baseline replay differs from recorded collision evidence")
    return stats


def cache_fixtures(archive, output, url, baseline_only):
    # Ground truth is used by the scorer and synthetic renderer only.
    source_pose = np.array(json.loads((archive.parent / "left/result.json").read_text())["samples"][0]["pose"])
    source = Box(source_pose[:3, 3], source_pose[:3, :3], SOURCE_SIZE, (216, 117, 30))
    pedestal = Box(np.array([0., .018, TABLE_Z + .029 / 2]), np.eye(3), PEDESTAL_SIZE, (30, 128, 185))
    # Metadata from the recorded current two-view target measurements.
    # The test changes the neighbouring object without altering this source.
    estimates = {
        3: Thing(1, "orange block", True, (-.1545, .0084, .7823), .7997, (.0732, .0382, .0347),
                 grip_yaw=74.8, views=["head", "left_wrist"], err_mm=2.9),
        6: Thing(1, "orange block", True, (-.1547, .0081, .7825), .8000, (.0731, .0379, .0350),
                 grip_yaw=74.8, views=["head", "left_wrist"], err_mm=2.9),
    }
    reports = {}
    reference = pedestal.points()
    for seq, label in ((3, "initial"), (6, "alternate")):
        with np.load(archive / f"{seq}-data.npz") as data:
            reach = float(data["reach"])
            path = output / f"{seq:02}-rgbd.npz"
            if not path.exists():
                if not url:
                    raise ValueError(f"Missing {path}; pass --sam3-url to capture it")
                capture(archive, seq, data, url).cache(path)
            frame = Frame.load(path)
            ranked = load_ranked(output, seq)
            reports[label] = compare(frame, ranked, reach, reference, estimates[seq],
                                     baseline_only=baseline_only, recorded=data["obstacles"])
        # Replay viable contact poses against a near neighbour along the closing
        # direction. A thinner same-colour neighbour stresses the mask edge.
        for case, size, gap, color, overflow, blend in (
            ("table_tail", None, 0., None, False, False),
            ("mixed_edge", None, 0., None, False, True),
            ("narrow", [.014, .003, .028], .002, (124, 56, 192), False, False),
            ("same_color", [.019, .009, .032], .002, source.color, True, True),
            ("table_color", [.014, .003, .021], 0., (150, 139, 121), True, False),
            ("mixed_color", [.016, .004, .029], .0005, (182, 128, 75), True, True),
        ):
            neighbours = []
            if size is not None:
                span = (source.size[1] + size[1]) / 2 + gap
                short_axis = source.rotation[:, 1]
                near_side = np.sign((frame.camera.position - source.center) @ short_axis)
                center = source.center + near_side * span * short_axis
                center[2] = TABLE_Z + size[2] / 2
                neighbours.append(Box(center, source.rotation, np.asarray(size), color))
            synthetic, owner = render(frame.camera, source, neighbours, mixed_boundary=blend,
                                      support_overflow=overflow)
            census = int(np.count_nonzero(owner == 2))
            if neighbours and not census:
                raise ValueError(f"Negative control {label}/{case} has no visible obstacle")
            truth = neighbours[0].points() if neighbours else np.empty((0, 3))
            key = f"{label}_{case}"
            result = compare(synthetic, ranked, reach, truth, estimates[seq],
                             baseline_only=baseline_only, owner=owner)
            result["visible_obstacle_pixels"] = census
            if neighbours and not result["reference_blocked"]:
                raise ValueError(f"Negative control {key} lacks a reference collision")
            reports[key] = result
            if case == "table_tail":
                strip, strip_owner = ambiguous_strip(synthetic)
                reports[f"{label}_ambiguous_strip"] = compare(
                    synthetic, ranked, reach, strip, estimates[seq],
                    baseline_only=baseline_only, owner=strip_owner)
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostic", required=True, type=Path,
                        help="Trusted local archive from the independent tabletop simulation")
    parser.add_argument("--output", required=True, type=Path,
                        help="Report folder, optionally containing RGB/depth caches from the same archive")
    parser.add_argument("--sam3-url")
    parser.add_argument("--baseline-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    result = cache_fixtures(args.diagnostic, args.output, args.sam3_url, args.baseline_only)
    name = "background-baseline.json" if args.baseline_only else "background-comparison.json"
    (args.output / name).write_text(json.dumps(result, indent=2) + "\n")
    for key, row in result.items():
        print(key, {k: v for k, v in row.items() if k != "rows"}, flush=True)


if __name__ == "__main__":
    main()
