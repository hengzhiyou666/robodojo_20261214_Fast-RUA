"""Inspect a single RGB view offline. Never reads a simulator depth stream.

Run with harness/src and Depth-Anything-3/src on PYTHONPATH in the DA3
environment. Supply a pixel for the SAM3 service, or two saved mask PNGs
to run the two models sequentially. The built-in rig is only the default.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from rua_harness.motion.rig import ROBODOJO
from rua_harness.vision.cameras import Camera, HEAD_FOCAL, HEAD_POSE
from rua_harness.vision.cloud import MonocularDA3, build_cloud
from rua_harness.vision.matching import parts
from rua_harness.vision.sam3_client import DEFAULT_URL, Sam3Client
from rua_harness.vision.scene import TABLE_WORDS


def segment(rgb, pixel, url, surface):
    x, y = pixel
    if not 0 <= x < rgb.shape[1] or not 0 <= y < rgb.shape[0]:
        raise ValueError("Pixel outside image")
    sam = Sam3Client(url)
    try:
        targets = sam.segment(rgb, points=[(x, y)])
        supports = sam.segment(rgb, text=surface, min_score=0.1)
        target = next((m for m in targets if m.mask[y, x]), None)
        if target is None or not supports:
            raise ValueError("No target or support found. Check the prompt or supply masks.")
        return parts(target.mask), supports[0].mask
    finally:
        sam.close()


def read(path, flags):
    array = cv2.imread(str(path), flags)
    if array is None:
        raise ValueError(f"Cannot read {path}")
    return array


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rgb", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path, help="Local DA3-BASE model.safetensors")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--calibration", type=Path, help="NPZ with K, OpenCV camera_to_world and plane_z (m)")
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--pixel", nargs=2, type=int, metavar=("X", "Y"))
    selection.add_argument("--masks", nargs=2, type=Path, metavar=("OBJECT", "SUPPORT"))
    parser.add_argument("--sam-url", default=DEFAULT_URL)
    parser.add_argument("--surface", default=TABLE_WORDS, help="SAM3 prompt for the calibrated support")
    args = parser.parse_args()
    rgb = cv2.cvtColor(read(args.rgb, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    if args.calibration:
        with np.load(args.calibration, allow_pickle=False) as cal:
            camera = Camera.from_cv("camera", cal["K"], cal["camera_to_world"], *rgb.shape[1::-1])
            plane_z = float(cal["plane_z"].item())
    else:
        camera, plane_z = Camera("head", HEAD_FOCAL, HEAD_POSE.copy()), ROBODOJO.table_z
    if args.masks:
        target, support = (read(path, cv2.IMREAD_GRAYSCALE) > 0 for path in args.masks)
    else:
        target, support = segment(rgb, args.pixel, args.sam_url, args.surface)
    raw = MonocularDA3(args.weights).predict(rgb, camera)
    cloud = build_cloud(rgb, raw, target, support, camera, plane_z)
    u, v = cloud.uv.T
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / "cloud.npz", xyz_m=cloud.xyz_m, uv=cloud.uv, rgb=rgb[v, u],
                        target=target, support=support, relative_z=raw, scale=cloud.scale, plane_z=plane_z)
    with (args.out / "cloud.ply").open("w", encoding="ascii") as f:
        print("ply", "format ascii 1.0", "comment world coordinates in metres",
              f"element vertex {len(u)}", "property float x", "property float y", "property float z",
              "property uchar red", "property uchar green", "property uchar blue", "end_header", sep="\n", file=f)
        np.savetxt(f, np.column_stack((cloud.xyz_m, rgb[v, u])), fmt="%.9g %.9g %.9g %d %d %d")
    stats = dict(points=len(u), below_plane=int((cloud.xyz_m[:, 2] < plane_z).sum()),
                 scale=cloud.scale, fit_pixels=cloud.fit_pixels, check_pixels=cloud.check_pixels,
                 support_median_abs_mm=1000 * cloud.plane_median_abs_m, support_p90_abs_mm=1000 * cloud.plane_p90_abs_m)
    report = json.dumps(stats, indent=2, allow_nan=False)
    (args.out / "stats.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
