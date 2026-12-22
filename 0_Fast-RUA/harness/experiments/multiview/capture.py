"""Render independent fixtures with simulated, calibrated pinholes, or read their RGB observations."""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from rua_harness.motion.rig import ROBODOJO
from rua_harness.vision.cameras import Camera, HEAD_FOCAL, HEAD_POSE
from rua_harness.xpl.oblique import _wrist

from .fixtures import FAMILIES, make_scene, render

NAMES = ("head", "left_wrist", "right_wrist")


def save(path, data):
    def cast(x):
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, np.generic):
            return x.item()
        raise TypeError(type(x).__name__)
    path.write_text(json.dumps(data, default=cast, ensure_ascii=False, allow_nan=False, indent=2) + "\n")


def image(path, pixels):
    if not cv2.imwrite(str(path), pixels):
        raise OSError(path)


def cameras(aim, distance, azimuth=60.):
    """Virtual X5 optics. No IK or claim of simultaneous physical reachability."""
    cams = [Camera("head", HEAD_FOCAL, HEAD_POSE.copy())]
    for arm, yaw in (("left", -azimuth), ("right", azimuth)):
        angles = (25., yaw, 0.)
        mount = _wrist(arm, ROBODOJO, np.zeros(3), angles)
        cams.append(_wrist(arm, ROBODOJO, np.asarray(aim) - mount.position - distance * mount.axis, angles))
    return cams


def load_rgb(folder):
    config = json.loads((folder / "cameras.json").read_text())
    cams = [Camera(name, config[name]["focal"], np.asarray(config[name]["pose"])) for name in NAMES]
    rgb = [cv2.cvtColor(cv2.imread(str(folder / f"{c.name}.png")), cv2.COLOR_BGR2RGB) for c in cams]
    return cams, rgb


def masks_for(folder, label):
    masks = []
    for name in NAMES:
        path = folder / f"{name}_{label}.png"
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if mask is None or mask.shape != (480, 640):
            raise ValueError(f"Missing or invalid mask at {path}")
        masks.append(mask > 127)
    return masks


def capture(args):
    root, family, i = args
    cv2.setNumThreads(1)
    gt = make_scene(family, i)
    folder = root / "scenes" / f"{family}-{i:02d}"
    folder.mkdir(parents=True, exist_ok=False)
    # Approximate pointing in a 4 cm grid cell. Never aim at the true top.
    aim = [*(np.round(np.asarray(gt["center_xy"]) / .04) * .04), gt["table_z"] + .025]
    cams = cameras(aim, .24 + .012 * (i % 5))
    save(folder / "truth.json", gt)
    save(folder / "cameras.json", {c.name: dict(focal=c.focal, pose=c.pose) for c in cams})
    areas = {}
    for c in cams:
        rgb, mask, table = render(gt, c)
        if (mask & table).any():
            raise ValueError("Overlapping support and target")
        image(folder / f"{c.name}.png", rgb[:, :, ::-1])
        image(folder / f"{c.name}_mask.png", mask.astype(np.uint8) * 255)
        image(folder / f"{c.name}_table.png", table.astype(np.uint8) * 255)
        areas[c.name] = int(mask.sum())
    return dict(name=folder.name, pixels=areas, split="calibration" if i < 6 else "test")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    jobs = [(args.root, f, i) for f in FAMILIES for i in range(10)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(capture, jobs))
    save(args.root / "manifest.json", rows)
    print(f"Captured {len(rows)} fixtures × {len(NAMES)} RGB views")


if __name__ == "__main__":
    main()
