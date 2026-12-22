"""Extra calibration-only diagnostics for a fixed multi-camera contour estimator.

Only rendered calibration masks are read. Each synthetic scene, including the
wrong-view donor, is selected before estimation. No robot action is evaluated.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path

import cv2
import numpy as np

from rua_harness.vision.cameras import Camera

from .capture import NAMES, masks_for, save
from .contours import fit_contours
from .fixtures import FAMILIES


SEED = 732401
CASES = ("ideal", "wrist_perturbed", "shared_shift", "occluded", "mismatched")


def _unit(rng):
    v = rng.normal(size=3)
    return v / np.linalg.norm(v)


def perturb(camera, rng):
    """Apply a fixed-norm displacement and rotate about the new optical centre."""
    pose = camera.pose.copy()
    pose[:3, 3] += .001 * _unit(rng)
    rotation = cv2.Rodrigues(np.deg2rad(.25) * _unit(rng))[0]
    pose[:3, :3] = rotation @ pose[:3, :3]
    return replace(camera, pose=pose)


def shift(camera):
    pose = camera.pose.copy()
    pose[0, 3] += .003
    return replace(camera, pose=pose)


def occlude(mask):
    """A straight vertical screen covers the left 25% of the silhouette's width."""
    altered = mask.copy()
    x = np.nonzero(mask)[1]
    cut = x.min() + int(np.ceil((x.max() - x.min() + 1) / 4))
    altered[:, :cut] = False
    return altered


def variants(cams, masks, donor_mask, rng):
    """Same changed left view in the two- and three-camera comparisons."""
    return {
        "ideal": (cams, masks),
        "wrist_perturbed": ([cams[0], *(perturb(c, rng) for c in cams[1:])], masks),
        "shared_shift": ([shift(c) for c in cams], masks),
        "occluded": (cams, [masks[0], occlude(masks[1]), masks[2]]),
        "mismatched": (cams, [masks[0], donor_mask, masks[2]]),
    }


def evaluate(cams, masks, truth):
    try:
        pred = fit_contours(cams, masks, truth["table_z"])
    except ValueError as exc:
        return {"accepted": False, "reason": str(exc)}
    delta = 1000 * np.subtract(pred["center_xy"], truth["center_xy"])
    metrics = dict(
        dx_mm=delta[0],
        xy_mm=np.linalg.norm(delta),
        top_mm=1000 * abs(pred["top_z"] - truth["top_z"]),
        size_mm=1000 * np.max(abs(np.subtract(pred["size_xy"], truth["size_xyz"][:2]))),
        residual_px=pred["residual_px"],
    )
    if pred["yaw_deg"] is not None and truth["yaw_deg"] is not None:
        metrics["yaw_deg"] = abs((pred["yaw_deg"] - truth["yaw_deg"] + 90.) % 180. - 90.)
    return {"accepted": True, "kind": pred["kind"], "metrics": metrics}


def summarize(rows):
    accepted = [r["metrics"] for r in rows if r["accepted"]]
    rejected = Counter(r["reason"] for r in rows if not r["accepted"])
    metrics = {}
    for name in sorted({k for row in accepted for k in row}):
        values = [row[name] for row in accepted if name in row]
        p50, p90, peak = np.percentile(values, [50, 90, 100])
        metrics[name] = dict(n=len(values), p50=p50, p90=p90, maximum=peak)
    return dict(total=len(rows), accepted=len(accepted), rejected=sum(rejected.values()),
                rejection_reasons=dict(rejected), metrics=metrics)


def run(root):
    rows = []
    for k, family in enumerate(FAMILIES):
        for i in range(6):
            name = f"{family}-{i:02d}"
            donor = f"{FAMILIES[(k + 1) % len(FAMILIES)]}-{(i + 1) % 6:02d}"
            path = root / "scenes" / name
            truth = json.loads((path / "truth.json").read_text())
            config = json.loads((path / "cameras.json").read_text())
            cams = [Camera(key, config[key]["focal"], np.asarray(config[key]["pose"])) for key in NAMES]
            masks = masks_for(path, "mask")
            wrong = masks_for(root / "scenes" / donor, "mask")[1]
            rng = np.random.default_rng([SEED, k, i])
            for case, (cameras, outlines) in variants(cams, masks, wrong, rng).items():
                for n in (2, 3):
                    row = dict(scene=name, views=n, case=case,
                               **evaluate(cameras[:n], outlines[:n], truth))
                    if case == "mismatched":
                        row["left_donor"] = donor
                    rows.append(row)
    summary = {case: {str(n): summarize([r for r in rows if r["case"] == case and r["views"] == n])
                      for n in (2, 3)} for case in CASES}
    return dict(seed=SEED, cameras=NAMES, split="independent rendered calibration masks, indices 0..5",
                settings={
                    "ideal": "Unmodified calibration views.",
                    "wrist_perturbed": "Each wrist translated 1 mm and rotated 0.25 degrees about its optical centre. "
                                       "Independent isotropic directions per wrist and scene. Nominal head.",
                    "shared_shift": "All estimated camera centres displaced +3 mm along world X, images unchanged.",
                    "occluded": "Erase leftmost quarter of the left-wrist outline bounding box.",
                    "mismatched": "Replace left-wrist mask with next family, next calibration index, "
                                  "keeping the original extrinsics. Every acceptance is a false acceptance.",
                    "metrics": "Accepted estimates only. Absolute errors except signed dx. Size is largest XY "
                               "dimension error. Residual is fit P90 per scene in approximate pixels. "
                               "No measurement is a robot execution or a proof of safe insertion.",
                }, summary=summary, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    report = run(args.root)
    save(args.root / "stress.json", report)
    print("case,views,accepted,rejected,xy_p90_mm,top_p90_mm,fit_residual_p90_px")
    for case, variants_by_count in report["summary"].items():
        for n, stats in variants_by_count.items():
            metrics = stats["metrics"]
            values = [round(metrics[k]["p90"], 3) if k in metrics else "-"
                      for k in ("xy_mm", "top_mm", "residual_px")]
            print(case, n, stats["accepted"], stats["rejected"], *values, sep=",")


if __name__ == "__main__":
    main()
