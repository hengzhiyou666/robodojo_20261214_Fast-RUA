"""Isolate the effect of known camera conditioning with matched pixel grids.

The RGB-only arm gets K and world-to-camera poses AFTER its forward pass,
solely for the same official metric pose alignment and world reprojection.
No table fitting, ICP, contour fit or truth-dependent pixel selection here.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from itertools import permutations
from pathlib import Path

import cv2
import numpy as np

from .capture import cameras, image, load_rgb, save
from .fixtures import make_scene, render
from .estimate import ply
from .native import _load_model, calibrated_inputs, check_output, predict, project, resized
from .surface_score import distances


def consistency(result, masks):
    """Cross-view depth difference on projected target pixels, including self-occlusion."""
    if result.depth.shape != masks.shape:
        raise ValueError("Expected masks on native depth grid")
    _, h, w = masks.shape
    errors = []
    counts = []
    for i, j in permutations(range(len(masks)), 2):
        y, x = np.nonzero(masks[i] & np.isfinite(result.depth[i]) & (result.depth[i] > 0))
        xyz = (np.column_stack((x, y, np.ones(len(x)))) @ np.linalg.inv(result.intrinsics[i]).T
               * result.depth[i, y, x, None])
        ei = result.extrinsics[i]
        world = (xyz - ei[:3, 3]) @ ei[:3, :3]
        ej = result.extrinsics[j]
        target = world @ ej[:3, :3].T + ej[:3, 3]
        uvz = target @ result.intrinsics[j].T
        z = uvz[:, 2]
        u, v = np.rint(uvz[:, :2] / np.maximum(1e-6, z[:, None])).astype(int).T
        good = (z > 0) & (u >= 0) & (v >= 0) & (u < w) & (v < h)
        xx, yy = u[good], v[good]
        other = result.depth[j, yy, xx]
        valid = masks[j, yy, xx] & (other > 0) & np.isfinite(other)
        errors.extend(np.abs(other[valid] - z[good][valid]) * 1000.)
        counts.append((len(x), int(valid.sum())))
    source, overlap = np.sum(counts, axis=0)
    return dict(median_mm=float(np.median(errors)) if errors else None,
                within_3mm=float(np.sum(np.asarray(errors) <= 3.) / max(1, source)),
                overlap=float(overlap / max(1, source)))


def control(model, images, cams):
    import torch
    k, ext = calibrated_inputs(cams)
    pred = model.inference(image=images, ref_view_strategy="first", process_res=504,
                           process_res_method="upper_bound_resize")
    h, w = pred.depth.shape[1:]
    for i, c in enumerate(cams):
        k[i, 0] *= w / c.width
        k[i, 1] *= h / c.height
    return model._align_to_input_extrinsics_intrinsics(
        torch.from_numpy(ext), torch.from_numpy(k), pred, align_to_input_ext_scale=True)


def three_intrinsics(model, root):
    """Extra calibration fixture with three different focal lengths, outside main counts."""
    cams = cameras([0., 0., .790], .27)
    cams[1] = replace(cams[1], focal=362.)
    cams[2] = replace(cams[2], focal=426.)
    scene = make_scene("tray", 0)
    # Point the virtual pair at a 40 mm grid as in the main captures.
    aimed = cameras([*(np.round(np.array(scene["center_xy"]) / .04) * .04), .790], .27)
    cams = [replace(c, pose=pose.pose) for c, pose in zip(cams, aimed)]
    images = [render(scene, c)[0] for c in cams]
    folder = root / "three-intrinsics"
    folder.mkdir(exist_ok=True)
    for c, rgb in zip(cams, images):
        image(folder / (c.name + ".png"), rgb[:, :, ::-1])
    result, _ = predict(model, images, cams)
    cloud = project(result)
    ply(folder / "world.ply", cloud)
    k, e = calibrated_inputs(cams)
    save(folder / "record.json", dict(K=k, world_to_camera=e, output_K=result.intrinsics,
                                     output_E=result.extrinsics, points=len(cloud), grid=result.depth.shape))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    root = parser.parse_args().root
    import torch
    torch.manual_seed(2067)
    np.random.seed(2067)
    model = _load_model()
    three_intrinsics(model, root)
    rows = []
    for entry in json.loads((root / "manifest.json").read_text()):
        if entry["split"] != "test":
            continue
        folder = root / "scenes" / entry["name"]
        cams, rgb = load_rgb(folder)
        conditioned, _ = predict(model, rgb, cams)
        plain = control(model, rgb, cams)
        check_output(plain, cams, *calibrated_inputs(cams))
        masks = resized(folder, "guided", conditioned)
        if np.any(masks.sum(axis=(1, 2)) < 50):
            continue
        row = dict(name=folder.name)
        clouds = {}
        for tag, result in (("rgb", plain), ("pose", conditioned)):
            row[tag] = consistency(result, masks)
            clouds[tag] = project(result, masks)
        # Evaluate both predictions against a common shape only after both are fixed.
        truth = json.loads((folder / "truth.json").read_text())
        for tag, pts in clouds.items():
            row[tag]["surface_p90_mm"] = float(np.percentile(distances(truth, pts[:, :3]), 90) * 1000.)
        rows.append(row)
    summary = {}
    for tag in ("pose", "rgb"):
        summary[tag] = {k: float(np.median([r[tag][k] for r in rows if r[tag][k] is not None]))
                        for k in rows[0][tag]}
    save(root / "condition.json", dict(n=len(rows), median=summary, rows=rows))
    print("Paired scenes", len(rows), summary)


if __name__ == "__main__":
    main()
