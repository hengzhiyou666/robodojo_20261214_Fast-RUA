"""Native DA3 pose-conditioned reconstruction into one world point cloud.

Keep the full official camera-scale alignment and exporter. Save PLY in
robot coordinates before GLB's centering/display transform. Optional masks
are applied after inference, never supplied to the network.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from rua_harness.vision.cameras import Camera
from rua_harness.vision.cloud import _plane_scale
from rua_harness.world import TABLE_Z
from .capture import load_rgb, masks_for, save
from .da3 import _calibration
from .estimate import ply
from .fusion import cloud_shape


def calibrated_inputs(cameras):
    if len(cameras) < 3:
        raise ValueError("Use at least three distinct optical centres for native pose alignment")
    k, ext = map(np.stack, zip(*map(_calibration, cameras)))
    centres = np.array([c.position for c in cameras])
    if np.linalg.matrix_rank(centres - centres[0], tol=.001) < 2:
        raise ValueError("Degenerate camera baseline")
    return k, ext


def check_output(result, cams, k, ext):
    """Require the upstream resize and camera alignment to match the inputs."""
    n, h, w = result.depth.shape
    if n != len(cams) or result.processed_images.shape != (n, h, w, 3) or result.conf.shape != (n, h, w):
        raise ValueError("Mismatched DA3 output grids")
    if not np.allclose(result.extrinsics[:, :3], ext[:, :3], atol=1e-5):
        raise ValueError("The native output is in an unexpected frame")
    views = []
    for i, cam in enumerate(cams):
        expected = np.diag([w/cam.width, h/cam.height, 1.]) @ k[i]
        if not np.allclose(expected, result.intrinsics[i], atol=.001):
            raise ValueError("Unexpected DA3 intrinsics after resize")
        views.append(Camera(cam.name, float(expected[0, 0]), cam.pose, w, h, k=result.intrinsics[i]))
    return views


def predict(model, images, cams):
    if len(images) != len(cams) or any(
        x.dtype != np.uint8 or x.shape != (cam.height, cam.width, 3) for x, cam in zip(images, cams)
    ):
        raise ValueError("Expected one calibrated RGB image per camera")
    k, ext = calibrated_inputs(cams)
    # Use the original model class here, never the mono-specific alignment override.
    result = model.inference(image=images, intrinsics=k.copy(), extrinsics=ext.copy(),
                             align_to_input_ext_scale=True, ref_view_strategy="first",
                             process_res=504, process_res_method="upper_bound_resize")
    return result, check_output(result, cams, k, ext)


def _load_model():
    from depth_anything_3.api import DepthAnything3
    from safetensors.torch import load_model
    model = DepthAnything3(model_name="da3-base").cuda().eval()
    path = Path(os.environ["RUA_DA3_ROOT"]) / "1_models/DA3-BASE/model.safetensors"
    load_model(model, str(path.resolve(strict=True)), strict=True, device=str(next(model.parameters()).device))
    return model


def project(result, mask=None, threshold=None, depth=None):
    """Use the very same back-projection as DA3's GLB export, without recentering."""
    from depth_anything_3.utils.export.glb import _depths_to_world_points_with_colors
    z = result.depth if depth is None else depth
    if mask is not None:
        z = np.where(mask, z, np.nan)
    xyz, rgb = _depths_to_world_points_with_colors(
        z, result.intrinsics, result.extrinsics, result.processed_images,
        result.conf if threshold is not None else None, threshold or 0.)
    return np.column_stack((xyz, rgb)).astype(np.float32)


def resized(folder, tag, result):
    h, w = result.depth.shape[1:]
    return np.stack([cv2.resize(x.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST_EXACT)
                     for x in masks_for(folder, tag)]).astype(bool)


def ablate(result, views, folder, threshold):
    """Keep exactly the same pixels for native and per-view scale comparison."""
    valid = np.isfinite(result.depth) & (result.depth > 0)
    if result.sky is not None:
        valid &= ~result.sky
    target = resized(folder, "guided", result) & valid
    support = resized(folder, "sam_table", result) & valid & ~target
    points = dict(native=project(result, resized(folder, "mask", result) & valid),
                  guided_native=project(result, target),
                  guided_kept=project(result, target, threshold=threshold))
    scales = []
    z = result.depth.copy()
    for i, cam in enumerate(views):
        if target[i].sum() < 50:
            scales.append(None)
            continue
        try:
            factor, *_ = _plane_scale(z[i], target[i], support[i], cam, TABLE_Z)
        except ValueError:
            scales.append(None)
        else:
            scales.append(factor)
            z[i] *= factor
    if all(x is not None for x in scales):
        points["guided_rescaled"] = project(result, target, depth=z)
        points["guided_common"] = project(result, target, depth=result.depth * np.median(scales))
    else:
        points.update(guided_rescaled=np.empty((0, 6), np.float32), guided_common=np.empty((0, 6), np.float32))
    return points, scales, target.sum(axis=(1, 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    root = parser.parse_args().root
    from depth_anything_3.utils.export.glb import export_to_glb, get_conf_thresh
    import torch
    torch.manual_seed(2067)
    np.random.seed(2067)
    cv2.setNumThreads(1)
    model = _load_model()
    rows = []
    for entry in json.loads((root / "manifest.json").read_text()):
        folder = root / "scenes" / entry["name"]
        cams, images = load_rgb(folder)
        begin = perf_counter()
        result, views = predict(model, images, cams)
        torch.cuda.synchronize()
        ms = 1000. * (perf_counter() - begin)
        threshold = get_conf_thresh(result, getattr(result, "sky_mask", None), 1.05, 40., 90.)
        # Full scene with default native confidence settings. No masks, no scale refit.
        world = project(result, threshold=threshold)
        ply(folder / "native_scene.ply", world)
        export_to_glb(result, str(folder), show_cameras=True, export_depth_vis=False)
        targets, scales, counts = ablate(result, views, folder, threshold)
        np.savez(folder / "native.npz", **targets)
        methods = {}
        for key, cloud in targets.items():
            ply(folder / (key + ".ply"), cloud)
            try:
                methods[key] = cloud_shape(cloud, TABLE_Z)
            except ValueError:
                methods[key] = None
        record = dict(name=folder.name, split=entry["split"], inference_ms=ms, threshold=threshold,
                      full_count=len(world), grid=result.depth.shape,
                      input_K=calibrated_inputs(cams)[0], input_world_to_camera=calibrated_inputs(cams)[1],
                      output_K=result.intrinsics, output_world_to_camera=result.extrinsics,
                      target_pixels=counts, per_view_scale=scales, methods=methods,
                      target_counts={k: len(v) for k, v in targets.items()})
        rows.append(record)
        save(folder / "native.json", record)
    save(root / "native.json", dict(rows=rows, device=torch.cuda.get_device_name(),
                                    peak_MiB=torch.cuda.max_memory_allocated() / 2**20))
    print("Finished", len(rows), "three-view native reconstructions")


if __name__ == "__main__":
    main()
