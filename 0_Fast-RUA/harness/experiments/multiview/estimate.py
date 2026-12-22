"""Blinded measurement stage for cached synchronized observations. No reference geometry."""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from rua_harness.world import TABLE_Z

from . import baseline
from .capture import NAMES, load_rgb, masks_for, save
from .fusion import EMPTY, PAIRS, choose_fit, cloud_shape, fit_views, fuse, reconstruct
from .icp import register
from .infer import MODES
from .opening import refine_opening


def ply(path, points):
    vertices = np.empty(len(points), dtype=[("xyz", "<f4", 3), ("rgb", "u1", 3)])
    vertices["xyz"] = points[:, :3]
    vertices["rgb"] = points[:, 3:].round().clip(0, 255)
    with path.open("wb") as f:
        f.write(("ply\nformat binary_little_endian 1.0\ncomment world XYZ metres\n"
                 f"element vertex {len(vertices)}\nproperty float x\nproperty float y\nproperty float z\n"
                 "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n").encode("ascii"))
        vertices.tofile(f)


def measure(cams, images, masks, supports, depths, table_z=TABLE_Z):
    """No fallback to an oracle mask, dimension or orientation when a view is missing."""
    methods, clouds, issues, timings = {}, {}, {}, {}
    meta = dict(methods=methods, errors=issues, ms=timings)

    def attempt(name, fn, *args, **kwargs):
        start = perf_counter()
        try:
            return fn(*args, **kwargs)
        except (ValueError, np.linalg.LinAlgError) as exc:
            issues[name] = str(exc)
        finally:
            timings[name] = 1000. * (perf_counter() - start)

    start = perf_counter()
    methods["hull"], methods["placement"], meta["baseline"] = baseline.measure(
        cams, images, masks, supports, depths["single"], table_z)
    timings["baseline"] = 1000. * (perf_counter() - start)
    fits = {key: attempt(key, fit_views, cams, images, masks, ids, table_z)
            for key, ids in PAIRS.items()}
    methods.update(fits)
    methods["economy"] = choose_fit(fits, economical=True)
    meta["economy_extra_view"] = methods["economy"] is not fits["head_right"] or (
        fits["head_right"] is None or fits["head_right"]["residual_px"] > 1.5)
    outer = choose_fit(fits)
    methods["outer"] = outer
    per_mode = {}
    meta["depth"] = {}
    for mode, ids in MODES.items():
        observations = {}
        for i, relative in zip(ids, depths[mode], strict=True):
            key = f"{mode}.{NAMES[i]}"
            cloud = attempt(key, reconstruct, cams[i], images[i], masks[i], supports[i], relative, table_z)
            if cloud is not None:
                observations[i] = cloud
                meta["depth"][key] = dict(samples=len(cloud.points), scale=cloud.scale,
                                          p90_mm=cloud.p90_mm, sample_mm=cloud.sample_mm)
        per_mode[mode] = observations

    def collect(key, sources, ids, *, clip=False):
        if not all(i in sources for i in ids):
            issues[key] = "Missing view or metric support"
            return EMPTY
        if len(ids) == 1:
            return sources[ids[0]].points
        projection = ([cams[i] for i in ids], [masks[i] for i in ids]) if clip else None
        points = attempt(key, fuse, [sources[i] for i in ids], clip=projection)
        return points if points is not None else EMPTY

    single = per_mode["single"]
    for i, name in enumerate(NAMES):
        clouds[name] = collect(name, single, [i])
    clouds["fused"] = collect("fused", single, MODES["single"])
    for mode in ("joint", "wrists", "head_right"):
        key = "joint" if mode == "joint" else f"joint_{mode}"
        clouds[key] = collect(key, per_mode[mode], MODES[mode])
    clouds["independent_wrists"] = collect("independent_wrists", single, (1, 2))
    clouds["icp"] = EMPTY
    if 1 in single and 2 in single:
        t = perf_counter()
        moved, meta["icp"] = register(single[2].points[:, :3], single[1].points[:, :3])
        timings["register"] = (perf_counter() - t) * 1000.
        corrected = replace(single[1], points=np.column_stack((moved, single[1].points[:, 3:])))
        clouds["icp"] = collect("icp", {1: corrected, 2: single[2]}, (1, 2))
    for key in clouds:
        methods[key] = attempt("readout." + key, cloud_shape, clouds[key], table_z)
    # Silhouette-supported fusion. Use the more accurate tangent model for
    # the OUTER envelope. Do not snap observed surfaces to this model.
    methods["hybrid"] = None
    clouds["hybrid"] = EMPTY
    if outer is not None:
        ids = outer["views"]
        clouds["hybrid"] = collect("hybrid", per_mode["joint"], ids, clip=True)
        if len(clouds["hybrid"]):
            bottom = np.min(clouds["hybrid"][:, 2])
            top = np.percentile(clouds["hybrid"][:, 2], 98)
            disagreement = abs(top - outer["top_z"])
            meta["hybrid_check"] = dict(lowest_z=bottom, top_delta_mm=1000. * disagreement)
            # This coarse inconsistency check screens mismatched observations,
            # not release tolerance. Keep raw rejected data for diagnostics.
            if disagreement > .020 or top <= table_z:
                issues["hybrid"] = "Depth disagrees with outer silhouette"
            else:
                opening = None
                if 1 in ids and 2 in ids:
                    pts = [per_mode["joint"][i].points[:, :3] for i in (1, 2)]
                    opening = attempt("opening", refine_opening, cams[1:], images[1:], masks[1:],
                                      pts, outer, table_z)
                    no_depth = attempt("opening_rgb", refine_opening, cams[1:], images[1:], masks[1:],
                                       [EMPTY[:, :3]] * 2, outer, table_z)
                    methods["rgb_edges"] = dict(outer, opening=no_depth)
                methods["hybrid"] = dict(outer, opening=opening)
    else:
        issues["hybrid"] = "No consistent cross-view outer envelope"
    meta["points"] = {key: len(p) for key, p in clouds.items()}
    return meta, clouds


def run(args):
    folder, guided = args
    cv2.setNumThreads(1)
    cams, images = load_rgb(folder)
    with np.load(folder / "depth.npz", allow_pickle=False) as data:
        depths = dict(data)
    sources = [("render", "mask", "table"), ("sam", "sam", "sam_table")]
    if guided:
        sources.append(("guided", "guided", "sam_table"))
    results, all_clouds = {}, {}
    for name, label, table in sources:
        masks, supports = masks_for(folder, label), masks_for(folder, table)
        prefix = "" if name == "render" else name + "_"
        # Guided masks only fill omissions. An identical input need not be evaluated twice.
        if name == "guided" and all(np.array_equal(x, y) for x, y in zip(masks, text_masks)):
            results[name] = results["sam"]
        else:
            results[name], clouds = measure(cams, images, masks, supports, depths)
        if name == "sam":
            text_masks = masks
        for key, p in clouds.items():
            all_clouds[prefix + key] = p
            ply(folder / f"{prefix}{key}.ply", p)
    np.savez(folder / "clouds.npz", **all_clouds)
    save(folder / "estimates.json", results)
    return folder.name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--guided", action="store_true")
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    manifest = json.loads((args.root / "manifest.json").read_text())
    jobs = [(args.root / "scenes" / row["name"], args.guided) for row in manifest]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for n, name in enumerate(pool.map(run, jobs), 1):
            if n % 10 == 0:
                print(n, name, flush=True)


if __name__ == "__main__":
    main()
