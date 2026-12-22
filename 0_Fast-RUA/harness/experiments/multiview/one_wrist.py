"""Minimal offline route. Read one wrist's original SAM3 mask, never a transferred mask.

The optional fixed camera is used for its silhouette only. The other arm is
not inspected. DA3 and point-cloud fusion are unnecessary in the outline path.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from rua_harness.vision import hull
from rua_harness.vision.cameras import Camera
from rua_harness.world import TABLE_Z

from .capture import save
from .fusion import cloud_shape, fit_views, reconstruct
from .score import errors, stats


def select_wrist(head, head_mask):
    """A coarse head-only pointing heuristic for this diagnostic, not a reachability check."""
    y, x = np.nonzero(head_mask)
    if len(x) < 50:
        return None
    return "left_wrist" if x.mean() < head.cx else "right_wrist"


def quick_measure(head, wrist):
    """Stationary, table-supported exterior only. No reliable cavity or insertion claim."""
    cameras, images, masks = zip(head, wrist)
    if cameras[0].name != "head" or cameras[1].name not in ("left_wrist", "right_wrist"):
        raise ValueError("Expected the fixed camera and one wrist")
    result = fit_views(cameras, images, masks, (0, 1), TABLE_Z)
    result.update(views=[c.name for c in cameras], opening=None)
    return result


def _frame(folder, config, name):
    cam = Camera(name, config[name]["focal"], np.asarray(config[name]["pose"]))
    image = cv2.cvtColor(cv2.imread(str(folder / f"{name}.png")), cv2.COLOR_BGR2RGB)
    mask = cv2.imread(str(folder / f"{name}_sam.png"), cv2.IMREAD_GRAYSCALE) > 127
    return cam, image, mask


def measure_selected(head, get_wrist):
    """Request at most one wrist after looking at the fixed view."""
    arm = select_wrist(head[0], head[2])
    if arm is None:
        raise ValueError("No usable fixed-camera outline")
    wrist = get_wrist(arm)
    if wrist[0].name != arm:
        raise ValueError("Wrong wrist frame")
    return quick_measure(head, wrist)


def replay_quick(folder):
    config = json.loads((folder / "cameras.json").read_text())
    head = _frame(folder, config, "head")
    try:
        result = measure_selected(head, lambda arm: _frame(folder, config, arm))
        return dict(name=folder.name, estimate=result, reason=None)
    except ValueError as exc:
        return dict(name=folder.name, estimate=None, reason=str(exc))


def _single(frame, height=None):
    camera, _, mask = frame
    shape = hull.single(hull.Sight(camera.name, camera, mask), TABLE_Z, height=height)
    if not shape.ok:
        raise ValueError("Single silhouette unresolved")
    return dict(center_xy=shape.center[:2], size_xy=shape.size[:2], top_z=shape.top, yaw_deg=shape.yaw)


def evaluate(folder):
    cfg = json.loads((folder / "cameras.json").read_text())
    head = _frame(folder, cfg, "head")
    chosen = select_wrist(head[0], head[2])
    result = dict(name=folder.name, chosen=chosen, methods={}, reasons={}, fit_ms={})

    def trial(label, fn, *args):
        try:
            return fn(*args)
        except ValueError as exc:
            result["reasons"][label] = str(exc)
            return None

    # Each fixed arm is evaluated independently. The side assignment above
    # is made before either wrist image is loaded and cannot pick the better fit.
    with np.load(folder / "depth.npz", allow_pickle=False) as data:
        single_depths = data["single"]
    for i, side in enumerate(("left_wrist", "right_wrist"), 1):
        wrist = _frame(folder, cfg, side)
        start = perf_counter()
        methods = {"head_outline": trial(side + ".head", quick_measure, head, wrist)}
        result["fit_ms"][side] = 1000. * (perf_counter() - start)
        methods["single_outline"] = trial(side + ".single", _single, wrist)
        support = cv2.imread(str(folder / f"{side}_sam_table.png"), cv2.IMREAD_GRAYSCALE) > 127
        cloud = trial(side + ".depth", reconstruct, *wrist, support, single_depths[i], TABLE_Z)
        methods["single_depth"] = methods["depth_height_outline"] = None
        if cloud is not None:
            methods["single_depth"] = trial(side + ".points", cloud_shape, cloud.points, TABLE_Z)
            if methods["single_depth"]:
                height = methods["single_depth"]["top_z"] - TABLE_Z
                methods["depth_height_outline"] = trial(side + ".height", _single, wrist, height)
        result["methods"][side] = methods
    result["methods"]["assigned"] = (result["methods"][chosen] if chosen else
                                      dict.fromkeys(result["methods"]["right_wrist"]))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--quick-only", action="store_true", help="No depth, second wrist or reference geometry")
    opts = parser.parse_args()
    root = opts.root
    cv2.setNumThreads(1)
    entries = json.loads((root / "manifest.json").read_text())
    if opts.quick_only:
        quick = [replay_quick(root / "scenes" / entry["name"]) for entry in entries]
        save(root / "quick.json", quick)
        print(sum(r["estimate"] is not None for r in quick), "estimates from", len(quick), "scenes")
        return
    rows = [dict(evaluate(root / "scenes" / item["name"]), split=item["split"]) for item in entries]
    for row in rows:
        gt = json.loads((root / "scenes" / row["name"] / "truth.json").read_text())
        row["errors"] = {arm: {key: errors(gt, estimate) for key, estimate in methods.items()}
                         for arm, methods in row["methods"].items()}
    summary = {}
    for arm, methods in rows[0]["methods"].items():
        summary[arm] = {}
        for key in methods:
            e = [row["errors"][arm][key] for row in rows if row["split"] == "test"]
            summary[arm][key] = dict(total=len(e), returned=sum(bool(v) for v in e),
                                     xy_mm=stats(v.get("xy_mm") for v in e), z_mm=stats(v.get("z_mm") for v in e),
                                     both_3mm=sum(bool(v) and max(v["xy_mm"], v["z_mm"]) <= 3 for v in e),
                                     both_5mm=sum(bool(v) and max(v["xy_mm"], v["z_mm"]) <= 5 for v in e))
    save(root / "one-wrist.json", dict(test=summary, rows=rows))
    for side, methods in summary.items():
        for key, result in methods.items():
            print(side, key, result["returned"], result["both_3mm"], result["both_5mm"],
                  round(result["xy_mm"]["p90"], 3), round(result["z_mm"]["p90"], 3))


if __name__ == "__main__":
    main()
