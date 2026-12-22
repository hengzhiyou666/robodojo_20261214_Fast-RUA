"""One-shot SAM3 click transfer on static, calibrated synthetic RGB observations.

From harness, after infer.py and sam_probe.py:
    .venvs/sam3/bin/python -IB experiments/multiview/sam_reproject.py --root OUTPUT

Only original nonempty SAM text masks may be anchors. A new mask cannot
bootstrap the next view. Neither object metadata nor renderer masks are read.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import shutil
import sys
from time import perf_counter

import numpy as np
from PIL import Image, ImageFilter

if __name__ == "__main__":
    harness = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(harness / part) for part in ("src", "experiments", "services")]

from multiview.sam_probe import CAMERAS
from rua_harness.vision.cameras import Camera
from rua_harness.world import TABLE_Z


@dataclass
class Frame:
    cam: Camera
    rgb: np.ndarray
    table: np.ndarray
    mask: np.ndarray
    depth: np.ndarray


def load(folder):
    def read(file):
        with Image.open(folder / file) as image:
            return np.array(image)

    config = json.loads((folder / "cameras.json").read_text())
    with np.load(folder / "depth.npz", allow_pickle=False) as data:
        single = data["single"]
    return [Frame(Camera(name, config[name]["focal"], np.asarray(config[name]["pose"])),
                  read(name + ".png"), read(name + "_sam_table.png") > 0,
                  read(name + "_sam.png") > 0, single[i])
            for i, name in enumerate(CAMERAS)]


def cloud(frame, mask):
    """Recover optical Z scale from nearby SAM support. Used for matching only."""
    valid = np.isfinite(frame.depth) & (frame.depth > 0)
    y, x = np.nonzero(mask & valid)
    if len(x) < 36:
        raise ValueError("too_few_depth_pixels")
    radius = max(32, int(np.hypot(np.ptp(x), np.ptp(y))))
    box = np.zeros_like(mask)
    box[max(0, y.min() - radius):y.max() + radius, max(0, x.min() - radius):x.max() + radius] = True
    v, u = np.nonzero(box & frame.table & ~mask & valid)
    if len(u) < 256:
        raise ValueError("insufficient_table")
    step = max(1, len(u) // 4096)
    u, v = u[::step], v[::step]
    plane = frame.cam.on_plane(np.column_stack((u, v)), TABLE_Z)
    ratios = frame.cam.project(plane)[1] / frame.depth[v, u]
    ratios = ratios[np.isfinite(ratios) & (ratios > 0)]
    if len(ratios) < 256:
        raise ValueError("invalid_table")
    scale = np.median(ratios)
    if np.percentile(np.abs(1 - scale / ratios), 90) > .15:
        raise ValueError("inconsistent_scale")
    rays = frame.cam.rays(np.column_stack((x, y)))
    distance = scale * frame.depth[y, x] / (rays @ frame.cam.axis)
    points = frame.cam.position + rays * distance[:, None]
    return points, y, x


def project(cam, xyz):
    uv, z = cam.project(xyz)
    x, y = np.rint(uv).astype(int).T
    ok = (z > 0) & (x >= 0) & (x < cam.width) & (y >= 0) & (y < cam.height)
    return ok, y[ok], x[ok]


def chroma(rgb):
    """Pixel chromaticity for cross-view checks under mild shading changes."""
    a = rgb.astype(np.float32)
    return a / np.maximum(a.sum(axis=-1, keepdims=True), 1)


def click(source, dest, sample):
    """Choose an actual surface pixel, never the centroid of a hole or thin outline."""
    points, v, u = sample
    ok, y, x = project(dest.cam, points)
    if ok.mean() < .65:
        raise ValueError("out_of_frame")
    v, u = v[ok], u[ok]
    difference = np.abs(chroma(source.rgb[v, u]) - chroma(dest.rgb[y, x])).sum(axis=-1)
    # Maximise distance from the source contour, preferring a nearby colour
    # match under parallax. Capped at 16 pixels for large regions.
    margin = np.zeros_like(source.mask, dtype=np.uint8)
    inner = source.mask.copy()
    for _ in range(16):
        if not inner.any():
            break
        margin += inner
        pad = np.pad(inner, 1)
        inner = (inner & pad[1:-1, :-2] & pad[1:-1, 2:] & pad[2:, 1:-1] & pad[:-2, 1:-1])
    eligible = difference <= .12
    if not eligible.any():
        raise ValueError("no_color_match")
    i = np.argmax(np.where(eligible, margin[v, u].astype(float) - 25 * difference, -np.inf))
    return [int(x[i]), int(y[i])]


def coverage(points, dest, mask):
    ok, y, x = project(dest.cam, points)
    # A 3 pixel tolerance for segmentation and calibration near an edge.
    padded = np.asarray(Image.fromarray(mask.astype(np.uint8)).filter(ImageFilter.MaxFilter(7)))
    return np.count_nonzero(padded[y, x]) / len(ok)


def match(engine, dest, anchors, record):
    source = max(anchors, key=lambda f: f.mask.sum())
    record["source"] = source.cam.name
    references = [(a, cloud(a, a.mask)) for a in anchors]
    seed = next(sample for a, sample in references if a is source)
    x, y = click(source, dest, seed)
    record["click_xy"] = [x, y]
    candidates = engine.by_prompt(engine.encode(dest.rgb), [[x, y]], [1], None, True, 3, .5)
    for mask, score in candidates:
        if not mask[y, x]:
            continue
        try:
            xyz = cloud(dest, mask)[0]
        except ValueError:
            continue
        c = np.median(chroma(dest.rgb[mask]), axis=0)
        if any(np.abs(c - np.median(chroma(a.rgb[a.mask]), axis=0)).sum() > .12 for a in anchors):
            continue
        overlap = min(min(coverage(p[0], dest, mask), coverage(xyz, a, a.mask)) for a, p in references)
        if overlap >= .5:
            record.update(score=score, min_coverage=overlap)
            return mask
    raise ValueError("no_consistent_candidate")


def process(engine, folder):
    frames = load(folder)
    anchors = [f for f in frames if f.mask.any()]
    for f in frames:
        name = f.cam.name
        out = folder / f"{name}_guided.png"
        record = dict(scene=folder.name, camera=name, status="original", elapsed_s=0.)
        if f.mask.any() or not anchors:
            if not anchors:
                record["status"] = "no_anchor"
            shutil.copyfile(folder / f"{name}_sam.png", out)
        else:
            start = perf_counter()
            try:
                mask = match(engine, f, anchors, record)
                record["status"] = "transferred"
            except ValueError as e:
                record.update(status="rejected", reason=str(e))
                mask = np.zeros_like(f.mask)
            record["elapsed_s"] = perf_counter() - start
            Image.fromarray(mask.astype(np.uint8) * 255).save(out)
        yield record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    root = parser.parse_args().root
    from sam3_server import DEFAULT_CHECKPOINT, Engine

    folders = sorted(p.parent for p in (root / "scenes").glob("*/cameras.json"))
    start = perf_counter()
    engine = Engine(DEFAULT_CHECKPOINT)
    loaded = perf_counter()
    rows = [r for folder in folders for r in process(engine, folder)]
    summary = {k: sum(r["status"] == k for r in rows)
               for k in ("original", "transferred", "rejected", "no_anchor")}
    summary.update(frames=len(rows), load_s=loaded - start, process_s=perf_counter() - loaded,
                   match_s=sum(r["elapsed_s"] for r in rows), **engine.memory())
    report = dict(summary=summary, anchor="largest original mask only for click, all originals checked",
                  depth="single", min_score=.5, min_coverage=.5, max_chroma_l1=.12, records=rows)
    (root / "sam_reproject.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
