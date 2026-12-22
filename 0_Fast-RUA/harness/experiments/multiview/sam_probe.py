"""Offline, text-only SAM3 masks on synthetic RGB frames.

From harness:
    .venvs/sam3/bin/python -IB experiments/multiview/sam_probe.py --root OUTPUT

The requested noun is supplied like a user instruction. No image-derived
hint, object position, rendered mask, depth or calibration is supplied to
SAM. This deliberately measures selection errors as well as segmentation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image


PROMPTS = {
    "box": "rectangular block", "cylinder": "cylinder", "thin": "thin rectangular object",
    "bowl": "bowl", "tray": "rectangular tray", "socket": "round container",
    "ring": "ring", "rod": "rod",
}
CAMERAS = ("head", "left_wrist", "right_wrist")
SUPPORT = ("tabletop", "floor")
TEXT_MIN = .25  # vision.scene.TEXT_MIN_SCORE
SUPPORT_MIN = .10  # xpl.rim_vision.rgb_scene


def paths(root):
    for family, prompt in PROMPTS.items():
        for index in range(10):
            for cam in CAMERAS:
                yield root / "scenes" / f"{family}-{index:02d}" / f"{cam}.png", prompt


def segment(engine, rgb, prompt):
    """One image encoding. Never borrow a mask or a detection across cameras."""
    t0 = time.perf_counter()
    picture = engine.encode(rgb)
    matches = engine.by_text(picture, prompt, max_masks=1, min_score=TEXT_MIN)
    target, score = matches[0] if matches else (np.zeros(rgb.shape[:2], dtype=bool), None)
    t1 = time.perf_counter()
    # Mirror the tabletop/floor fallback in xpl.rim_vision.rgb_scene.
    surface = np.zeros_like(target)
    support_prompt = None
    for word in SUPPORT:
        candidate = np.zeros_like(target)
        for mask, _ in engine.by_text(picture, word, max_masks=8, min_score=SUPPORT_MIN):
            candidate |= mask
        candidate &= ~target
        if np.count_nonzero(candidate) >= 256:
            surface, support_prompt = candidate, word
            break
    t2 = time.perf_counter()
    info = dict(prompt=prompt, score=score, support_prompt=support_prompt,
                target_pixels=int(target.sum()), support_pixels=int(surface.sum()),
                encode_and_target_s=t1 - t0, support_s=t2 - t1, elapsed_s=t2 - t0)
    return target, surface, info


def run_frame(engine, path, prompt):
    with Image.open(path) as im:
        rgb = np.asarray(im.convert("RGB"))
    target, surface, info = segment(engine, rgb, prompt)
    for suffix, mask in (("_sam", target), ("_sam_table", surface)):
        Image.fromarray(mask.astype(np.uint8) * 255).save(path.with_stem(path.stem + suffix))
    return dict(scene=path.parent.name, camera=path.stem, **info)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    args = parser.parse_args()
    frames = list(paths(args.root))
    for path, _ in frames:
        if not path.is_file():
            raise FileNotFoundError(path)
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "services"))
    from sam3_server import DEFAULT_CHECKPOINT, Engine

    start = time.perf_counter()
    engine = Engine(DEFAULT_CHECKPOINT)
    load_s = time.perf_counter() - start
    records = [run_frame(engine, path, prompt) for path, prompt in frames]
    timing = np.asarray([row["elapsed_s"] for row in records])
    summary = dict(frames=len(records), with_target=sum(r["target_pixels"] > 0 for r in records),
                   with_table=sum(r["support_pixels"] > 0 for r in records),
                   with_both=sum(bool(r["target_pixels"] and r["support_pixels"]) for r in records),
                   model_load_s=load_s, mean_s=float(timing.mean()), median_s=float(np.median(timing)),
                   p90_s=float(np.percentile(timing, 90)), **engine.memory())
    report = dict(summary=summary, model=Path(DEFAULT_CHECKPOINT).name, gpu=engine.gpu_name,
                  selection="known shape noun, highest-scoring instance in each RGB independently",
                  prompts=PROMPTS, target_threshold=TEXT_MIN, support_threshold=SUPPORT_MIN,
                  support_order=SUPPORT, support_min_pixels=256, records=records)
    (args.root / "sam_probe.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
