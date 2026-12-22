"""Evaluate bounded SAM3 retries on a prior independent synthetic capture.

From harness:
    .venvs/sam3/bin/python -IB experiments/multiview/crop_probe.py --root SOURCE --output NEW

Use the noun and confidence threshold from sam_probe.json. Read rendered
silhouettes only for scoring, never to choose crops, prompts or predictions.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from PIL import Image

if __name__ == "__main__":
    harness = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(harness / part) for part in ("src", "services")]

from rua_harness.vision.sam3_client import Segment
from rua_harness.vision.sam_recovery import recover_text


# Each is absent from all eight synthetic shape families. Cycle independently
# of the rendered class, one negative per held-out scene.
ABSENT = ("scissors", "fork", "basketball", "mug with handle")


def read(path, mode="L"):
    with Image.open(path) as im:
        return np.asarray(im.convert(mode))


def predict(engine, rgb, prompt, threshold):
    calls = 0

    def segment(crop, *, text, min_score, max_masks):
        nonlocal calls
        calls += 1
        masks = engine.by_text(engine.encode(crop), text, max_masks=max_masks, min_score=min_score)
        # The recovery filter derives bounds and area from pixels.
        return [Segment(mask, score, (0, 0, 0, 0)) for mask, score in masks]

    t0 = time.perf_counter()
    found = recover_text(rgb, prompt, segment, min_score=threshold)
    elapsed = time.perf_counter() - t0
    return found, calls, elapsed


def iou(mask, truth):
    return int((mask & truth).sum()) / max(1, int((mask | truth).sum()))


def run_frame(engine, root, output, row, threshold):
    scene, camera = row["scene"], row["camera"]
    folder = Path("scenes") / scene
    dest = output / folder / (camera + "_recovered.png")
    dest.parent.mkdir(exist_ok=True, parents=True)
    raw = root / folder / (camera + "_sam.png")
    mask = read(raw) > 0
    if int(mask.sum()) != row["target_pixels"]:
        raise ValueError(f"Original SAM3 output does not match metadata for {raw}")
    had_mask = bool(mask.any())
    calls, elapsed, found = 0, 0., []
    if had_mask:
        shutil.copyfile(raw, dest)
    else:
        rgb = read(root / folder / (camera + ".png"), "RGB")
        found, calls, elapsed = predict(engine, rgb, row["prompt"], threshold)
        if found:
            mask = found[0].mask
        Image.fromarray(mask.astype(np.uint8)*255).save(dest)

    truth = read(root / folder / (camera + "_mask.png")) > 0
    return dict(scene=scene, camera=camera, holdout=int(scene.rsplit("-", 1)[1]) >= 6,
                prompt=row["prompt"], had_mask=had_mask, pixels=int(mask.sum()),
                score=found[0].score if found else row["score"], iou=iou(mask, truth),
                crop_ious=[iou(f.mask, truth) for f in found], calls=calls, extra_s=elapsed)


def absent_trials(engine, root, records, threshold):
    scenes = sorted({r["scene"] for r in records if r["holdout"]})
    cameras = sorted({r["camera"] for r in records})
    for i, scene in enumerate(scenes):
        cam, text = cameras[i % len(cameras)], ABSENT[i % len(ABSENT)]
        rgb = read(root / "scenes" / scene / (cam + ".png"), "RGB")
        raw = engine.by_text(engine.encode(rgb), text, min_score=threshold, max_masks=1)
        found, calls, elapsed = ([], 0, 0.) if raw else predict(engine, rgb, text, threshold)
        yield dict(scene=scene, camera=cam, prompt=text, raw_fp=bool(raw), crop_fp=bool(found),
                   calls=calls, extra_s=elapsed)


def summary(records):
    retries = [r for r in records if not r["had_mask"]]
    added = [r for r in retries if r["pixels"]]
    times = [r["extra_s"] for r in retries]
    return dict(frames=len(records), raw_nonempty=len(records)-len(retries),
                retried=len(retries), additional_masks=len(added),
                additional_iou50=sum(r["iou"] >= .50 for r in added),
                additional_iou80=sum(r["iou"] >= .80 for r in added),
                top1_false_positives=sum(r["iou"] < .50 for r in added),
                all_false_positives=sum(v < .50 for r in added for v in r["crop_ious"]),
                final_iou50=sum(r["iou"] >= .50 for r in records),
                total_calls=sum(r["calls"] for r in retries),
                median_retry_s=float(np.median(times)) if times else None,
                p90_retry_s=float(np.percentile(times, 90)) if times else None,
                mean_extra_per_frame_s=sum(times)/max(1, len(records)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root, output = args.root.resolve(), args.output.resolve()
    if output == root or root in output.parents:
        parser.error("Specify an output folder outside the original capture")
    prior = json.loads((root / "sam_probe.json").read_text())
    threshold = prior["target_threshold"]
    from sam3_server import DEFAULT_CHECKPOINT, Engine

    start = time.perf_counter()
    engine = Engine(DEFAULT_CHECKPOINT)
    load_s = time.perf_counter() - start
    records = [run_frame(engine, root, output, row, threshold) for row in prior["records"]]
    overall = summary(records)
    print(json.dumps(overall), flush=True)
    cameras = sorted({r["camera"] for r in records})
    negatives = list(absent_trials(engine, root, records, threshold))
    neg = dict(trials=len(negatives), raw_fp=sum(r["raw_fp"] for r in negatives),
               additional_fp=sum(r["crop_fp"] for r in negatives),
               total_calls=sum(r["calls"] for r in negatives))
    report = dict(model=Path(DEFAULT_CHECKPOINT).name, gpu=engine.gpu_name, model_load_s=load_s,
                  target_threshold=threshold, selection="Top score on accepted masks, full frame first",
                  summary=overall, negative_summary=neg,
                  by_camera={c: summary([r for r in records if r["camera"] == c]) for c in cameras},
                  calibration=summary([r for r in records if not r["holdout"]]),
                  holdout=summary([r for r in records if r["holdout"]]),
                  memory=engine.memory(), records=records, negatives=negatives)
    (output / "crop_probe.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(neg))


if __name__ == "__main__":
    main()
