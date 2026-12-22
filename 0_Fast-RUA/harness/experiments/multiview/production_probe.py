"""Replay held-out synthetic frames through Scene.measure, using at most one wrist.

Both protocols use the best independent text prediction per image. The crop
protocol retries only empty masks. No guided mask, additional camera, depth,
reference shape, class, or target position is supplied to Scene.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from rua_harness.errors import Refused
from rua_harness.motion.rig import ROBODOJO
from rua_harness.vision.scene import Scene, View

from .capture import save
from .one_wrist import _frame, select_wrist
from .score import errors, stats


MODES = ("baseline", "refined", "refined_crop")
METRICS = ("xy_mm", "z_mm", "size_mm", "yaw_deg")


def _measure(frames, refine, events):
    """Use fresh identifiers and scene memory for every trial."""
    offline = SimpleNamespace(health=lambda: {"ok": True}, close=lambda: None)
    with closing(Scene("", client=offline, log=events.append,
                       oblique_views=True, refine_oblique=refine)) as scene:
        scene.bind(SimpleNamespace(scene=scene, snap=SimpleNamespace(seq=1, step=0), rig=ROBODOJO))
        views, masks = {}, []
        for camera, image, mask in frames:
            view = View(camera.name, 1, camera, image, arms={}, _robot=np.zeros_like(mask))
            views[camera.name] = view
            # As in baseline._register, the offline comparison starts after
            # segmentation and feeds masks of equal confidence to all runs.
            masks.append(scene.register(view, mask, "object", 1., {}))
        scene._views = 1, views
        return scene.measure(masks, cams=list(views))


def trial(read, *, refine):
    """The head determines whether and where to look before any wrist is read."""
    head = read("head")
    side = select_wrist(head[0], head[2])
    row = dict(chosen=side, estimate=None, refined=False, failure=None, warning=None)
    if side is None:
        return dict(row, failure="missing_head" if not head[2].any() else "small_head")
    wrist = read(side)
    if wrist[0].name != side:
        raise ValueError("Incorrect wrist frame")
    if not wrist[2].any():
        return dict(row, failure="missing_wrist")
    events = []
    try:
        thing = _measure((head, wrist), refine, events)
    except Refused as exc:
        return dict(row, failure="refused", detail=str(exc))
    row.update(refined=any(e.get("kind") == "oblique_refined" for e in events),
               warning=thing.warning, views=thing.views)
    if not thing.found:
        return dict(row, failure="missing_object", detail=thing.why_missing)
    if set(thing.views) != {"head", side}:
        return dict(row, failure="single_view_fallback")
    if thing.err_mm is None or not np.isfinite([*thing.center, thing.top, *thing.size, thing.err_mm]).all():
        return dict(row, failure="invalid_measurement")
    yaw = None if thing.grip_yaw is None else thing.grip_yaw % 180. - 90.
    row["estimate"] = dict(center_xy=thing.center[:2], size_xy=thing.size[:2], top_z=thing.top,
                           yaw_deg=yaw, uncertainty_mm=thing.err_mm)
    return row


def replay(folder, crop):
    config = json.loads((folder / "cameras.json").read_text())
    recovered, retried = [], []

    def read(name):
        return _frame(folder, config, name)

    def with_crop(name):
        camera, image, mask = read(name)
        path = crop / "scenes" / folder.name / f"{name}_recovered.png"
        new = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if new is None or new.shape != mask.shape:
            raise ValueError(f"Missing or invalid mask at {path}")
        new = new > 127
        if mask.any():
            if not np.array_equal(mask, new):
                raise ValueError(f"Crop changed a pre-existing detection at {path}")
        else:
            retried.append(name)
            if new.any():
                recovered.append(name)
        return camera, image, new

    results = dict(baseline=trial(read, refine=False), refined=trial(read, refine=True),
                   refined_crop=trial(with_crop, refine=True))
    return dict(name=folder.name, results=results, recovered=recovered, retried=retried)


def _summary(rows, mode, *, split_warnings=False):
    trials = {r["name"]: r["results"][mode] for r in rows}

    def metrics(accepted):
        worst = {n: max(t["errors"]["xy_mm"], t["errors"]["z_mm"]) for n, t in accepted.items()}
        return dict(returned=len(accepted), both_3mm=sum(x <= 3 for x in worst.values()),
                    both_5mm=sum(x <= 5 for x in worst.values()), over_5mm=[n for n, x in worst.items() if x > 5],
                    **{m: stats(t["errors"].get(m) for t in accepted.values()) for m in METRICS})

    accepted = {n: t for n, t in trials.items() if t["errors"]}
    result = dict(total=len(trials), refined=sum(t["refined"] for t in trials.values()),
                  warnings=sum(bool(t["warning"]) for t in accepted.values()),
                  failures=dict(Counter(t["failure"] for t in trials.values() if t["failure"])),
                  **metrics(accepted))
    if split_warnings:
        result.update(warned=metrics({n: t for n, t in accepted.items() if t["warning"]}),
                      clear=metrics({n: t for n, t in accepted.items() if not t["warning"]}))
    return result


def score(rows, root):
    """Open reference geometry only once every estimate is final."""
    for row in rows:
        truth = json.loads((root / "scenes" / row["name"] / "truth.json").read_text())
        for t in row["results"].values():
            t["errors"] = errors(truth, t["estimate"])
    common = [r for r in rows if all(r["results"][m]["errors"] for m in MODES)]
    changed = {}
    for metric in METRICS:
        diffs = [r["results"]["refined"]["errors"][metric] - r["results"]["baseline"]["errors"][metric]
                 for r in common if all(metric in r["results"][m]["errors"] for m in MODES)]
        changed[metric] = dict(improved=sum(d < -1e-8 for d in diffs), worse=sum(d > 1e-8 for d in diffs),
                               unchanged=sum(abs(d) <= 1e-8 for d in diffs))
    return dict(all={m: _summary(rows, m, split_warnings=True) for m in MODES},
                common={m: _summary(common, m) for m in MODES},
                paired_change=changed, retry_frames=sum(len(r["retried"]) for r in rows),
                recovered_frames=sum(len(r["recovered"]) for r in rows),
                recovered_scenes=[r["name"] for r in rows if r["recovered"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "crop", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    manifest = json.loads((args.root / "manifest.json").read_text())
    names = [entry["name"] for entry in manifest if entry["split"] == "test"]
    if not names or len(set(names)) != len(names):
        raise ValueError("Missing or duplicate held-out captures")
    rows = [replay(args.root / "scenes" / name, args.crop) for name in names]
    report = score(rows, args.root)
    args.output.mkdir(parents=True, exist_ok=True)
    save(args.output / "production.json", dict(summary=report, rows=rows))
    print(json.dumps(report, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
