"""Independent scoring pass. This is the only numeric evaluation step that opens labels."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .capture import NAMES, load_rgb, masks_for, save
from .uncertainty import bounds, calibrate, coverage, proxies

FIELDS = ("xy_mm", "z_mm", "size_mm", "yaw_deg", "opening_xy_mm", "opening_size_mm", "floor_mm")


def errors(gt, est):
    """Measure center distance, absolute top error and worst side length error."""
    if est is None:
        return {}
    out = dict(xy_mm=1000. * np.linalg.norm(np.subtract(gt["center_xy"], est["center_xy"])),
               z_mm=1000. * abs(gt["top_z"] - est["top_z"]),
               size_mm=1000. * max(abs(np.subtract(gt["size_xyz"][:2], est["size_xy"]))))
    if gt["yaw_deg"] is not None and est["yaw_deg"] is not None:
        out["yaw_deg"] = abs((gt["yaw_deg"] - est["yaw_deg"] + 90.) % 180. - 90.)
    op = est.get("opening")
    if gt["opening_xy"] is not None and op is not None:
        out["opening_xy_mm"] = 1000. * np.linalg.norm(np.subtract(gt["center_xy"], op["center_xy"]))
        out["opening_size_mm"] = 1000. * max(abs(np.subtract(gt["opening_xy"], op["size_xy"])))
        if gt["floor_z"] is not None and op["floor_z"] is not None:
            out["floor_mm"] = 1000. * abs(gt["floor_z"] - op["floor_z"])
    return {k: float(v) for k, v in out.items()}


def stats(values):
    v = [x for x in values if x is not None]
    if not v:
        return dict(n=0, median=None, p90=None, maximum=None)
    return dict(n=len(v), median=float(np.median(v)), p90=float(np.percentile(v, 90)), maximum=float(max(v)))


def segmentation(target, candidate):
    union = int(np.count_nonzero(target | candidate))
    return float(np.count_nonzero(target & candidate) / union) if union else 0.


def summary(rows):
    counts = Counter()
    for row in rows:
        e = row["errors"]
        counts["scenes"] += 1
        counts["returned"] += int(bool(e))
        counts["openings"] += int(row["has_opening"])
        counts["found"] += int(row["has_opening"] and row["reported_opening"])
        counts["spurious"] += int(not row["has_opening"] and row["reported_opening"])
        counts["floors"] += int(row["has_floor"])
        counts["spurious_floor"] += int(not row["has_floor"] and row["reported_floor"])
        counts["axes"] += int(row["has_axis"])
        counts["axis_missing"] += int(row["has_axis"] and "yaw_deg" not in e)
        for tol in (1.5, 3, 5, 10):
            counts[f"center_top_{tol}mm"] += int(bool(e) and max(e["xy_mm"], e["z_mm"]) <= tol)
    return dict(counts=dict(counts),
                errors={k: stats(r["errors"].get(k) for r in rows) for k in FIELDS},
                view_counts=dict(Counter(str(row["views"]) for row in rows)))


def paired(rows, before, after, only_icp=False):
    """Keep a common denominator for improvement claims."""
    results = {}
    for metric in ("xy_mm", "z_mm"):
        keep = {key: {r["name"]: r["errors"][metric] for r in rows if r["method"] == key
                      and metric in r["errors"] and (not only_icp or r["icp_accepted"])}
                for key in (before, after)}
        names = sorted(keep[before].keys() & keep[after].keys())
        a, b = (np.array([keep[k][n] for n in names]) for k in (before, after))
        results[metric] = dict(before=stats(a), after=stats(b), improved=int((b < a).sum()),
                               worse=int((b > a).sum()))
    return results


def score(root):
    records, ious = [], []
    entries = json.loads((root / "manifest.json").read_text())
    if len({e["name"] for e in entries}) != len(entries):
        raise ValueError("Duplicate capture")
    sources = None
    for entry in entries:
        folder = root / "scenes" / entry["name"]
        truth = json.loads((folder / "truth.json").read_text())
        report = json.loads((folder / "estimates.json").read_text())
        if sources is None:
            sources = list(report)
        if set(sources) != set(report):
            raise ValueError("Inconsistent segmentation protocols")
        cams, _ = load_rgb(folder)
        known = masks_for(folder, "mask")
        for source, data in report.items():
            if source != "render":
                masks = masks_for(folder, source)
                for name, a, b in zip(NAMES, known, masks):
                    ious.append(dict(**entry, source=source, camera=name, nonempty=bool(b.any()),
                                     iou=segmentation(a, b)))
            for method in sorted(set(data["methods"]) | {"rgb_edges"}):
                est = data["methods"].get(method)
                op = est and est.get("opening")
                scale = proxies(cams, est) if method in ("hybrid", "outer", "economy") else {}
                records.append(dict(name=folder.name, family=truth["family"], split=entry["split"],
                                    source=source, method=method, errors=errors(truth, est), scale=scale,
                                    has_axis=truth["yaw_deg"] is not None,
                                    has_opening=truth["opening_xy"] is not None, reported_opening=op is not None,
                                    has_floor=truth["floor_z"] is not None,
                                    reported_floor=bool(op and op["floor_z"] is not None),
                                    views=est and est.get("views"), estimate_mm=est and est.get("uncertainty_mm"),
                                    icp_accepted=data.get("icp", {}).get("accepted", False),
                                    icp_reason=data.get("icp", {}).get("reason"),
                                    extra_view=data["economy_extra_view"]))
    result = dict(sources={}, samples=len(entries))
    for source in sources:
        group = [r for r in records if r["source"] == source]
        methods = sorted(set(r["method"] for r in group))
        report = result["sources"][source] = {}
        for split in ("calibration", "test", "all"):
            rows = [r for r in group if split == "all" or r["split"] == split]
            matched = [r for r in ious if r["source"] == source and (split == "all" or r["split"] == split)]
            seg = {}
            for camera in ("all", *NAMES):
                vals = [r for r in matched if camera == "all" or camera == r["camera"]]
                if vals:
                    seg[camera] = dict(frames=len(vals), nonempty=sum(r["nonempty"] for r in vals),
                                       iou_50=sum(r["iou"] >= .5 for r in vals),
                                       iou_80=sum(r["iou"] >= .8 for r in vals), iou=stats(r["iou"] for r in vals))
            pairs = [("head_right", "triple"), ("hull", "economy"), ("right_wrist", "fused"),
                     ("fused", "joint"), ("right_wrist", "joint_wrists"), ("joint", "hybrid"),
                     ("placement", "hybrid"), ("hull", "hybrid"), ("economy", "hybrid")]
            report[split] = dict(
                methods={key: summary([r for r in rows if r["method"] == key]) for key in methods},
                by_family={key: summary([r for r in rows if r["method"] == "hybrid" and r["family"] == key])
                           for key in sorted({r["family"] for r in rows})},
                paired={a + "_vs_" + b: paired(rows, a, b) for a, b in pairs},
                additional_views=sum(1 for r in rows if r["method"] == "economy" and r["extra_view"]),
                icp=dict(reasons=dict(Counter(r["icp_reason"] or "unavailable" for r in rows if r["method"] == "icp")),
                         changed=paired(rows, "independent_wrists", "icp", only_icp=True)), segmentation=seg)
        report["uncertainty"] = {}
        for key in ("economy", "outer", "hybrid"):
            subset = [r for r in group if r["method"] == key]
            model = calibrate([r for r in subset if r["split"] == "calibration"])
            test = [r for r in subset if r["split"] == "test"]
            for r in test:
                r["bounds"] = bounds(model, r["scale"])
            report["uncertainty"][key] = dict(model=model, test=coverage(test, model))
    save(root / "metrics.json", result)
    save(root / "segmentation.json", ious)
    with (root / "errors.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        fields = ("name", "split", "family", "source", "method", "views", "estimate_mm", "has_axis",
                  "has_opening", "reported_opening", "has_floor", "reported_floor", "icp_reason")
        writer.writerow([*fields, "returned", *FIELDS, *("bound_" + k for k in FIELDS)])
        for row in records:
            writer.writerow([*(row[k] for k in fields), int(bool(row["errors"])),
                             *(row["errors"].get(k) for k in FIELDS),
                             *(row.get("bounds", {}).get(k) for k in FIELDS)])
    print("Scored", len(records), "method/scene pairs including all missing estimates")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    score(parser.parse_args().root)
