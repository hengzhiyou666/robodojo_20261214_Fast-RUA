"""Run local DA3 and placement geometry on a synthetic solid box.

From harness with RUA_DA3_ROOT or RUA_GRASPGENX_ROOT set, run
PYTHONPATH=src .venvs/robodojo-policy/bin/python -B scripts/smoke_placement_cloud.py

Masks and nominal measurements come from the synthetic fixture. Only the
rendered RGB and intrinsics go to DA3. No grasp, motion or simulation runs.
"""
from dataclasses import asdict, replace
import json
from pathlib import Path
import tempfile
from time import monotonic
from types import SimpleNamespace

import cv2
import numpy as np

from rua_harness.robot.results import Mask
from rua_harness.vision.placement_cloud import placement_cloud
from rua_harness.xpl.rim_vision import rgb_scene
from smoke_exterior_grasp import fixture, render


def run(out, report):
    host, item, neighbour = fixture(print)
    cam, rgb, target, table = render(host.rig, item, neighbour)
    if not cv2.imwrite(str(out / "synthetic.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
        raise OSError("Could not write synthetic.png")
    y, x = np.nonzero(target)
    mask = Mask(1, cam.name, "box", 1., target, (x.min(), y.min(), x.max(), y.max()),
                (x.mean(), y.mean()), len(x), seq=host.snap.seq)
    item = replace(item, masks={cam.name: mask})
    view = SimpleNamespace(image=rgb, camera=cam, cam=cam.name, robot=np.zeros_like(target), seq=host.snap.seq)
    registry = {mask.id: (mask, view)}
    host.scene = SimpleNamespace(masks=registry, mask_and_view=lambda m: registry[m.id], table_words="table",
                                 segment=lambda *_a, **_kw: [SimpleNamespace(mask=table)])
    yaw = item.grip_yaw + 90.
    report["fixture"] = dict(source="synthetic_rgb_masks_and_measurement", target="solid orange box",
                             tilt_deg=float(np.degrees(np.arccos(-cam.axis[2]))),
                             range_m=float(np.linalg.norm(cam.position - item.center)),
                             size_m=item.size, center_xy=item.center[:2], top_z=item.top, yaw_deg=yaw)
    started = monotonic()
    scene = rgb_scene(host, mask)
    report["da3"] = dict(s=round(monotonic() - started, 3), target_points=len(scene.target.xyz_m),
                         background_points=len(scene.background), plane_p90_mm=scene.target.plane_p90_abs_m * 1000)
    cloud = placement_cloud(host, item, cam=cam.name, scene=scene)
    center_error = float(np.linalg.norm(np.asarray(cloud.center_xy) - item.center[:2]))
    height_error = abs(cloud.top_z - item.top)
    report["measurement"] = dict(target_points=len(cloud.xyz_m), local_background_points=len(cloud.background_m),
                                 center_xy=cloud.center_xy, top_z=cloud.top_z, yaw_deg=cloud.yaw_deg,
                                 uncertainty_mm=cloud.uncertainty_m * 1000,
                                 opening=asdict(cloud.opening) if cloud.opening else None)
    report["errors"] = dict(center_mm=center_error * 1000, top_mm=height_error * 1000,
                            yaw_deg=None if cloud.yaw_deg is None else abs((cloud.yaw_deg - yaw + 90) % 180 - 90))
    if cloud.opening is not None or cloud.yaw_deg is None or max(center_error, height_error) > cloud.uncertainty_m:
        raise ValueError("Solid box shape or location could not be confirmed within the estimated uncertainty")


def main():
    parent = Path(__file__).resolve().parents[3] / "output"
    parent.mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="placement-cloud-", dir=parent))
    report = {}
    try:
        run(out, report)
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    report["passed"] = "error" not in report
    data = json.dumps(report, indent=2, allow_nan=False)
    (out / "report.json").write_text(data + "\n")
    print(out, data, sep="\n")
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
