"""Offline RGB → DA3 → GraspGenX → X5 pick planning on two synthetic boxes.

From harness with local weights configured in RUA_GRASPGENX_ROOT, run
PYTHONPATH=src .venvs/robodojo-policy/bin/python -B scripts/smoke_exterior_grasp.py

The fixture supplies masks and object measurements. No depth is supplied to DA3.
No robot, simulator, task data or cached model output is used. GraspGenX rejection
counts can overlap. Path checks stop at the first feasible ranked candidate.
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
from time import monotonic
from types import SimpleNamespace

import cv2
import numpy as np

from rua_harness.motion.chain import arm_chain
from rua_harness.motion.pinch import plan_pinch
from rua_harness.motion.rig import ROBODOJO
from rua_harness.robot.results import Thing
from rua_harness.vision.cloud import build_grasp_scene
from rua_harness.vision.pinch_proposals import pinch_proposals
from rua_harness.vision.wrist_depth import predict
from rua_harness.xpl.oblique import _wrist


def fixture(log):
    rig = ROBODOJO
    snap = SimpleNamespace(seq=3, step=4)
    arms = {a: SimpleNamespace(joints=np.array([0., 1.5, 1.5, -1.5, 0., 0.])) for a in rig.arms}
    driver = SimpleNamespace(chains={a: arm_chain(a, rig) for a in arms}, now=SimpleNamespace(arms=arms))

    def box(i, x, y, size, angle):
        z = rig.table_z
        return Thing(i, "box", True, (x, y, z + size[2] / 2), z + size[2], size,
                     grip_yaw=angle - 90., on_z=z, err_mm=2., seq=snap.seq, step=snap.step,
                     views=["head", "right_wrist"])

    target = box(1, .163, .006, (.088, .043, .034), 16.)
    neighbour = box(2, .268, .096, (.054, .050, .052), -16.)
    host = SimpleNamespace(rig=rig, driver=driver, snap=snap, log=log, _things=lambda: (target, neighbour))
    return host, target, neighbour


def render(rig, target, neighbour):
    """Aim the X5 lens 35 degrees from vertical, 24 cm from the target."""
    angles = (25., 0., 0.)
    mount = _wrist("right", rig, np.zeros(3), angles)
    cam = _wrist("right", rig, target.center - mount.position - .24 * mount.axis, angles)
    shape = cam.height, cam.width
    rows, cols = np.indices(shape)
    pixels = np.column_stack((cols.ravel(), rows.ravel()))
    rays, table = cam.rays(pixels), cam.on_plane(pixels, rig.table_z)
    rng = np.random.default_rng(888)

    def paint_box(obj, color):
        # Intersect rays with each pair of faces in the box's local frame.
        angle = np.deg2rad(obj.grip_yaw + 90.)
        c, s = np.cos(angle), np.sin(angle)
        rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])
        span = np.array(obj.size)
        start, direction = (cam.position - obj.center) @ rot, rays @ rot
        lo, hi = (-span / 2 - start) / direction, (span / 2 - start) / direction
        near = np.minimum(lo, hi)
        depth = near.max(axis=1)
        hit = (depth > 0) & (depth <= np.maximum(lo, hi).min(axis=1))
        local = start + direction * depth[:, None]
        edge = (np.abs(local) / span > .485).sum(axis=1) >= 2
        shade = np.choose(near.argmax(axis=1), [.82, .67, 1.]) + .05 * edge + rng.normal(0, .005, len(hit))
        floor = (table - obj.center - [.009, .005, 0]) @ rot
        shadow = (np.abs(floor[:, :2]) <= .51 * span[:2]).all(axis=1)
        return hit, shade[:, None] * color, cv2.GaussianBlur(shadow.reshape(shape).astype(float), (0, 0), 6.).ravel()

    mask, orange, a = paint_box(target, [215., 107., 38.])
    other, green, b = paint_box(neighbour, [52., 150., 122.])
    x, y = table[:, 0], table[:, 1]
    grain = np.sin(600 * y + 6 * np.sin(28 * x)) + np.sin(1700 * y + 8 * np.sin(8 * x))
    light = 1. - .26 * (a + b) + .08 * np.sin(10 * x - 8 * y) + .02 * grain
    light += .03 * ((np.floor(x / .042) + np.floor(y / .042)) % 2) + rng.normal(0, .012, len(x))
    rgb = light[:, None] * [193., 167., 131.]
    rgb[other], rgb[mask] = green[other], orange[mask]
    rgb = np.clip(rgb.reshape(*shape, 3), 0, 255).astype(np.uint8)
    return cam, cv2.GaussianBlur(rgb, (3, 3), .65), mask.reshape(shape), ~(mask | other).reshape(shape)


def run(out, report):
    events = report["events"]
    host, target, neighbour = fixture(events.append)
    cam, rgb, mask, support = render(host.rig, target, neighbour)
    if not cv2.imwrite(str(out / "synthetic.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
        raise OSError("Could not write synthetic.png")
    started = monotonic()
    relative = predict(rgb, cam)
    report["da3"] = dict(valid_pixels=int(np.isfinite(relative).sum()), s=round(monotonic() - started, 3))
    scene = build_grasp_scene(rgb, relative, mask, support, np.zeros_like(mask), cam, host.rig.table_z)

    def evidence():
        return pinch_proposals(host.rig, target, scene_provider=lambda: scene, log=host.log)

    plan = plan_pinch(host, "right", target, None, evidence_provider=evidence)
    model = next(e for e in events if e["kind"] == "pinch_graspgenx")
    report["plan"] = asdict(plan)
    # The production planner can still find an analytic grasp if the model is missing.
    if model["status"] == "unavailable" or not model.get("generated"):
        raise RuntimeError(model.get("error") or "GraspGenX did not generate any poses")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Directory for synthetic.png and report.json")
    out = parser.parse_args().output or Path(tempfile.mkdtemp(prefix="exterior-grasp-"))
    out.mkdir(parents=True, exist_ok=True)
    report = dict(events=[], plan=None)
    try:
        run(out, report)
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    data = json.dumps(report, indent=2, allow_nan=False)
    (out / "report.json").write_text(data + "\n")
    print(out.resolve(), data, sep="\n")
    return int("error" in report)


if __name__ == "__main__":
    raise SystemExit(main())
