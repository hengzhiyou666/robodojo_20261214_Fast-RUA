"""Standalone CPU tabletop experiment. The observation builder consumes RGB only."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
mesa = Path("/usr/share/glvnd/egl_vendor.d/50_mesa.json")
if mesa.exists():
    os.environ.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES", str(mesa))
    os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")

import cv2
import mujoco as mj
import numpy as np
from PIL import Image

W, H = 800, 440
SCALE = .0007  # metres per pixel, both parallel cameras
TABLE = .72
SIDE_Z = TABLE + .09
# Script only the detector's integer handles. One disappears, then gets a
# different ID. Numbers are neither MuJoCo object IDs nor hidden task labels.
IDS = {"visible": [11, 12, 13], "occluded": [12, 13], "recovered": [21, 12, 13],
       "partial": [12, 13], "complete": [12], "complete_review": [12],
       "duplicate": [12], "slipped": [12, 13]}


def model():
    bodies = ""
    for x, y, color in [(-.122, -.018, ".96 .56 .06"), (-.046, -.018, ".02 .55 .64"),
                        (.134, .032, ".84 .13 .20")]:
        bodies += f"""
        <body pos="{x} {y} {TABLE+.039}">
          <freejoint/><geom type="box" size=".032 .032 .032" mass=".11" rgba="{color} 1"/>
        </body>"""
    return mj.MjModel.from_xml_string(f"""
    <mujoco model="three cubes">
      <option timestep=".001" integrator="implicitfast" cone="elliptic" impratio="12"/>
      <visual>
        <global offwidth="{W}" offheight="{H}"/>
        <quality shadowsize="2048" offsamples="4"/>
        <headlight ambient=".41 .41 .41" diffuse=".44 .44 .44" specular=".06 .06 .06"/>
      </visual>
      <default>
        <geom solref=".003 1" solimp=".95 .99 .001" friction=".5 .002 .0001"/>
      </default>
      <asset>
        <texture name="surface" type="2d" builtin="checker" width="256" height="256"
                 rgb1=".76 .75 .72" rgb2=".79 .78 .75"/>
        <material name="desk" texture="surface" texuniform="true" texrepeat="8 8" specular=".03"/>
      </asset>
      <worldbody>
        <light pos="-.4 -.45 1.6" dir=".48 .42 -1" diffuse=".55 .55 .55"/>
        <geom type="box" size=".6 .33 .03" pos="0 0 {TABLE-.03}" material="desk"/>
        <geom type="box" size="1 .01 .38" pos="0 .4 .79" rgba=".22 .23 .26 1"/>
        <camera name="head" pos="0 0 1.75" projection="orthographic" fovy="{SCALE*H}"/>
        <camera name="side" pos="0 -1 {SIDE_Z}" xyaxes="1 0 0 0 0 1"
                projection="orthographic" fovy="{SCALE*H}"/>
        <camera name="overview" pos=".19 -.68 1.205" xyaxes=".68 .19 0 -.19 .68 1.15" fovy="28"/>
        {bodies}
        <body name="screen" mocap="true" pos="0 0 -1">
          <geom type="box" size=".038 .042 .004" pos="0 0 .086" rgba=".24 .26 .29 1" contype="0" conaffinity="0"/>
          <geom type="box" size=".038 .004 .043" pos="0 -.042 .043" rgba=".24 .26 .29 1" contype="0" conaffinity="0"/>
        </body>
      </worldbody>
    </mujoco>""")


def simulate():
    """Script the release poses. Gravity, contacts, friction and slip are simulated."""
    m = model()
    data = mj.MjData(m)
    with mj.Renderer(m, H, W) as renderer:
        for stage in IDS:
            data.mocap_pos[0] = (-.122, -.018, TABLE) if stage == "occluded" else (0, 0, -1)
            if stage == "partial":
                data.qpos[:3] = (-.046, -.018, TABLE + .106)
            elif stage == "complete":
                data.qpos[14:17] = (-.046, -.018, TABLE + .17)
            elif stage == "slipped":
                data.qvel[12] = 1.14
            mj.mj_step(m, data, nstep=850 if stage == "slipped" else 380)
            cameras = {}
            for camera in ("head", "side", "overview"):
                renderer.update_scene(data, camera=camera)
                cameras[camera] = renderer.render().copy()
            yield stage, cameras


def silhouettes(rgb):
    # The blocks are saturated, the tabletop and screen are neutral. Merge
    # touching layers into a single footprint regardless of their hue.
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, (0, 84, 40), (179, 255, 255))
    _, _, rectangles, _ = cv2.connectedComponentsWithStats(mask)
    return sorted([list(map(int, r[:4])) for r in rectangles[1:] if r[4] > 500])


def observe(stage, seq, head, side):
    top_boxes = silhouettes(head)
    side_boxes = silhouettes(side)
    if not len(top_boxes) == len(side_boxes) == len(IDS[stage]):
        raise ValueError(f"Unresolved RGB silhouettes for {stage}: {top_boxes}, {side_boxes}")
    rows = []
    for key, (x, y, w, h), (sx, sy, sw, _) in zip(IDS[stage], top_boxes, side_boxes):
        if abs(x + w / 2 - sx - sw / 2) > 4:
            raise ValueError("Camera silhouettes disagree in x")
        top = round(SIDE_Z + (H / 2 - sy) * SCALE, 5)
        center = [(x + w / 2 - W / 2) * SCALE, (H / 2 - y - h / 2) * SCALE, (top + TABLE) / 2]
        rows.append(dict(id=key, label="block", found=True, center_xyz=[round(v, 5) for v in center],
                         top=top, size=[round(v, 5) for v in [max(w, h)*SCALE, min(w, h)*SCALE, top - TABLE]],
                         on_z=TABLE, views=["head", "left_wrist"], err_mm=1.4, seq=seq, step=seq))
    if stage == "occluded":
        rows.insert(0, dict(id=11, label="block", found=False, why_missing="no outline", seq=seq, step=seq))
    if stage == "duplicate":
        rows.append(dict(rows[0], id=31))
    return rows


def generate(out):
    out.mkdir(parents=True, exist_ok=True)
    frames = {}
    for seq, (stage, images) in enumerate(simulate(), start=1):
        for name, rgb in images.items():
            Image.fromarray(rgb).save(out / f"{stage}_{name}.png")
        frames[stage] = observe(stage, seq, images["head"], images["side"])
    tmp = out / ".observations.json"
    tmp.write_text(json.dumps(frames, indent=2) + "\n")
    tmp.replace(out / "observations.json")
    return frames


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    generate(parser.parse_args().directory)
