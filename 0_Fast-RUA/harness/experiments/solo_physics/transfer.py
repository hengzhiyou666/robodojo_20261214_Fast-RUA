"""Exercise the production RGB tools with an independent MuJoCo contact model.

Only rendered RGB, calibrated cameras, kinematics and finger separation feed
the controller. The observer is write-only during execution. No task server,
language model, reference masks, depth images or body poses feed the policy.
"""
from __future__ import annotations

import argparse
from contextlib import closing
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace
import traceback

import cv2
import numpy as np

from rua_harness.geometry import homogeneous
from rua_harness.kernel.host import CallFailed
from rua_harness.motion import ik
from rua_harness.motion.chain import arm_chain
from rua_harness.motion.pose import angles_of, rotation_of
from rua_harness.motion.rig import ROBODOJO
from rua_harness.vision.cameras import Camera, HEAD_FOCAL, HEAD_POSE
from rua_harness.vision.scene import Scene, View
from rua_harness.xpl.manipulation import Manipulation
from rua_harness.xpl.oblique import _wrist
from .world import World, OPEN, TABLE


class RGBHost:
    """Adapter for the limited tabletop experiment. No access to body or contact state."""

    def __init__(self, scene, observe, move, grip, gap, record, log, folder):
        self.scene, self._observe, self._move = scene, observe, move
        self._grip, self._gap, self._record, self.log = grip, gap, record, log
        self.folder = folder
        self.rig, self.driver = ROBODOJO, self
        self.chains = {a: arm_chain(a, self.rig) for a in self.rig.arms}
        self.closed = set()
        self.started = False
        self.cameras = {"head": Camera("head", HEAD_FOCAL, HEAD_POSE.copy())}
        self.now = self.snap = SimpleNamespace(seq=1, step=0, arms={})
        for arm in self.rig.arms:
            self._set(arm, np.array([0., 1.5, 1.5, -1.5, 0., 0.]))
        scene.bind(self)
        self._capture()

    def _capture(self):
        views = {}
        for name, camera in self.cameras.items():
            image = self._observe(camera)
            cv2.imwrite(str(self.folder / f"{self.snap.seq:02}-{name}.png"), image[:, :, ::-1])
            views[name] = View(name, self.snap.seq, camera, image, arms={},
                               _robot=np.zeros(image.shape[:2], dtype=bool))
        self.scene._views = self.snap.seq, views

    def _set(self, arm, q):
        self.snap.arms[arm] = SimpleNamespace(joints=q, flange=self.chains[arm].flange(q))

    def _things(self):
        return self.scene.things()

    def cameras_now(self, names):
        return {name: self.cameras[name] for name in names}

    def grasp_pose(self, arm):
        return self.chains[arm].grasp_pose(self.snap.arms[arm].joints)

    def squeezing(self, arm):
        return arm in self.closed

    def holding(self, arm):
        return self.squeezing(arm) and .001 < self._gap() < OPEN - .001

    def _advance(self):
        self.snap.seq += 1
        self.snap.step += 1

    def dispatch(self, name, args, kwargs):
        if name == "state":
            return {a: SimpleNamespace(holding=self.holding(a), goal=float(a not in self.closed))
                    for a in self.rig.arms}
        if name in ("measure", "find"):
            item = getattr(self.scene, name)(*args, **kwargs)
            if name == "measure" and item.found:
                for cam, mask in item.masks.items():
                    path = self.folder / f"{item.seq:02}-{cam}-object-{item.id}.png"
                    cv2.imwrite(str(path), mask.pixels.astype(np.uint8) * 255)
            return item
        if name == "look":
            # The contact model starts with the hand at pre-grasp. Later
            # looks are for logging only, never fed back as measurements.
            self._record(kwargs["note"])
            return
        if name == "gripper":
            arm, command = args
            close = command == "close"
            self._grip(close, .45)
            self._advance()
            if close:
                self.closed.add(arm)
                if self.holding(arm):
                    self.scene.grasped(self.grasp_pose(arm), arm)
            else:
                self.closed.discard(arm)
                self.scene.released(self.grasp_pose(arm), arm)
            self._record(command)
            return SimpleNamespace(holding=self.holding(arm), width_m=self._gap(), opening=self._gap()/OPEN)
        if name != "goto":
            raise ValueError(f"Unsupported simulator request {name}")
        arm, xyz = args
        angles = tuple(kwargs[k] for k in ("pitch", "yaw", "roll"))
        goal = homogeneous(rotation_of(*angles), xyz)
        chain, q = self.chains[arm], self.snap.arms[arm].joints
        inspection = not kwargs.get("gentle")
        if inspection:
            sol, _ = ik.solve(chain, goal, q)
        else:
            sol = ik.refine(chain, goal, q, iterations=30)
        reached = sol.reached and sol.clear
        final = sol.q
        if reached and not inspection:
            path, _ = ik.line_path(chain, q, sol.q, goal)
            reached = path is not None
            if reached:
                final = path.waypoints[-1]
        tcp = chain.grasp_pose(final)
        result = SimpleNamespace(reached=reached, blocked=not reached, dropped=False,
                                 at=tcp[:3, 3].copy(), angles=angles_of(tcp[:3, :3]))
        if not reached or kwargs.get("dry_run"):
            return result
        travel = np.linalg.norm(tcp[:3, 3] - self.grasp_pose(arm)[:3, 3])
        self._set(arm, final)
        self._advance()
        if inspection:
            cam = _wrist(arm, self.rig, result.at, result.angles)
            self.cameras[cam.name] = cam
            self._capture()
        else:
            self.started = True
            self._move(tcp, max(.45, travel / .18))
            self._record("move")
            result.dropped = self.squeezing(arm) and not self.holding(arm)
        return result


def transfer(host, retry):
    """A fixed user instruction. All positions and arm selection come from RGB."""
    objects = []
    for text in ("orange block", "blue block"):
        masks = host.dispatch("find", ("head", text), {})
        if len(masks) != 1:
            raise ValueError(f"Expected a unique '{text}', found {len(masks)}")
        item = host.dispatch("measure", (masks[0],), {"cams": ["head"]})
        if not item.found:
            raise ValueError(item.why_missing)
        objects.append(item)
    arm = "right" if objects[0].center[0] >= 0 else "left"
    controller = Manipulation(host)
    try:
        return controller.dispatch("pick_and_place", (arm, *objects), {"grasp_mode": "auto"})
    except CallFailed as exc:
        # Scripted recovery only before the first hand motion or closure.
        failure = controller.state.failures.get(arm)
        if (not retry or failure is None or failure.reason != "reachability"
                or controller.carries or host.squeezing(arm) or host.started):
            raise
        host.log(dict(kind="alternate_view", reason=str(exc)))
        controller.dispatch("side_view", (arm, objects[0]), {"alternate": True})
        return controller.dispatch("pick_and_place", (arm, *objects), {"grasp_mode": "auto"})


def movie(world, path):
    if not world.frames:
        return
    h, w, _ = world.frames[0].shape
    with subprocess.Popen(["ffmpeg", "-loglevel", "error", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24",
                           "-s", f"{w}x{h}", "-r", str(world.fps), "-i", "-", "-an", "-c:v", "libx264",
                           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)],
                          stdin=subprocess.PIPE) as encoder:
        for frame in world.frames:
            encoder.stdin.write(frame.tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("ffmpeg failed")


def score(samples, dimensions, base_xy, base_size):
    """Evaluate the actual free body's trajectory, including release and settling."""
    start, last = np.asarray(samples[0]["pose"]), np.asarray(samples[-1]["pose"])
    pads = {"pad1", "pad-1"}
    grasp = [s for s in samples if pads.issubset(s["contacts"])]
    lift = max([s["pose"][2][3] - start[2, 3] for s in grasp] + [0.])
    opening = next((i for i, s in enumerate(samples) if s["stage"] == "open"), None)
    transported = bool(opening and pads.issubset(samples[opening-1]["contacts"])
                       and np.linalg.norm(np.array(samples[opening-1]["pose"])[:2, 3] - base_xy) < min(base_size[:2])/2)
    delta = last[:2, 3] - base_xy
    margin = np.array(base_size[:2])/2 - abs(delta) - abs(last[:2, :3]) @ np.array(dimensions)/2
    height = last[2, 3] - TABLE - base_size[2] - dimensions[2]/2
    drift = np.linalg.norm(last[:3, 3] - np.asarray(samples[-2]["pose"])[:3, 3])
    resting = (set(samples[-1]["contacts"]) == {"target"} and abs(height) < .002
               and drift < .001 and last[2, 2] > .99 and margin.min() > 0)
    return dict(passed=bool(lift > .02 and transported and resting), lift_mm=1000*lift,
                carried_to_release=transported, resting=bool(resting), xy_error_mm=1000*np.linalg.norm(delta),
                margin_mm=1000*margin.min(), height_error_mm=1000*height, drift_mm=1000*drift)


def run(folder, url, side, record, retry=False):
    folder.mkdir(parents=True, exist_ok=False)
    direction = 1 if side == "right" else -1
    dims, base_xy, base = (.073, .038, .036), (0., .018), (.112, .092, .029)
    events, samples = [], []
    result = dict(events=events, samples=samples)
    with closing(World((direction*.155, .008), dims, direction*15., base_xy, base, record=record)) as world:
        def sample(stage):
            samples.append(dict(stage=stage, contacts=sorted(set(world.contacts)),
                                pose=world.source_pose.tolist(), gap=world.gap_m, frame=len(world.frames)))
        sample("start")
        with closing(Scene(url, log=events.append, oblique_views=True)) as scene:
            try:
                host = RGBHost(scene, world.observe, world.move, world.grip, lambda: world.gap_m,
                               sample, events.append, folder)
                result["tool"] = transfer(host, retry)
            except Exception:
                result["error"] = traceback.format_exc()
                print(result["error"])
        sample("end")
        world.wait(.6)
        sample("settled")
        result["score"] = score(samples, dims, base_xy, base)
        result["score"]["passed"] &= result.get("tool", {}).get("status") == "released_unverified"
        (folder / "result.json").write_text(json.dumps(result, indent=2, default=lambda x: x.tolist(),
                                                       allow_nan=False) + "\n")
        for event in events:
            if event["kind"] not in ("sam3", "carry"):
                print(event)
        print(result["score"])
        if record:
            movie(world, folder / "transfer.mp4")
    return result["score"]["passed"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:18300")
    parser.add_argument("--side", choices=("left", "right"), required=True)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--retry", action="store_true", help="Allow one scripted change of viewing azimuth")
    args = parser.parse_args()
    raise SystemExit(0 if run(args.folder, args.url, args.side, args.record, args.retry) else 1)
