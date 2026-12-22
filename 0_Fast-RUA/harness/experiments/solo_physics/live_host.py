"""Adapt the independent contact rig to the production object tools.

Arm joints and preflight use X5 kinematics. The physical model provides one
free payload and one set of fingers. Inspection uses a virtual wrist at the
solved pose. Whole-arm rendering, parking and homing are outside this model.
"""
from __future__ import annotations

from math import degrees

import numpy as np

from rua_harness.errors import Refused
from rua_harness.geometry import angle_between
from rua_harness.kernel.host import CallFailed
from rua_harness.motion.pose import angles_of
from rua_harness.robot import results as R
from rua_harness.robot.host import RobotHost
from rua_harness.vision import overlay
from rua_harness.xpl.oblique import _wrist

from .transfer import RGBHost
from .world import OPEN


class LiveHost(RGBHost):
    def __init__(self, scene, observe, move, grip, gap, record, log, folder, *, attach, wait=None):
        self.attach = attach
        self._wait_seconds = wait
        self._physical_arm = None
        super().__init__(scene, observe, move, grip, gap, record, log, folder)
        self.snap.pictures_behind = 0
        self.snap.step_limit = None
        self.snap.arms_in_pictures = self.snap.arms
        self.start_q = {name: reading.joints.copy() for name, reading in self.snap.arms.items()}
        self.start_pose = {name: self.grasp_pose(name) for name in self.rig.arms}

    def _set(self, arm, q):
        super()._set(arm, q)
        self.snap.arms[arm].gripper = self._opening(arm)

    def _opening(self, arm):
        if self._physical_arm is None or arm != self._physical_arm:
            return 1.
        return float(np.clip(self._gap() / OPEN, 0., 1.))

    def _advance(self):
        super()._advance()
        self.snap.images = {}

    def _capture(self):
        super()._capture()
        self.snap.images = {name: view.image for name, view in self.scene._views[1].items()}

    def _ensure_pictures(self):
        if not self.snap.images:
            self._capture()

    def pictures_now(self, cams=None):
        self._ensure_pictures()
        return {name: image for name, image in self.snap.images.items() if cams is None or name in cams}

    def cameras_now(self, names=None):
        return {name: cam for name, cam in self.cameras.items() if names is None or name in names}

    def _state(self):
        arms = {}
        for arm in self.rig.arms:
            pose, initial = self.grasp_pose(arm), self.start_pose[arm]
            arms[arm] = R.ArmStatus(
                arm, tuple(map(float, pose[:3, 3])), angles_of(pose[:3, :3]),
                self._opening(arm), float(arm not in self.closed), self.holding(arm),
                tuple(map(float, self.snap.arms[arm].joints)),
                float(np.linalg.norm(initial[:3, 3] - pose[:3, 3])),
                degrees(angle_between(initial[:3, :3], pose[:3, :3])),
            )
        return R.Status(self.snap.step, self.snap.step_limit, arms)

    def _look(self, cams="head", *, masks=None, tile=False, note=None):
        names = list(self.cameras) if cams in ("all", None) else [cams] if isinstance(cams, str) else cams
        rendered, notes = [], []
        for name, image in self.pictures_now(names).items():
            outlines = RobotHost._outlines(self, masks, name)
            frame, problems = overlay.render(image, cam=name, outlines=outlines)
            rendered.append((name, frame))
            notes.extend(problems)
        if not rendered:
            raise Refused("No current pictures from those cameras.")
        if tile and len(rendered) > 1:
            views = ", ".join(name for name, _ in rendered)
            self.attach(views, overlay.side_by_side([frame for _, frame in rendered]),
                        f"{views}, frame {self.snap.seq}" + (f" — {note}" if note else ""))
        else:
            for name, frame in rendered:
                self.attach(name, frame, f"{name}, frame {self.snap.seq}" + (f" — {note}" if note else ""))
        return R.Picture([name for name, _ in rendered], "current RGB", notes)

    def _goto(self, args, kwargs):
        arm = args[0]
        inspection = not kwargs.get("gentle")
        dry_run = bool(kwargs.get("dry_run"))
        if inspection and self.closed:
            raise CallFailed("NotExecuted", "A closed gripper must be resolved before another wrist inspection.")
        if not inspection and self._physical_arm not in (None, arm):
            raise CallFailed("NotExecuted", "The contact simulator is already assigned to the other arm.")
        previous = self.snap.seq
        result = super().dispatch("goto", args, kwargs)
        moved = self.snap.seq != previous
        if moved and not inspection:
            self._physical_arm = arm
        if moved:
            name = f"{arm}_wrist"
            self.cameras[name] = _wrist(arm, self.rig, result.at, result.angles)
            other_wrist = next(f"{other}_wrist" for other in self.rig.arms if other != arm)
            self.cameras.pop(other_wrist, None)
            self.snap.images = {}
            self._ensure_pictures()
        if result.dropped:
            self.scene.released(self.grasp_pose(arm), arm)
        return R.Move(arm, result.reached, moved, tuple(map(float, args[1])),
                      tuple(kwargs[k] for k in ("pitch", "yaw", "roll")),
                      tuple(map(float, result.at)), result.angles,
                      path="line", steps=int(result.reached), blocked=result.blocked,
                      dropped=result.dropped, dry_run=dry_run)

    def dispatch(self, name, args, kwargs):
        try:
            if name == "state":
                return self._state()
            if name == "look":
                return self._look(*args, **kwargs)
            if name == "goto":
                return self._goto(args, kwargs)
            if name == "wait":
                steps = args[0]
                if self._wait_seconds is None or type(steps) is not int or not 1 <= steps <= 50:
                    raise Refused("Wait requires 1 to 50 simulator steps.")
                self._wait_seconds(.04 * steps)
                self._advance()
                return R.Waited(steps)
            if name in ("find", "measure"):
                self._ensure_pictures()
            if name == "gripper":
                arm = args[0]
                if arm != self._physical_arm:
                    raise Refused("No simulated gripper is assigned to this arm.")
                result = super().dispatch(name, args, kwargs)
                result.opening = self._opening(arm)
                self.snap.arms[arm].gripper = result.opening
                return result
            if name not in ("find", "measure"):
                raise Refused(f"{name} is unavailable in the tabletop contact simulator.")
            return super().dispatch(name, args, kwargs)
        except R.NotFound as exc:
            raise CallFailed("NotFound", str(exc)) from None
        except Refused as exc:
            raise CallFailed("ValueError", str(exc)) from None
