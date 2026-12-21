"""Per-arm feedback for low-level grasps in the managed RGB session."""
from collections import defaultdict, deque
from dataclasses import dataclass
from math import dist, radians

import numpy as np

from ..geometry import angle_between
from ..kernel.host import CallFailed
from ..motion.driver import MotionError, display_angles, parse_opening
from ..motion.pose import finger_flip, rotation_of
from ..robot.host import point_of
from ..robot.results import Thing
from .grasp_validator import GraspValidator


@dataclass(eq=False)
class Miss:
    xyz: tuple
    rotation: np.ndarray
    opening: float
    target: Thing | None
    count: int = 1

    def matches(self, xyz, rotation, opening, target):
        # A finger swap is the same grasp. Keep the first pose as anchor so
        # noisy feedback cannot move a restriction across the workspace.
        radius = .008
        if self.target is not None:
            radius = min(.012, max(.004, .1 * min(self.target.size[:2])))
            if (target is not None and target.id != self.target.id and len(target.views) >= 2
                    and target.err_mm is not None and 0 <= target.err_mm <= 8
                    and dist(self.target.center, target.center) > radius * 2):
                return False
        return (dist(self.xyz, xyz) <= radius and abs(self.opening - opening) <= .12
                and min(angle_between(self.rotation, r) for r in (rotation, finger_flip(rotation))) <= radians(12))


class FailureMemory:
    def __init__(self):
        self.records = defaultdict(lambda: deque(maxlen=16))

    def match(self, arm, *pose):
        return next((m for m in reversed(self.records[arm]) if m.matches(*pose)), None)

    def record(self, arm, *pose):
        queue = self.records[arm]
        miss = self.match(arm, *pose)
        if miss is None:
            miss = Miss(*pose)
        else:
            queue.remove(miss)
            miss.count += 1
        queue.append(miss)
        return miss.count

    def remeasure(self, obj):
        # Merely requesting another frame cannot clear repeated failures.
        if len(set(obj.views)) < 2 or obj.err_mm is None or not 0 <= obj.err_mm <= 8:
            return
        for queue in self.records.values():
            for miss in list(queue):
                prior = miss.target
                if (prior is not None and prior.id == obj.id and prior.seq < obj.seq
                        and dist(prior.center, obj.center) > .016):
                    queue.remove(miss)


class DynamicToolManager:
    def __init__(self, host, state):
        self.host = host
        self.state = state
        self.memory = FailureMemory()
        self.validator = GraspValidator(host.rig)
        self.measured = {}

    def snapshot(self):
        rows = []
        for arm in self.host.rig.arms:
            records = self.memory.records[arm]
            blocked = sum(m.count >= 2 for m in records)
            last = records[-1] if records else None
            carry = self.state.carries.get(arm)
            held = self.host.driver.holding(arm)
            if carry:
                status = "holding" if carry.status == "holding" and not carry.opening else "recovery"
            elif held is not False:
                status = "manual_load" if held else "uncertain"
            else:
                status = "restricted" if blocked else "miss" if last else "empty"
            rows.append(dict(arm=arm, status=status, misses=last.count if last else 0,
                             blocked=blocked, last_xyz=list(last.xyz) if last else None))
        return rows

    def _target(self, xyz):
        nearby = [o for o in self.measured.values()
                  if dist(o.center[:2], xyz[:2]) <= max(o.size[:2]) / 2 + .015
                  and abs(o.center[2] - xyz[2]) <= o.size[2] / 2 + .015]
        return min(nearby, key=lambda o: dist(o.center, xyz), default=None)

    def _pose(self, arm, opening, move=None):
        pose = self.host.driver.grasp_pose(arm)
        xyz, rotation = pose[:3, 3], pose[:3, :3]
        if move:
            args, kw = move
            dest = args[1] if len(args) > 1 else kw.get("xyz")
            if dest is not None:
                xyz = point_of(dest)
            if kw.get("by") is not None:
                xyz = xyz + point_of(kw["by"])
            base = self.host.driver.asked[arm] or display_angles(rotation)
            rotation = rotation_of(*(v if kw.get(k) is None else float(kw[k])
                                     for k, v in zip(("pitch", "yaw", "roll"), base)))
        return tuple(map(float, xyz)), rotation.copy(), opening, self._target(xyz)

    def before(self, name, args, kw):
        self.state.guard(name, args, kw)
        if name not in ("gripper", "goto"):
            return None
        arm = args[0] if args else kw.get("arm")
        if arm not in self.host.rig.arms:
            return None
        if name == "goto":
            value = kw.get("grip")
        else:
            value = args[1] if len(args) > 1 else kw.get("opening")
        if value is None:
            return None
        if isinstance(value, str) and value.strip().lower() in ("auto", "pinch", "rim"):
            mode = value.strip().lower()
            self.host.log(dict(kind="invalid_grasp_mode", arm=arm, operation=name, mode=mode))
            raise CallFailed("ValueError", f"'{mode}' is a grasp mode. "
                             f"Use robot.pick_object('{arm}', source, grasp_mode='{mode}') or "
                             f"robot.pick_and_place('{arm}', source, destination, grasp_mode='{mode}'). "
                             "goto grip and gripper opening accept 'open', 'close' or 0..1.")
        if name == "goto" and kw.get("dry_run"):
            return None
        try:
            if parse_opening(value) > .05:
                return None
        except MotionError:
            return None  # normal driver validation
        driver = self.host.driver
        if driver.holding(arm) is not False:
            return None
        opening = float(self.host.snap.arms[arm].gripper)
        try:
            pose = self._pose(arm, opening, (args, kw) if name == "goto" else None)
        except (ValueError, TypeError, OverflowError) as exc:
            raise CallFailed("ValueError", str(exc)) from None
        xyz, rotation, _, target = pose
        if self.validator.misses_edge(target, xyz, rotation, self.host.snap.step):
            self.host.log(dict(kind="manual_grasp_refused", arm=arm, xyz=xyz, target=target.id,
                               reason="centre_inside_wide_outline"))
            raise CallFailed("NotExecuted", f"Thing#{target.id}: even fully open, the fingers cannot "
                             "span the measured outer edges here. Inspect from the side and use "
                             f"robot.pick_object('{arm}', source) or select an accessible edge.")
        match = self.memory.match(arm, *pose)
        if match and match.count >= 2:
            self.host.log(dict(kind="repeat_grasp_refused", arm=arm, xyz=pose[0]))
            raise CallFailed("NotExecuted", f"{arm}: two empty closes at this pose. "
                             "Use robot.side_view and robot.measure, try robot.pick_and_place "
                             "or change grasp pose, target or arm.")
        return arm, opening

    def after(self, name, result, attempt):
        if name == "measure" and isinstance(result, Thing):
            # A failed or occluded remeasurement supersedes the old estimate.
            self.measured.pop(result.id, None)
            if (result.found and result.center_xyz is not None and result.size and min(result.size) > 0
                    and not result.warning and result.seq == self.host.snap.seq
                    and result.step == self.host.snap.step):
                self.memory.remeasure(result)
                self.measured[result.id] = result
                if len(self.measured) > 32:
                    del self.measured[next(iter(self.measured))]
            return
        if attempt is None:
            return
        arm, opening = attempt
        held = result.holding if name == "gripper" else self.host.driver.holding(arm)
        if held is True:
            self.memory.records[arm].clear()
            moved = self._target(self.host.driver.grasp_pose(arm)[:3, 3])
            if moved is not None:
                self.measured.pop(moved.id, None)
        elif held is False:
            pose = self._pose(arm, opening)
            count = self.memory.record(arm, *pose)
            self.host.log(dict(kind="empty_close", arm=arm, xyz=pose[0], count=count))
