"""Episode-local, model-invoked pick and place primitives for compact objects and thin circular walls."""

from __future__ import annotations

from math import ceil, dist

import numpy as np

from ..geometry import angle_between
from ..kernel.host import CallFailed
from ..motion.grasp_geometry import TABLE_MARGIN_M, grasp_metrics
from ..motion.ik import ROT_TOL
from ..motion.pinch_contact import pinch_contact
from ..motion.pose import rotation_of
from ..motion.rim import placement_reachable
from ..robot.host import point_of
from ..robot.results import Mask, NotFound, Thing
from ..runtime.task_constraints import task_constraints
from .dynamic_tools import DynamicToolManager
from .grasp_planner import GraspPlanner
from .grasp_state import Carry, GraspStateManager
from .oblique import observe
from .placement import Payload, Placement
from .rim_vision import initial
from .scene_scan import clear_after_release
from .source_support import contact_frame
from .support import _measure, measure_support


class Manipulation:
    def __init__(self, host):
        self.host = host
        self.state = GraspStateManager(task_constraints(getattr(getattr(host, "snap", None), "instruction", None)))
        self.carries = self.state.carries
        self.tools = DynamicToolManager(host, self.state)
        self.planner = GraspPlanner(host)
        self.last_release = None

    def context_state(self):
        return dict(self.state.snapshot(), tools=self.tools.snapshot())

    def _refresh(self):
        # Waiting or moving the opposite arm can also lead to a slipped load.
        # During an interrupted open the command is already "open", so a
        # False reading alone cannot certify release.
        for arm, carry in list(self.carries.items()):
            if carry.opening:
                continue
            held = self.host.driver.holding(arm)
            if held is False:
                del self.carries[arm]
                self.host.log(dict(kind="grasp_lost", arm=arm, step=self.host.snap.step))
            elif held is None:
                carry.status = "uncertain"

    def dispatch(self, name, args, kwargs):
        tools = {"side_view": self.side_view, "rim_pick": self.pick, "place": self.place,
                 "pick_object": self.pick_object, "pick_and_place": self.pick_and_place,
                 "release_here": self.release_here}
        self._refresh()
        if name not in tools:
            attempt = self.tools.before(name, args, kwargs)
            try:
                result = self.host.dispatch(name, args, kwargs)
                self.tools.after(name, result, attempt)
                return result
            finally:
                self._refresh()
        if not args or args[0] not in self.host.rig.arms:
            raise CallFailed("ValueError", "Select one arm.")
        arm = args[0]
        is_pick = name in ("rim_pick", "pick_object", "pick_and_place")
        if (is_pick or name == "side_view") and arm not in self.carries and self.host.driver.squeezing(arm):
            if self.host.driver.holding(arm) is not False:
                raise CallFailed("NotExecuted", "Inspect the manually closed hand first. Use an empty arm.")
        key = None
        try:
            if is_pick or name == "place":
                source = args[1] if is_pick and len(args) > 1 else None
                index = 2 if is_pick else 1
                goal = args[index] if len(args) > index else kwargs.get("destination")
                mode = "rim" if is_pick else None
                if name in ("pick_object", "pick_and_place"):
                    mode = self.planner.route(source, kwargs.get("grasp_mode", "auto"))
                key = self.state.attempt(name, arm, source, goal, mode, lift_height_m=kwargs.get("lift_height_m"))
            result = tools[name](*args, **kwargs)
        except (ValueError, NotFound, CallFailed) as exc:
            if key is not None:
                count = self.state.failed(name, arm, key, exc)
                if count >= 2:
                    advice = ("Inspect the grasp and check the support." if arm in self.carries else
                              "Change viewpoint with side_view and remeasure, or use the other arm.")
                    raise CallFailed(getattr(exc, "kind", "ValueError"), f"{exc} {advice}") from None
            if isinstance(exc, CallFailed):
                raise
            raise CallFailed("ValueError", str(exc)) from None
        if result["status"] == "unconfirmed_contact":
            self.state.failed(name, arm, key)
        else:
            self.state.succeeded(arm, name, alternate=kwargs.get("alternate", False), key=key)
            if is_pick or name == "place":
                self.tools.memory.records[arm].clear()
        self.host.log({"kind": name, "step": self.host.snap.step, **result})
        return result

    def side_view(self, arm, source, *, alternate=False):
        if arm in self.carries:
            raise ValueError("Use an empty hand for inspection.")
        target = initial(self.host, source)
        _, _, metrics = observe(self.host, target, arm, view_index=self.state.view_index(arm) + int(alternate))
        return dict(arm=arm, status="observed", **metrics)

    def _support(self, obj, inspect_arm=None):
        if obj is None:
            return None
        if isinstance(obj, (Thing, Mask)):
            return measure_support(self.host, obj, inspect_arm=inspect_arm,
                                   view_index=self.state.view_index(inspect_arm))
        p = point_of(obj)
        if p[2] < self.host.rig.table_z:
            raise ValueError("Support below the table.")
        return tuple(map(float, p))

    def _require_load(self, arm):
        self._refresh()
        carry = self.carries.get(arm)
        if carry is None:
            raise CallFailed("Dropped", "No confirmed load. Inspect the hand and scene.")
        if carry.opening or self.host.driver.holding(arm) is not True:
            raise CallFailed("Blocked", "Uncertain grip or partial release. Inspect before continuing.")
        carry.status = "holding"
        return carry

    def _go(self, arm, point, angles, *, planned_turn=False, **kwargs):
        pitch, yaw, roll = angles
        if arm in self.carries:
            self._require_load(arm)
        try:
            move = self.host.dispatch("goto", (arm, point), dict(
                pitch=pitch, yaw=yaw, roll=roll, path="line", gentle=True, check_hand_clearance=True, **kwargs))
            if move.dropped:
                raise CallFailed("Dropped", str(move))
            if move.blocked or dist(move.at, point) > (self.host.rig.tip_reach - self.host.rig.grasp_reach) / 2:
                raise CallFailed("Blocked", f"Motion ended short. Inspect before continuing. {move}")
            if arm in self.carries:
                carry = self._require_load(arm)
                actual = self.host.driver.grasp_pose(arm)[:3, :3]
                expected = angles if planned_turn else carry.angles
                if angle_between(actual, rotation_of(*expected)) > ROT_TOL:
                    raise CallFailed("Blocked", "Loaded wrist orientation changed. Inspect before continuing.")
                if planned_turn:
                    # Keep the offset tied to the achieved orientation if the next leg stops.
                    payload = carry.payload
                    delta = actual @ payload.grasp[:3, :3].T
                    carry.offset = tuple(map(float, delta @ (payload.grasp[:3, 3] - payload.bottom)))
                    carry.angles = angles
            return move
        except CallFailed as exc:
            if exc.kind == "Dropped":
                self.carries.pop(arm, None)
            elif arm in self.carries:
                self.carries[arm].status = "interrupted"
            raise

    def _look(self, arm, note):
        self.host.dispatch("look", (["head", f"{arm}_wrist"],), {"tile": True, "note": note})

    def pick_object(self, arm, source, destination=None, *, grasp_mode="auto", lift_height_m=None,
                    relation="on", orientation="auto"):
        return self.pick(arm, source, destination, grasp_mode=grasp_mode, lift_height_m=lift_height_m,
                         relation=relation, orientation=orientation, reusable=True)

    def pick(self, arm, source, destination=None, *, grasp_mode="rim", lift_height_m=None,
             relation="on", orientation="auto", reusable=False):
        if arm in self.carries:
            raise ValueError("A previous grasp is still active.")
        if (isinstance(source, (Mask, Thing)) and isinstance(destination, type(source))
                and source.id == destination.id):
            raise ValueError("Select different source and destination objects.")
        min_lift_m = self.state.constraints.lift_m(lift_height_m)
        item, prior = self.planner.locate(source)
        placement = None
        extra = {}
        if relation != "on" or orientation != "auto":
            placement = Placement(self.host, arm, destination, relation, orientation,
                                  inspect=True, view_index=self.state.view_index(arm))
            goal = placement.goal
            extra.update(capture_cloud=True, accept_path=placement.pair(item), spatial=True)
        else:
            goal = self._support(destination, inspect_arm=arm)
            if reusable:
                extra["capture_cloud"] = "optional"
        grasp = self.planner.prepare(arm, item, prior, goal, mode=grasp_mode,
                                     view_index=self.state.view_index(arm), min_lift_m=min_lift_m, **extra)
        if placement is not None and (placement.selected is None or grasp.cloud is None):
            raise ValueError("No jointly verified grip and placement. No grasp attempted.")
        return self._execute(arm, grasp.measurement or item, destination, goal, grasp.geometry,
                             grasp.path, grasp.mode, min_lift_m, placement=placement,
                             cloud=getattr(grasp, "cloud", None), support=getattr(grasp, "support", None))

    def _contact(self, mode, source, shape, point, rotation):
        rig, local = contact_frame(self.host.rig, source, shape.support_z)
        if mode == "pinch":
            contact = pinch_contact(rig, local, point, rotation)
            if not contact.ok:
                raise CallFailed("Blocked", f"Unsafe exterior contact ({contact.reason}). Reinspect before closing.")
            return contact.clearance, contact.overlap, contact.score
        gap, depth, quality = grasp_metrics(rig, [point], [rotation], shape.top)
        if gap[0] < TABLE_MARGIN_M or depth[0] <= 0:
            raise CallFailed("Blocked", "Insufficient table clearance or pad engagement. Inspect before retrying.")
        if dist(point[:2], (shape.x, shape.y)) < shape.radius / 2:
            raise CallFailed("Blocked", "Grasp point is inside the fitted opening. Inspect the rim again.")
        return float(gap[0]), float(depth[0]), float(quality[0])

    def _execute(self, arm, source, destination, goal, shape, chosen, mode, min_lift_m,
                 *, placement=None, cloud=None, support=None):
        host = self.host
        clearance, depth, quality = self._contact(mode, source, shape, chosen.grasp, rotation_of(*chosen.angles))
        host.log({"kind": f"{mode}_plan", "table_clearance_m": clearance,
                  "effective_depth_m": depth, "depth_score": quality, "min_lift_m": min_lift_m,
                  "arm": arm, "source_xy": [shape.x, shape.y], "top": shape.top,
                  "radius": shape.radius, "goal": goal, "angles": chosen.angles, "grasp": chosen.grasp,
                  "pre": chosen.pre, "lift": chosen.lift, "planned_depth_m": shape.top - chosen.grasp[2]})
        self._go(arm, chosen.pre, chosen.angles, grip="open")
        self._go(arm, chosen.grasp, chosen.angles)
        # Recheck the achieved pose, including angular error, before closing.
        reached = host.driver.grasp_pose(arm)
        gap, engagement, _ = self._contact(mode, source, shape, reached[:3, 3], reached[:3, :3])
        grip = host.dispatch("gripper", (arm, "close"), {})
        achieved = host.driver.grasp_pose(arm).copy()
        pad = achieved[:3, 3]
        floor = host.rig.table_z if shape.support_z is None else shape.support_z
        bottom = np.array((shape.x, shape.y, floor))
        offset = tuple(map(float, pad - bottom))
        report = dict(arm=arm, grasp_mode=mode, source=source.id, target=getattr(destination, "id", None), goal=goal,
                      width_m=float(grip.width_m))
        if mode == "pinch":
            report["pad_overlap_m"] = engagement
        else:
            report["estimated_depth_m"] = float(shape.top - pad[2])
        host.log({"kind": f"{mode}_contact", **report, "holding": grip.holding, "xyz": pad.tolist(),
                  "preclose_table_clearance_m": gap, "preclose_effective_depth_m": engagement})
        if grip.holding is not False:
            # Record contact before lifting. A refused lift may leave a held load.
            self.carries[arm] = Carry(
                offset, goal, chosen.lift[2], chosen.pre[2] - chosen.grasp[2], chosen.angles,
                source.id, report["target"], "holding" if grip.holding else "uncertain", mode=mode,
                relation=placement.relation if placement else "on",
                orientation=placement.orientation if placement else "auto",
                payload=Payload(source, cloud, bottom, achieved, support, placement) if cloud is not None else None,
                support=support,
            )
        if not grip.holding:
            self._look(arm, "uncertain closure, inspect before moving")
            return dict(report, status="unconfirmed_contact")
        lifted = self._go(arm, chosen.lift, chosen.angles)
        rise = float(lifted.at[2] - pad[2])
        self._look(arm, "after lift, check load and alignment")
        if placement:
            placement.ready_at = (host.snap.seq, host.snap.step)
            report["relation"] = placement.relation
        if min_lift_m and not rise > min_lift_m:
            self.carries[arm].status = "interrupted"
            raise CallFailed("Blocked", "Lift fell short. Preserve the load and verify the grasp.")
        return dict(report, status="lifted_unverified", offset=offset, gripper_lift_m=rise)

    def pick_and_place(self, arm, source, destination, *, grasp_mode="auto", relation="on", orientation="auto"):
        """One model-selected transfer, stopping before release on uncertain contact."""
        if destination is None or grasp_mode not in ("auto", "rim", "pinch"):
            raise ValueError("Supply a support and use auto, pinch or rim.")
        result = self.pick(arm, source, destination, grasp_mode=grasp_mode,
                           relation=relation, orientation=orientation)
        if result["status"] != "lifted_unverified":
            return result
        placed = self.place(arm)
        return {**result, **placed}

    def _open(self, arm, target=None, *, placement=None):
        carry = self.carries[arm]
        carry.opening = True
        carry.status = "uncertain"
        # Keep a guarded recovery state if opening fails or only partly succeeds.
        grip = self.host.dispatch("gripper", (arm, "open"), {})
        if grip.holding is not False or not (grip.opening >= self.host.rig.gripper.jammed):
            raise CallFailed("Blocked", "Release unconfirmed. Inspect the gripper before moving.")
        del self.carries[arm]
        # A placement can change the height underneath another planned
        # transfer. Invalidate its saved support, never its grip transform.
        pad = self.host.driver.grasp_pose(arm)[:3, 3]
        centre = pad[:2] - np.asarray(carry.offset[:2])
        self.last_release = dict(source=carry.source, target=target, xy=tuple(map(float, centre)),
                                 seq=self.host.snap.seq)
        if placement is not None:
            self.last_release.update(placement.metadata())
        elif target is not None:
            self.last_release["relation"] = "on"
        for key in (carry.source, target):
            self.tools.measured.pop(key, None)
        for other in self.carries.values():
            if other.goal and dist(centre, other.goal[:2]) <= self.host.rig.gripper.open_gap_m:
                other.goal = None
                other.target = None
                if other.payload:
                    other.payload.pending = None

    def release_here(self, arm, *, confirm=False):
        if arm not in self.carries or confirm is not True:
            raise ValueError("Inspect the load and safe support first. Explicit confirm=True required.")
        self._open(arm)
        self._look(arm, "local release, verify the scene")
        return dict(arm=arm, status="released_unverified")

    def _spatial_place(self, arm, carry, destination, relation, orientation):
        data = carry.payload
        if data is None:
            raise ValueError("No validated source cloud for this grasp. Hold and inspect, or recover safely.")
        if not isinstance(destination, (Thing, type(None))) or getattr(destination, "id", None) == carry.source:
            raise ValueError("Choose a distinct, measured receiving object.")
        if angle_between(self.host.driver.grasp_pose(arm)[:3, :3], rotation_of(*carry.angles)) > ROT_TOL:
            raise ValueError("The wrist moved unexpectedly. Verify the grip before changing pose.")
        plan = data.pending
        if (plan is not None and destination is None and carry.target == plan.target.id
                and (relation, orientation) == (plan.relation, plan.orientation)
                and plan.ready_at == (self.host.snap.seq, self.host.snap.step)):
            # Check for movement while picking. Retain the wrist reconstruction
            # only when the current head observation agrees with its anchor.
            fresh = _measure(self.host, plan.target)
            tolerance = plan.cloud.uncertainty_m
            if ("head" not in fresh.views or fresh.warning or fresh.err_mm is None
                    or not 0 <= fresh.err_mm <= 1000 * tolerance
                    or dist(fresh.center[:2], plan.goal[:2]) > tolerance
                    or abs(fresh.top - plan.goal[2]) > tolerance):
                raise ValueError("Destination no longer confirmed. Reinspect it before placing.")
        else:
            if destination is None and plan is not None and carry.target == plan.target.id:
                destination = plan.target
            plan = Placement(self.host, arm, destination, relation, orientation)
        path = plan.loaded_plan(data)
        data.pending = None
        # A reorientation changes the pad-to-base vector. Never allow an
        # interrupted placement to fall back to the original vertical drop.
        data.turned = True
        carry.goal = None
        carry.target = plan.target.id
        carry.relation, carry.orientation = relation, orientation
        for step in path.loaded[:-1]:
            self._go(arm, step.point, step.angles, planned_turn=True)
        last = path.loaded[-1]
        start = self.host.driver.grasp_pose(arm)[:3, 3].copy()
        # Keep the last feed bounded and observable. A blocked segment must
        # leave the hand closed. There is no force sensor in this interface.
        feed = relation in ("slot", "inside", "hang")
        count = max(1, ceil(dist(start, last.point) / .005)) if feed else 1
        for point in np.linspace(start, last.point, count + 1)[1:]:
            self._go(arm, tuple(map(float, point)), last.angles, planned_turn=True)
            actual = self.host.driver.grasp_pose(arm)
            if feed and (dist(actual[:3, 3], point) > .002
                         or angle_between(actual[:3, :3], last.pose[:3, :3]) > np.deg2rad(2)):
                carry.status = "interrupted"
                raise CallFailed("Blocked", "Feed tracking error. Keep holding and inspect.")
        self._require_load(arm)
        self._open(arm, plan.target.id, placement=plan)
        for step in path.retreat:
            self._go(arm, step.point, step.angles)
        self._look(arm, "inspect released object and verify its spatial relation")
        return dict(arm=arm, source=carry.source, target=plan.target.id, relation=relation,
                    status="released_unverified", relation_verified=None, planner=plan.selected.origin,
                    pad=path.loaded[-1].point)

    def place(self, arm, destination=None, *, relation=None, orientation=None):
        if arm not in self.carries:
            raise ValueError("No active grasp. Inspect the hand before continuing.")
        carry = self._require_load(arm)
        relation = carry.relation if relation is None else relation
        orientation = carry.orientation if orientation is None else orientation
        if relation != "on" or orientation != "auto" or (carry.payload and carry.payload.turned):
            return self._spatial_place(arm, carry, destination, relation, orientation)
        if carry.relation != "on" and destination is None:
            raise ValueError("Do not reinterpret a saved placement as an ordinary top surface.")
        if getattr(destination, "id", None) == carry.source:
            raise ValueError("The carried object cannot support itself.")
        goal = self._support(destination) if destination is not None else carry.goal
        if goal is None:
            raise ValueError("Supply a support Thing or bottom xyz.")
        span = self.host.rig.tip_reach - self.host.rig.grasp_reach
        release = np.add(goal, carry.offset)
        release[2] += span / 2
        pose = self.host.driver.grasp_pose(arm)
        rotation = rotation_of(*carry.angles)
        if not np.isfinite(pose).all() or angle_between(pose[:3, :3], rotation) > ROT_TOL:
            raise CallFailed("NotExecuted", "Loaded wrist orientation changed. Verify the grip before moving.")
        current = pose[:3, 3]
        above = (*release[:2], max(current[2], carry.height, release[2] + carry.retreat))
        # Closing can change the grasp offset and a new measurement can move
        # the goal. Check the exact remaining legs together before the first goto.
        points = [above, release, above]
        if above[2] > current[2] + span / 2:
            points.insert(0, (*current[:2], above[2]))
        if not placement_reachable(self.host, arm, points, rotation, support=carry.support):
            raise CallFailed("NotExecuted", "No clear placement and retreat path from the current grip. "
                             "Keep holding and check for a reachable support allowed by the task.")
        for point in points[:-1]:
            self._go(arm, point, carry.angles)
        target = carry.target if destination is None else getattr(destination, "id", None)
        self._open(arm, target)
        self._go(arm, points[-1], carry.angles)
        self._look(arm, "after release, verify placement")
        if target is not None and not self.carries:
            pre = (*release[:2], release[2] + carry.retreat)
            status = clear_after_release(self.host, arm, above, pre)
            self.host.log(dict(kind="post_release_clearance", arm=arm, status=status,
                               target=target, step=self.host.snap.step))
        return dict(arm=arm, status="released_unverified", source=carry.source, target=target,
                    support=goal, pad=release.tolist(), relation="on", relation_verified=None)
