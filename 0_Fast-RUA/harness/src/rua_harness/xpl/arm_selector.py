"""Choose an idle arm from current measurements, without issuing robot commands."""
from __future__ import annotations

from math import dist

import numpy as np

from ..geometry import homogeneous
from ..kernel.host import CallFailed
from ..motion import ik
from ..motion.chain import arm_gap, link_points
from ..motion.grasp_geometry import path_clears_table
from ..motion.pose import rotation_of
from ..motion.rim import _ARM_GAP
from ..robot.results import Thing
from .grasp_planner import GraspPlanner
from .oblique import _poses, _wrist, view_geometry
from .rim_vision import initial
from .scene_review import _finite, _free


def _geometry(host, obj):
    # initial() may remeasure old objects. Selection must never do that.
    if (not isinstance(obj, Thing) or obj.seq != host.snap.seq or obj.step != host.snap.step
            or not obj.found or obj.size is None or len(obj.size) != 3 or obj.center_xyz is None
            or len(obj.center_xyz) != 3 or not all(map(_finite, (*obj.center_xyz, *obj.size, obj.top)))
            or min(obj.size) <= 0):
        raise CallFailed("NotExecuted", "Use a current measured object before selecting an arm.")
    try:
        return initial(host, obj)
    except ValueError as exc:
        raise CallFailed("NotExecuted", str(exc)) from exc


def _preview(chain, q, obstacle, head, target, index):
    """Probe side views with single-seed IK. A miss is inconclusive, not a veto."""
    for point, angles in _poses(chain.rig, chain.name, target, index):
        if not view_geometry(_wrist(chain.name, chain.rig, point, angles), head, target):
            continue
        sol = ik.refine(chain, homogeneous(rotation_of(*angles), point), q, iterations=30)
        if not (sol.reached and sol.clear and chain.within_range(sol.q)):
            continue
        # Samples are a ranking hint. The actual driver solves and checks
        # the complete path separately, including any intermediate waypoints.
        samples = np.linspace(q, sol.q, 6)[1:]
        if (path_clears_table(chain, samples)
                and all(arm_gap(link_points(chain, p), obstacle) >= _ARM_GAP for p in samples)):
            return sol.q
    return None


class ArmSelector:
    def __init__(self, session):
        self.session = session

    def select(self, source, destination=None, *, inspect=False, grasp_mode="auto", lift_height_m=None) -> str:
        host = self.session.host
        manager = self.session.manipulation
        shape = _geometry(host, source)
        support = _geometry(host, destination) if destination is not None else None
        try:
            mode = GraspPlanner(host).route(source, grasp_mode)
        except ValueError as exc:
            raise CallFailed("NotExecuted", str(exc)) from exc
        hands = host._state().arms
        chains = host.driver.chains
        arms = host.rig.arms
        joints = {a: host.snap.arms[a].joints for a in arms}
        if not all(np.isfinite(q).all() for q in joints.values()):
            raise CallFailed("NotExecuted", "Check both arm positions before moving.")
        links = {a: link_points(chains[a], joints[a]) for a in arms}
        gap = arm_gap(*(links[a] for a in arms))
        if gap < _ARM_GAP:
            raise CallFailed("NotExecuted", "Separate the arms before approaching an object.")

        candidates, decisions = [], {}
        retry_error = None
        for arm in arms:
            chain = chains[arm]
            if arm in manager.carries or not _free(hands.get(arm)):
                decisions[arm] = dict(excluded="occupied_or_unconfirmed")
                continue
            if not chain.within_range(joints[arm], slack=ik.ROT_TOL):
                decisions[arm] = dict(excluded="joint_limit")
                continue
            failed_path = False
            if not inspect:
                # attempt() only checks the existing retry key. Don't keep
                # selecting a hand the guarded executor must decline.
                try:
                    key = manager.state.attempt("pick_and_place" if support else "pick_object",
                                                arm, source, destination, mode, lift_height_m=lift_height_m)
                except CallFailed as exc:
                    retry_error = exc
                    decisions[arm] = dict(excluded="retry_limit")
                    continue
                previous = manager.state.unreachable.get(arm)
                failed_path = bool(support and previous and previous.same_transfer(key))
            # The first joint's origin is fixed. Even perfect alignment of
            # all subsequent links cannot extend past this sphere.
            shoulder = chain.frames(joints[arm])[0][:3, 3]
            reach = sum(np.linalg.norm(j.origin[:3, 3]) for j in chain.joints[1:])
            reach += host.rig.grasp_reach + ik.POS_TOL
            offset = shape.radius if mode == "rim" else 0.
            # Use horizontal distances as lower bounds, allowing an off-centre
            # grasp at both ends. An inspection need not touch the object.
            near = dist(shoulder[:2], source.center[:2])
            far = dist(shoulder[:2], destination.center[:2]) if support else 0.
            if not inspect and max(near, far) > reach + offset:
                decisions[arm] = dict(excluded="outside_reach")
                continue
            # The closest base generally owns the source. Prefer the shorter
            # transfer and less repositioning when both sides are plausible.
            travel = dist(hands[arm].at, source.center)
            cost = near + .35 * far + .15 * travel
            decisions[arm] = dict(source_m=round(near, 4), destination_m=round(far, 4),
                                  hand_m=round(travel, 4), cost=round(cost, 4))
            if failed_path:
                decisions[arm]["previous_path_failed"] = True
            candidates.append((failed_path, cost, arm))

        if not candidates:
            if retry_error is not None:
                raise retry_error
            raise CallFailed("NotExecuted", "No confirmed open, empty arm in reach of the requested objects.")

        head = host.cameras_now(["head"])["head"]
        # Match the manipulation sequence: inspect support first, then source.
        targets = [support, shape] if support else [shape]
        ranked = []
        for failed_path, cost, arm in sorted(candidates):
            other = next(a for a in arms if a != arm)
            index = manager.state.view_index(arm)
            q, missed = joints[arm], 0
            for target in targets:
                preview = _preview(chains[arm], q, links[other], head, target, index)
                if preview is None:
                    missed += 1
                else:
                    q = preview
            decisions[arm]["unverified_views"] = missed
            ranked.append((failed_path, missed, cost, arm))
            if not missed:
                break
        _, missed, _, chosen = min(ranked)
        host.log(dict(kind="arm_selected", arm=chosen, source=source.id, candidates=decisions,
                      destination=destination.id if support else None, inspect=inspect,
                      arm_gap_m=round(gap, 4), unverified_views=missed, step=host.snap.step))
        return chosen
