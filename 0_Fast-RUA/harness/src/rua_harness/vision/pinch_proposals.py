"""Current-view GraspGenX suggestions for an X5 exterior grasp.

All coordinates use world metres. A returned pose still needs the planner's
opposed contact, uncertainty, joint, arm clearance and carry-path checks.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from itertools import product
import os
from time import monotonic

import numpy as np

from ..motion.grasp_geometry import PAD_LENGTH_M, TABLE_MARGIN_M, table_clearance
from ..motion.ik import POS_TOL
from ..motion.rig import Rig
from ..robot.results import Thing
from .robotmask import FINGER_LIMIT, load_model
from .wrist_graspgen import generate


BACKGROUND_COLLISION_ENV = "RUA_GRASP_BACKGROUND_COLLISION"


def background_collision_enabled() -> bool:
    """An invalid override retains the full collision checks."""
    return os.getenv(BACKGROUND_COLLISION_ENV, "0") != "0"


@dataclass(frozen=True)
class Proposal:
    pad: tuple[float, float, float]
    pre: tuple[float, float, float]
    rotation: np.ndarray
    score: float


# Local separating axes. Include the box axes and the face/body diagonals.
_AXES = np.vstack((np.eye(3), [d for d in product((-1, 0, 1), repeat=3)
                                 if d > (0, 0, 0) and d.count(0) < 2])).T
_AXES /= np.linalg.norm(_AXES, axis=0)


@lru_cache(maxsize=1)
def _bounds():
    """Enclose individual X5 hand parts in link6. Preserve the open jaw gap."""
    model = load_model()
    parts = []
    for part in model.parts:
        if part.link == "link6":
            points = part.verts.T
            close = None
        elif part.link in model.finger_origins:
            origin = model.finger_origins[part.link]
            axis = model.finger_axes[part.link]
            points = (part.verts.T + FINGER_LIMIT[1] * axis) @ origin[:3, :3].T + origin[:3, 3]
            close = (FINGER_LIMIT[0] - FINGER_LIMIT[1]) * axis @ origin[:3, :3].T @ _AXES
        else:
            continue
        limits = points @ _AXES
        parts.append((limits.min(axis=0) - POS_TOL, limits.max(axis=0) + POS_TOL, close))
    lo = np.min([part[0][:3] for part in parts], axis=0)
    hi = np.max([part[1][:3] for part in parts], axis=0)
    return parts, lo, hi


@dataclass
class PinchEvidence:
    proposals: list[Proposal] = field(default_factory=list)
    _obstacles: np.ndarray | None = field(default=None, repr=False)
    _reach: float = 0.

    @property
    def observed(self) -> bool:
        return self._obstacles is not None

    def clear(self, pre, pad, rotation) -> bool:
        """Extra veto for analytic and generated candidates, independent of table geometry.

        For constant rotation, each moving vertex projects linearly onto every
        axis. Endpoint extrema bound the entire translation. At the final pose,
        also check the swept finger volume through closure.
        """
        if self._obstacles is None or not len(self._obstacles):
            return True
        local = (self._obstacles - pad) @ rotation
        local[:, 0] += self._reach
        approach = (np.asarray(pre) - pad) @ rotation @ _AXES
        # The Cartesian axes cheaply exclude distant points before the
        # diagonal tests. Use the same projections for all parts and sweeps.
        parts, lower, upper = _bounds()
        low = lower + np.minimum(approach[:3], 0)
        high = upper + np.maximum(approach[:3], 0)
        nearby = ((low <= local) & (local <= high)).all(axis=1)
        if not nearby.any():
            return True
        projected = local[nearby] @ _AXES
        for lo, hi, close in parts:
            for delta in ((approach,) if close is None else (approach, close)):
                inside = ((projected >= lo + np.minimum(delta, 0)) &
                          (projected <= hi + np.maximum(delta, 0)))
                if inside.all(axis=1).any():
                    return False
        return True


def _scene(rig, thing, scene_provider):
    """Corroborate the DA3 scene with the independent multi-view silhouette."""
    if (not thing.found or thing.warning or thing.on != "table" or not thing.size
            or thing.err_mm is None or thing.err_mm < 0 or min(thing.size) <= 0
            or not np.isfinite([*thing.center, *thing.size, thing.top, thing.err_mm, rig.table_z]).all()
            or not thing.round and (thing.grip_yaw is None or not np.isfinite(thing.grip_yaw))
            or any(mask.cam != cam or mask.seq != thing.seq or not 0 <= mask.robot_share <= .25
                   for cam, mask in thing.masks.items())):
        raise ValueError("Need a clear, current measurement of a tabletop object")
    scene = scene_provider()  # The host checks the wrist mask against its current frame.
    cloud = scene.target
    target, background = cloud.xyz_m, scene.background
    for points, minimum in ((target, 100), (background, 1)):
        if (points.ndim != 2 or points.shape[1] != 3 or len(points) < minimum
                or not np.isfinite(points).all()):
            raise ValueError("Missing or invalid target or background cloud")
    median, p90 = cloud.plane_median_abs_m, cloud.plane_p90_abs_m
    length, width, height = thing.size
    if (not 0 <= median <= min(PAD_LENGTH_M, height / 2)
            or not median <= p90 <= 2 * PAD_LENGTH_M
            or not np.isfinite(cloud.scale) or cloud.scale <= 0
            or min(cloud.fit_pixels, cloud.check_pixels) < 128):
        raise ValueError("Unreliable tabletop scale")
    # A single visible face can be off-centre, so use containment rather
    # than fitting a second centre to a partial view.
    allowance = p90 + POS_TOL + float(thing.err_mm) / 1000
    xy = target[:, :2] - thing.center[:2]
    if thing.round:
        near = np.linalg.norm(xy, axis=1) <= max(length, width) / 2 + allowance
    else:
        yaw = np.deg2rad(thing.grip_yaw)
        x, y = np.cos(yaw), np.sin(yaw)
        near = ((np.abs(xy @ [x, y]) <= width / 2 + allowance) &
                (np.abs(xy @ [-y, x]) <= length / 2 + allowance))
    near &= (target[:, 2] > rig.table_z + median) & (target[:, 2] <= thing.top + allowance)
    if near.mean() < .5 or np.ptp(target[near], axis=0).max() < POS_TOL:
        raise ValueError("Wrist cloud disagrees with measured object")
    return scene


def _filter(rig, thing, pool, evidence, event, *, collision_enabled):
    poses = pool["grasp_world"]
    rotations = poses[:, :3, :3]
    pads = poses[:, :3, 3] + rig.grasp_reach * rotations[:, :, 0]
    pres = pool["pregrasp_world"][:, :3, 3] + rig.grasp_reach * rotations[:, :, 0]
    # The worker guarantees a straight approach at fixed orientation.
    # Distance from the plane is affine over this segment for every vertex.
    clearance = np.minimum(table_clearance(rig, pads, rotations), table_clearance(rig, pres, rotations))
    occupied = pool["occupied_voxels"] != 0
    free = ~occupied if collision_enabled else np.ones(len(poses), dtype=bool)
    table_ok = clearance >= TABLE_MARGIN_M
    risk = pool["risk"]
    confidence = pool["confidence"]
    valid_risk = (risk >= 0) & (risk <= 1)
    if collision_enabled:
        scores = confidence - risk
        useful = valid_risk & (scores > 0)
    else:
        # Background risk only reduces priority while its veto is disabled.
        scores = confidence * (1 - risk)
        useful = valid_risk & (confidence > 0)
    radius = np.linalg.norm(thing.size) / 2 + PAD_LENGTH_M
    near = np.linalg.norm(pads - thing.center, axis=1) <= radius
    event.update(generated=len(poses), table_rejected=int((~table_ok).sum()),
                 background_occupied=int(occupied.sum()), background_rejected=int((~free).sum()), sweep_rejected=0,
                 off_target=int((~near).sum()), unscored=int((~useful).sum()))
    proposals = []
    for i in np.flatnonzero(free & table_ok & useful & near):
        if not evidence.clear(pres[i], pads[i], rotations[i]):
            event["sweep_rejected"] += 1
            continue
        proposals.append(Proposal(tuple(map(float, pads[i])), tuple(map(float, pres[i])),
                                  rotations[i].copy(), float(scores[i])))
    return sorted(proposals, key=lambda p: -p.score)


def pinch_proposals(rig: Rig, thing: Thing, *, scene_provider, log) -> PinchEvidence:
    """Run at most one depth and one grasp inference for the current wrist view."""
    started = monotonic()
    collision_enabled = background_collision_enabled()
    event = dict(kind="pinch_graspgenx", input="wrist_rgb_da3", background="unavailable",
                 background_collision_enabled=collision_enabled)
    evidence = PinchEvidence()
    try:
        scene = _scene(rig, thing, scene_provider)
        cloud, background = scene.target, scene.background
        # Preserve the entire background for the worker. For the secondary
        # geometric test distinguish obstacles from support depth noise.
        threshold = rig.table_z + max(TABLE_MARGIN_M, cloud.plane_p90_abs_m)
        obstacles = background[background[:, 2] > threshold]
        if collision_enabled:
            evidence = PinchEvidence(_obstacles=obstacles, _reach=rig.grasp_reach)
        event.update(background="wrist_rgb_da3", background_points=len(background),
                     obstacle_points=len(obstacles), estimated_points=len(cloud.xyz_m),
                     plane_median_abs_m=float(cloud.plane_median_abs_m),
                     plane_p90_abs_m=float(cloud.plane_p90_abs_m))
        pool = generate(cloud.xyz_m, background, timeout=40)
        evidence.proposals = _filter(rig, thing, pool, evidence, event, collision_enabled=collision_enabled)
        event["status"] = "proposed" if evidence.proposals else "no_match"
    except Exception as exc:
        # Even when the isolated generator is unavailable, retain a validated
        # scene to check the planner's analytic approaches.
        event.update(status="unavailable", error=f"{type(exc).__name__}: {exc}"[:400])
    log({**event, "proposals": len(evidence.proposals), "s": round(monotonic() - started, 3)})
    return evidence
