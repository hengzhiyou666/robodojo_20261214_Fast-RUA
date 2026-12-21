"""Advisory GraspGenX votes for feasible rim grasps.

The managed policy provides a current RGB scene. Shape-only callers can
still explicitly run the original prior without observed obstacles.
"""
from __future__ import annotations

from time import monotonic

import numpy as np

from ..motion.grasp_geometry import PAD_LENGTH_M, TABLE_MARGIN_M, grasp_metrics
from ..motion.rig import ROBODOJO
from .wrist_graspgen import generate


def _shell(center, radius, top, height):
    """Sample both sides of a flared wall, its lip and the inside bottom.

    Only the outside radius and vertical extent come from measurements.
    The foot radius, taper and thickness are deliberately approximate.
    """
    if (center.shape != (2,) or not np.isfinite([*center, radius, top, height]).all()
            or radius <= 0 or height <= 0):
        raise ValueError("Expected a finite measured centre, positive radius and height in metres")
    theta = np.arange(96) * (2 * np.pi / 96)
    unit = np.column_stack((np.cos(theta), np.sin(theta)))
    thickness = min(.004, .07 * radius, .12 * height)
    t = np.linspace(0, 1, 24)
    # Same ambiguous-wall prior as motion.rim. A two-view rim supplies
    # diameter and height, not the profile inside the opening.
    foot = radius - min(radius / 3, height * np.tan(np.deg2rad(30)))
    outer = foot + (radius - foot) * t
    radii = np.r_[outer, outer - thickness, radius - thickness / 2,
                  np.linspace(.05 * radius, foot - thickness, 6)]
    levels = np.r_[t * height, thickness + t * (height - thickness), height,
                   np.full(6, thickness)]
    xy = center + radii[:, None, None] * unit
    return np.column_stack((xy.reshape(-1, 2), np.repeat(top - height + levels, len(theta))))


def _votes(center, radius, goals, pool, event, rig, top):
    """Weight nearby downward grasps whose closing axis spans the rim."""
    poses = pool["grasp_world"]
    # The X5 generator returns world-from-link6, not the commanded pad centre.
    pads = poses[:, :3, 3] + rig.grasp_reach * poses[:, :3, 0]
    clearance, depth, engagement = grasp_metrics(rig, pads, poses[:, :3, :3], top)
    table_ok = clearance >= TABLE_MARGIN_M
    free = pool["occupied_voxels"] == 0
    event.update(table_rejected=int((~table_ok).sum()), background_rejected=int((~free).sum()),
                 table_only_rejected=int((~table_ok & free).sum()), table_margin_m=TABLE_MARGIN_M)
    radial = goals[:, :2] - center
    offset = np.linalg.norm(radial, axis=1)
    radial /= np.maximum(offset, 1e-9)[:, None]
    # The fingers are interchangeable. Downward +X, closing axis +/-Y.
    down = -poses[:, 2, 0]
    alignment = np.abs(radial @ poses[:, :2, 1].T)
    delta = goals[:, None, :] - pads
    dist = np.linalg.norm(delta[:, :, :2], axis=2)
    dz = np.abs(delta[:, :, 2])
    valid = ((down >= .72) & free & table_ok & (depth > 0)
             & (alignment >= .75) & (dist <= min(.035, .55 * radius)) & (dz <= .04)
             & (offset[:, None] >= .55 * radius) & (offset[:, None] <= 1.20 * radius))
    proximity = np.exp(-.5 * ((dist / .018)**2 + (dz / .025)**2))
    votes = np.where(valid, proximity * alignment * down * pool["confidence"] * engagement, 0.)
    event["matched_proposals"] = int(valid.any(axis=0).sum())
    if votes.size and votes.max() > 0.:
        candidate, proposal = np.unravel_index(votes.argmax(), votes.shape)
        event.update(best_candidate=int(candidate), proposal_rank=int(proposal + 1),
                     confidence=float(pool["confidence"][proposal]), proposal_pad_xyz=pads[proposal].tolist(),
                     proposal_clearance_m=float(clearance[proposal]), effective_depth_m=float(depth[proposal]),
                     depth_score=float(engagement[proposal]))
    return np.clip(votes.max(axis=1, initial=0.), 0., 1.).tolist()


def rim_scores(center_xy, radius, top, height, candidates, *, log, scene_provider=None, rig=ROBODOJO) -> list[float]:
    """Score existing pad centres (world metres) once. Zero is no evidence."""
    started = monotonic()
    scores = [0.] * len(candidates)
    event = dict(kind="rim_graspgenx", input="estimated_thin_wall_from_rgb_hull",
                 background="unobserved", candidates=len(candidates))
    try:
        center = np.asarray(center_xy, float)
        if (center.shape != (2,) or not np.isfinite([*center, radius, top, height]).all()
                or radius <= 0 or height <= 0):
            raise ValueError("Invalid measured rim")
        goals = np.asarray(candidates, float)
        if not len(goals):
            event["status"] = "no_candidates"
        elif goals.shape != (len(candidates), 3) or not np.isfinite(goals).all():
            raise ValueError("Expected finite world XYZ pad centres")
        else:
            if scene_provider is None:
                target = _shell(center, float(radius), float(top), float(height))
                background = np.empty((0, 3))
            else:
                event.update(input="wrist_rgb_da3", background="unavailable")
                scene = scene_provider()
                target, background = scene.target.xyz_m, scene.background
                residual = scene.target.plane_median_abs_m
                if not len(background) or not np.isfinite(residual) or residual > PAD_LENGTH_M:
                    raise ValueError("Insufficient background or unreliable tabletop scale")
                event.update(background="wrist_rgb_da3", background_points=len(background),
                             plane_median_abs_m=residual, plane_p90_abs_m=scene.target.plane_p90_abs_m)
            event.update(center_xy=center.tolist(), radius=float(radius), top=float(top),
                         height=float(height), estimated_points=len(target))
            pool = generate(target, background, timeout=40)
            event.update(generated=len(pool["confidence"]),
                         max_confidence=float(pool["confidence"].max(initial=0.)))
            scores = _votes(center, float(radius), goals, pool, event, rig, top)
            event["status"] = "scored" if any(scores) else "no_match"
    except Exception as exc:
        # The optional worker cannot veto or replace a geometric candidate.
        event.update(status="unavailable", error=f"{type(exc).__name__}: {exc}"[:400])
    log({**event, "scores": scores, "s": round(monotonic() - started, 3)})
    return scores
