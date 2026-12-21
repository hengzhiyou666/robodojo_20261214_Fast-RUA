"""Independent X5 table clearance and pad engagement in world metres."""

from functools import lru_cache

import numpy as np

from .rig import Rig

TABLE_MARGIN_M = 0.002  # one position tolerance above the calibrated support
PAD_BACK_M = 0.004
PAD_LENGTH_M = 0.015
_PAD_START_M = 0.1426  # proximal edge of the working face, in link6
_PAD_HALF_WIDTH_M = 0.011


@lru_cache(maxsize=1)
def _hand_vertices():
    """Hand, wrist camera and both fingers in link6 coordinates.

    Include both ends of the finger slide. Height is affine in the slide
    distance, so these two poses bound closure at every intermediate gap.
    """
    from ..vision.robotmask import FINGER_LIMIT, load_model

    model = load_model()
    vertices = []
    for part in model.parts:
        if part.link == "link6":
            vertices.append(part.verts.T)
        elif part.link in model.finger_origins:
            origin = model.finger_origins[part.link]
            for travel in FINGER_LIMIT:
                moved = part.verts.T + travel * model.finger_axes[part.link]
                vertices.append(moved @ origin[:3, :3].T + origin[:3, 3])
    return np.concatenate(vertices)


def table_clearance(rig: Rig, pads, rotations) -> np.ndarray:
    """Lowest signed height of each X5 hand over the infinite tabletop plane."""
    pads, rotations = np.asarray(pads, float), np.asarray(rotations, float)
    if (pads.ndim != 2 or pads.shape[1] != 3 or rotations.shape != (len(pads), 3, 3)
            or not np.isfinite(pads).all() or not np.isfinite(rotations).all()
            or not np.isfinite(rig.table_z)):
        raise ValueError("Expected finite pad positions, rotations and table height.")
    vertical = rotations[:, 2]
    flange = pads[:, 2] - rig.grasp_reach * vertical[:, 0]
    lowest = np.einsum("ij,kj->ik", vertical, _hand_vertices()).min(axis=1)
    # Also bound the distal backs using the nominal open width and reach.
    # Both are rounded up slightly compared with the simplified mesh.
    tip = (rig.tip_reach * vertical[:, 0]
           - (rig.gripper.open_gap_m / 2 + PAD_BACK_M) * abs(vertical[:, 1]))
    return flange + np.minimum(lowest, tip) - rig.table_z


def grasp_metrics(rig: Rig, pads, rotations, top: float):
    """Return clearance, effective depth and depth score for N pad poses.

    Depth measures how far the shallowest edge of the working face reaches
    below the rim at nominal closure on a thin wall. Unknown wall thickness,
    slip and actual contact are not observable here. A full pad length of
    engagement saturates the score. Always gate clearance independently.
    """
    pads, rotations = np.asarray(pads, float), np.asarray(rotations, float)
    clearance = table_clearance(rig, pads, rotations)
    if not np.isfinite(top):
        raise ValueError("Expected a finite rim height.")
    dz = rotations[:, 2, 0]
    raised_edge = np.maximum((_PAD_START_M - rig.grasp_reach) * dz,
                             (rig.tip_reach - rig.grasp_reach) * dz)
    raised_edge += _PAD_HALF_WIDTH_M * abs(rotations[:, 2, 2])
    depth = top - pads[:, 2] - raised_edge
    return clearance, depth, np.clip(depth / PAD_LENGTH_M, 0., 1.)


def path_clears_table(chain, joints) -> bool:
    """Check sampled joint targets including the start of the move."""
    hands = np.stack([chain.grasp_pose(q) for q in joints])
    clearance = table_clearance(chain.rig, hands[:, :3, 3], hands[:, :3, :3])
    return bool(np.all(clearance >= TABLE_MARGIN_M))
