"""Deterministic, independent RGB fixtures for calibrated cameras.

The caller keeps scene geometry for scoring. The renderer exposes RGB and
two disjoint visible-pixel masks, never a depth image. Distances are metres.
"""
from __future__ import annotations

import cv2
import numpy as np

FAMILIES = ("box", "cylinder", "thin", "bowl", "tray", "socket", "ring", "rod")
_COLORS = ((207, 84, 53), (63, 125, 192), (49, 163, 130), (226, 163, 44),
           (139, 89, 172), (224, 221, 197), (78, 86, 107), (214, 102, 137))


def make_scene(family: str, index: int) -> dict:
    """Sample a tabletop object and a distractor. World yaw is measured from +X."""
    if family not in FAMILIES or not isinstance(index, int) or not 0 <= index < 10:
        raise ValueError("Expected a known family and integer index 0..9")
    seed = 127301 + FAMILIES.index(family) * 100 + index
    rng = np.random.default_rng(seed)
    mm = lambda a, b: float(rng.uniform(a, b)) / 1000
    x, y, z = mm(-130, 130), mm(-30, 100), .765
    yaw = float(rng.uniform(-85, 85))
    opening = floor = None
    taper = 0.
    if family in ("box", "thin", "tray"):
        length, width, height = mm(69, 96), mm(35, 57), mm(21, 50)
        if family == "thin":
            height = mm(6, 13)
        if family == "tray":
            width, height, lip = mm(51, 65), mm(20, 32), mm(5, 9)
            opening = [length - 2 * lip, width - 2 * lip]
            floor = z + mm(4, 8)
    elif family == "rod":
        length, width = mm(75, 106), mm(15, 26)
        height = width
    else:
        yaw = None
        length = width = mm(41, 73)
        height = mm(22, 50)
        if family == "bowl":
            length = width = mm(80, 106)
            height, taper = mm(30, 46), float(rng.uniform(.32, .49))
            opening = [length - 2 * mm(3, 6)] * 2
            floor = z + mm(5, 10)
        elif family == "socket":
            length = width = mm(58, 85)
            height = mm(22, 36)
            opening = [length * float(rng.uniform(.56, .74))] * 2
            floor = z + mm(4, 8)
        elif family == "ring":
            length = width = mm(52, 89)
            height = mm(8, 16)
            opening = [length * float(rng.uniform(.55, .75))] * 2
    # Bound the foreground extent so that the distractor never touches the object.
    c, s = np.abs(np.cos(np.radians(yaw or 0.))), np.abs(np.sin(np.radians(yaw or 0.)))
    extent = (s * length + c * width) / 2
    near = index in (3, 8)
    dx, dy, dz = mm(33, 52), mm(28, 43), mm(52, 76)
    offset = mm(-19, 19) if near else (-1)**index * mm(75, 121)
    gap = mm(5, 9) if near else mm(21, 51)
    color = (index + FAMILIES.index(family)) % len(_COLORS)
    other = dict(family="box", center_xy=[x + offset, float(y - extent - gap - dy / 2)],
                 size_xyz=[dx, dy, dz], yaw_deg=0., opening_xy=None, floor_z=None, table_z=z,
                 top_z=z + dz, taper=0., rgb=list(_COLORS[(color + 3) % len(_COLORS)]))
    return dict(family=family, index=index, center_xy=[x, y], top_z=z + height, table_z=z,
                size_xyz=[length, width, height], yaw_deg=yaw, opening_xy=opening, floor_z=floor,
                taper=taper, seed=seed, rgb=list(_COLORS[color]), distractor=other)


def _intersect(obj, camera, direction, plane_x, plane_y, nearest, rgb, labels, label):
    """Nearest positive ray intersection with closed sides, lip, and cavity."""
    length, width, height = obj["size_xyz"]
    cx, cy = obj["center_xy"]
    z0 = obj["table_z"]
    angle = np.deg2rad(obj["yaw_deg"] or 0.)
    c, s = np.cos(angle), np.sin(angle)
    family = obj["family"]
    rect = family in ("box", "tray", "thin")
    # A soft tabletop shadow is fixed in world space across all views.
    ax, ay = plane_x - cx - .23 * height, plane_y - cy - .14 * height
    sx, sy = (ax * c + ay * s) * 2 / length, (ay * c - ax * s) * 2 / width
    footprint = np.maximum(abs(sx), abs(sy)) if rect or family == "rod" else np.hypot(sx, sy)
    if family == "ring":
        footprint = np.maximum(footprint, 1 + obj["opening_xy"][0] / length - footprint)
    shadow = np.maximum(0., np.minimum(1., (1.14 - footprint) / .24)) * (labels == 0)
    rgb *= 1 - .24 * shadow[..., None]

    # Restrict ray tests to the projected bounding cube.
    corners = np.indices((2, 2, 2)).reshape(3, -1).T - .5
    corners *= (length, width, height)
    corners = corners @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.]])
    uv, depth = camera.project(corners + [cx, cy, z0 + height / 2])
    if depth.min() <= 0:
        raise ValueError("Fixture intersects camera plane")
    x1, y1 = np.floor(uv.min(axis=0)).astype(int).clip(min=0)
    x2, y2 = np.ceil(uv.max(axis=0)).astype(int) + 1
    if x2 <= x1 or y2 <= y1 or x1 >= camera.width or y1 >= camera.height:
        return
    roi = np.s_[y1:y2, x1:x2]
    best, color, classes = nearest[roi], rgb[roi], labels[roi]
    dx, dy, oz = camera.position - [cx, cy, z0]
    ox, oy = dx * c + dy * s, dy * c - dx * s
    dx, dy, vz = (d[roi] for d in direction)
    vx, vy = dx * c + dy * s, dy * c - dx * s
    if family == "rod":
        # Reuse the vertical cylinder routine with local X as the cylinder axis.
        ox, oy, oz = oy, oz - height / 2, ox + length / 2
        vx, vy, vz = vy, vz, vx
        length, height = width, length

    def hit(t, inside, light):
        mask = inside & (t > 0) & (t < best)
        best[mask] = t[mask]
        classes[mask] = label
        factor = light if np.isscalar(light) else light[mask, None]
        color[mask] = np.asarray(obj["rgb"]) * factor

    def top(z, a, b, hole, light):
        t = (z - oz) / vz
        x, y = ox + t * vx, oy + t * vy
        def inside(w, h):
            if rect:
                return (abs(x) <= w / 2) & (abs(y) <= h / 2)
            return x*x + y*y <= (w / 2)**2
        visible = inside(a, b)
        if hole:
            visible &= ~inside(*hole)
        hit(t, visible, light)

    def sides(a, b, bottom, inward):
        if rect:
            for p, v, q, w, along, across, shade in (
                    (ox, vx, oy, vy, a, b, .72), (oy, vy, ox, vx, b, a, .83)):
                for sign in (-1, 1):
                    t = (sign * along / 2 - p) / v
                    z = oz + vz * t
                    hit(t, (abs(q + w * t) <= across / 2) & (z >= bottom) & (z <= height),
                        shade + .05 * sign - .21 * inward)
            return
        # Frustum radius is linear in height. Zero slope gives a cylinder.
        slope = obj["taper"]
        r = a / 2 + slope * (oz - height)
        aa = vx**2 + vy**2 - (slope * vz)**2
        bb = ox * vx + oy * vy - slope * vz * r
        cc = ox**2 + oy**2 - r**2
        disc = bb**2 - aa * cc
        root = np.sqrt(np.maximum(disc, 0.))
        for sign in (-1, 1):
            t = np.where(abs(aa) < 1e-12, -cc / (2 * bb), (-bb + sign * root) / aa)
            x, y, z = ox + t * vx, oy + t * vy, oz + t * vz
            directional = y if family == "rod" else .8 * x + .6 * y
            light = .79 + .19 * directional / np.maximum(np.hypot(x, y), .0001)
            hit(t, (disc >= 0) & (z >= bottom) & (z <= height), light - .24 * inward)

    opening = obj["opening_xy"]
    with np.errstate(divide="ignore", invalid="ignore"):
        top(height, length, width, opening, 1. if family != "rod" else .69)
        sides(length, width, 0, False)
        if family == "rod":
            top(0, length, width, None, .69)
        if opening:
            bottom = (obj["floor_z"] or z0) - z0
            sides(*opening, bottom, True)
            if obj["floor_z"] is not None:
                inset = 2 * obj["taper"] * (height - bottom)
                top(bottom, opening[0] - inset, opening[1] - inset, None, .81)


def render(scene, camera):
    """Return uint8 RGB, visible target mask, and visible bare support mask."""
    h, w = camera.height, camera.width
    u = (np.arange(w)[None, :] - camera.cx) / camera.fx
    v = (camera.cy - np.arange(h)[:, None]) / camera.fy
    direction = tuple(a * u + b * v - d for a, b, d in camera.pose[:3, :3])
    if direction[2].max() >= 0 or camera.position[2] <= scene["table_z"]:
        raise ValueError("Synthetic camera must look down onto the support")
    nearest = (scene["table_z"] - camera.position[2]) / direction[2]
    x, y = [camera.position[i] + nearest * direction[i] for i in (0, 1)]
    grain = .045 * np.sin(372 * y + 5 * np.sin(15 * x)) + .022 * np.sin(1623 * y + 32 * x)
    grain += .035 * ((np.floor(x / .043) + np.floor(y / .043)) % 2)
    light = .95 + .065 * np.sin(11 * x - 5 * y) + grain
    rgb = light[..., None] * np.array([196., 171., 137.])
    labels = np.zeros((h, w), np.uint8)
    for label, obj in enumerate((scene, scene["distractor"]), start=1):
        _intersect(obj, camera, direction, x, y, nearest, rgb, labels, label)
    rng = np.random.default_rng(scene["seed"])
    rgb += rng.normal(0., 1.75, (h, w, 1))
    rgb = cv2.GaussianBlur(np.clip(rgb, 0, 255).astype(np.uint8), (3, 3), .65)
    return rgb, labels == 1, labels == 0
