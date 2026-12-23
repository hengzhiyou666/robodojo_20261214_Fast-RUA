"""Synthetic tabletop RGB and per-instance masks from a scenario's geometric state.

The painter's algorithm is sufficient for the simple separate or stacked
solids in this generator. Images contain no annotations. Masks are an
internal fixture for the observation adapter, not visual input to the model.

Coordinates are metres and yaw is in degrees. Object z is its bottom height
above the table. State.held is an object ID. State.occluder may be an object
ID or collection of IDs whose line of sight is blocked by a robot wrist.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import cos, radians, sin

import cv2
import numpy as np


PALETTE = {
    "red": (221, 50, 45),
    "orange": (237, 138, 38),
    "yellow": (233, 219, 36),
    "green": (48, 190, 91),
    "cyan": (42, 198, 193),
    "teal": (41, 144, 126),
    "blue": (48, 101, 215),
    "purple": (137, 60, 206),
    "pink": (226, 109, 165),
    "white": (233, 233, 227),
    "black": (42, 42, 48),
    "gray": (133, 138, 142),
    "silver": (158, 165, 169),
    "brown": (152, 90, 50),
    "beige": (206, 181, 143),
}
_TABLE = np.array([[-.68, -.12, 0], [.68, -.12, 0], [.68, .77, 0], [-.68, .77, 0]])
_FACES = 24


def _unit(vectors):
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-12)


@dataclass
class _Camera:
    eye: np.ndarray
    image_axes: np.ndarray
    focal: float
    center: np.ndarray

    def project(self, points):
        cam = (points - self.eye) @ self.image_axes.T
        depths = cam[..., 2]
        image = self.center + self.focal * cam[..., :2] / np.maximum(depths, .015)[..., None]
        return image, depths


def _camera(rng, name, focus, width, height):
    if name == "head":
        target = np.array([rng.uniform(-.018, .018), rng.uniform(.255, .290), .018])
        eye = target + [rng.uniform(-.11, .11), rng.uniform(-.45, -.36), rng.uniform(.63, .76)]
        focal = rng.uniform(.89, 1.00) * width
    else:
        target = np.asarray(focus, dtype=float)
        side = -1 if name == "left_wrist" else 1
        angle = radians(rng.uniform(30, 44))
        distance = rng.uniform(.31, .38)
        eye = target + distance * np.array([side * .43 * cos(angle), -.903 * cos(angle), sin(angle)])
        focal = rng.uniform(.81, .93) * width
    forward = _unit(target - eye)
    right = _unit(np.cross(forward, [0, 0, 1]))
    down = np.cross(forward, right)
    return _Camera(eye, np.stack([right, down, forward]), focal, np.array([width / 2, height / 2]))


def _polygon(vertices, outward, material=1.):
    """Orient a quad or triangle outward; repeat the final vertex for triangles."""
    quad = np.asarray(vertices, dtype=np.float32)
    if np.cross(quad[1] - quad[0], quad[2] - quad[0]) @ outward < 0:
        quad = quad[::-1]
    if len(quad) == 3:
        quad = np.concatenate([quad, quad[-1:]], axis=0)
    return quad, material


def _box():
    from itertools import product

    signs = list(product((-1, 1), repeat=3))
    edge = .045

    def vertex(axis, sign):
        offset = np.full(3, .5 - edge)
        offset[axis] = .5
        return offset * sign + [0, 0, .5]

    # Six flat faces, twelve bevel faces and eight beveled corners.
    for axis in range(3):
        for sign in (-1, 1):
            other = [(axis + 1) % 3, (axis + 2) % 3]
            points = []
            for a, b in ((-1, -1), (-1, 1), (1, 1), (1, -1)):
                direction = np.ones(3)
                direction[axis] = sign
                direction[other] = (a, b)
                points.append(vertex(axis, direction))
            yield _polygon(points, sign * np.eye(3)[axis])
    for axis in range(3):
        a, b = (axis + 1) % 3, (axis + 2) % 3
        for sa, sb in product((-1, 1), repeat=2):
            direction = np.zeros(3)
            direction[a], direction[b] = sa, sb
            low, high = direction.copy(), direction.copy()
            low[axis], high[axis] = -1, 1
            yield _polygon((vertex(a, low), vertex(a, high), vertex(b, high), vertex(b, low)),
                           direction)
    for direction in signs:
        yield _polygon([vertex(i, direction) for i in range(3)], direction)


def _revolve(profile):
    """Lathe a profile in bottom-to-rim-to-inner-floor order."""
    angles = np.linspace(0, 2 * np.pi, _FACES, endpoint=False)
    radial = np.column_stack((np.cos(angles), np.sin(angles), np.zeros(_FACES)))
    for (r0, h0), (r1, h1) in zip(profile, profile[1:]):
        a = .5 * r0 * radial + [0, 0, h0]
        b = .5 * r1 * radial + [0, 0, h1]
        # Tangent direction crossed with ascending outer wall faces outward.
        for k in range(len(angles)):
            j = (k + 1) % len(angles)
            if r0 == 0:
                vertices = (a[k], b[j], b[k], b[k])
            elif r1 == 0:
                vertices = (a[k], a[j], b[k], b[k])
            else:
                vertices = (a[k], a[j], b[j], b[k])
            yield np.asarray(vertices, dtype=np.float32), 1.


def _frame(layout, material=1.):
    """Parts of a hollow rectangular tray or a slot."""
    for x, y, z, length, width, height in layout:
        for face, value in _box_faces():
            yield face * [length, width, height] + [x, y, z], value * material


@lru_cache(maxsize=1)
def _box_faces():
    return tuple(_box())


@lru_cache(maxsize=1)
def _arc():
    angles = np.linspace(0, 2 * np.pi, 25)
    return np.cos(angles), np.sin(angles)


def _handle(radius, minor):
    """Open loop in the vertical x,z plane, integrated into the cup wall."""
    ca, sa = _arc()
    rings = [
        np.array([.50 + (radius + minor * cos(v)) * ca, np.full_like(ca, minor * sin(v)),
                  .61 + (1.30 * radius + minor * cos(v)) * sa]).T
        for v in np.linspace(0, 2 * np.pi, 9)
    ]
    for a, b in zip(rings, rings[1:]):
        for i in range(len(a) - 1):
            yield np.asarray((a[i], b[i], b[i + 1], a[i + 1]), dtype=np.float32), .96


def _faces(shape):
    if shape in {"box", "block", "cube", "board", "lid", "plate", "remote", "part"}:
        return _box_faces()
    if shape in {"tray", "slot", "container", "bin"}:
        rim = .14 if shape == "slot" else .085
        inside = 1 - 2 * rim
        floor = .15
        offset = (1 - rim) / 2
        return _frame(((0, 0, 0, 1, 1, floor),
                       (-offset, 0, floor, rim, 1, 1 - floor),
                       (offset, 0, floor, rim, 1, 1 - floor),
                       (0, -offset, floor, inside, rim, 1 - floor),
                       (0, offset, floor, inside, rim, 1 - floor)))
    if shape == "key":
        return _frame(((-.296, 0, 0, .408, 1, 1),
                       (.136, 0, 0, .568, .51, .76),
                       (.432, .06, 0, .136, .68, .76)))
    if shape == "sphere":
        profile = [(sin(t) if i not in (0, 10) else 0., (1. - cos(t)) / 2.)
                   for i, t in enumerate(np.linspace(0, np.pi, 11))]
    elif shape == "ring":
        profile = [(.66 + .34 * cos(t), .5 + .5 * sin(t))
                   for t in np.linspace(-np.pi / 2, 3 * np.pi / 2, 13)]
    elif shape == "bowl":
        profile = [(0, 0), (.48, 0), (.69, .18), (.87, .47), (.99, .91), (1, .96),
                   (.97, 1), (.90, 1), (.86, .87), (.75, .52), (.58, .26), (.43, .19), (0, .19)]
    elif shape in {"cup", "mug"}:
        profile = [(0, 0), (.83, 0), (.90, .05), (.99, .94), (1, .99), (.94, 1),
                   (.86, 1), (.87, .94), (.78, .14), (0, .14)]
        if shape == "mug":
            return [*_revolve(profile), *_handle(.245, .045)]
    elif shape == "bottle":
        profile = [(0, 0), (.89, 0), (1, .06), (1, .68), (.90, .75), (.40, .85),
                   (.40, .9), (.47, .9), (.47, .98), (.43, 1), (0, 1)]
        return [(face, .76 if face[..., 2].min() >= .9 else value)
                for face, value in _revolve(profile)]
    elif shape == "spool":
        profile = [(0, 0), (.90, 0), (1, .06), (1, .16), (.66, .21), (.59, .25),
                   (.59, .75), (.66, .79), (1, .84), (1, .94), (.90, 1),
                   (.34, 1), (.30, .95), (.30, .78), (0, .78)]
    elif shape in {"cylinder", "peg", "puck", "rod", "button", "disc", "marker"}:
        profile = [(0, 0), (.90, 0), (1, .08), (1, .92), (.90, 1), (0, 1)]
        if shape == "marker":
            profile = [(0, 0), (.85, 0), (.91, .05), (.91, .71), (1, .72),
                       (1, .96), (.89, 1), (0, 1)]
        if shape in {"rod", "marker"}:
            return [(np.column_stack((face[:, 2] - .5, face[:, 1], .5 - face[:, 0])),
                     .69 if shape == "marker" and face[:, 2].min() > .70 else value)
                    for face, value in _revolve(profile)]
    else:
        raise ValueError(f"Unknown tabletop object shape {shape!r}")
    return _revolve(profile)


@lru_cache(maxsize=32)
def _mesh(shape):
    faces, factors = zip(*_faces(shape))
    return np.asarray(faces, dtype=np.float32), np.asarray(factors, dtype=np.float32)


@dataclass
class _Body:
    obj_id: int
    shape: str
    origin: tuple[float, float, float]
    size: tuple[float, float, float]
    yaw: float
    rgb: tuple[int, int, int]

    def mesh(self):
        points, factors = _mesh(self.shape)
        s, c = sin(radians(self.yaw)), cos(radians(self.yaw))
        transform = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]], dtype=np.float32)
        return (points * self.size) @ transform + self.origin, factors


def _body(obj, tint):
    color = PALETTE.get(obj.color)
    if color is None:
        raise ValueError(f"Unknown tabletop color {obj.color!r}")
    material = tuple(int(v) for v in np.clip(np.array(color) * tint, 0, 255))
    return _Body(obj.id, obj.shape, (obj.x, obj.y, obj.z), tuple(obj.size), obj.yaw, material)


def _gripper(obj, blocked=None, empty_arm=None):
    x, y, z = blocked if blocked is not None else (obj.x, obj.y, obj.z)
    length, width, height = obj.size
    hull = (63, 67, 76)
    jaw = (46, 51, 58)
    if blocked is not None:
        # A palm covers the projected target. Its link continues out of view.
        yield _Body(0, "box", (x, y, z - height / 2), (max(.08, length * 1.38),
                                                       max(.079, width * 1.38),
                                                       max(.07, height * 1.63)), obj.yaw, hull)
        yield _Body(0, "box", (x, y - .11, z - .016), (.057, .18, .062), 0, jaw)
        return
    if empty_arm is not None:
        # A closed, raised hand is next to the missed object.
        x += -.055 if empty_arm == "left" else .055
        y -= .026
        z += height + .03
        length, width, height = .031, .002, .025
    yaw = radians(obj.yaw)
    for gap in (-width / 2 - .005, width / 2 + .005):
        yield _Body(0, "box", (x - gap * sin(yaw), y + gap * cos(yaw), z + height * .46),
                    (min(.046, length * .75), .009, .053), obj.yaw, jaw)
    yield _Body(0, "box", (x, y, z + height * .46 + .051), (.050, width + .031, .032), obj.yaw, hull)
    yield _Body(0, "cylinder", (x, y, z + height * .46 + .081), (.041, .042, .08), obj.yaw, jaw)


def _texture(rng):
    """Produce neutral work surfaces with wide low-contrast lighting variation."""
    rows, cols = 176, 268
    y, x = np.mgrid[0:rows, 0:cols].astype(np.float32)
    noise = cv2.resize(rng.normal(0, 3, (24, 40)).astype(np.float32), (cols, rows), interpolation=cv2.INTER_CUBIC)
    light = 9 * np.sin(.013 * x + .007 * y + rng.uniform(-.8, .8)) + noise
    light += rng.normal(0, .85, (rows, cols)).astype(np.float32)
    choice = rng.choice(4)
    if choice == 0:
        base = [171, 151, 124]
        light += 4 * np.sin(.28 * y + 1.2 * np.sin(x * .026)) + 2.3 * np.cos(.71 * y)
        light[(y + int(rng.integers(5, 38))) % 42 == 0] -= 6
    elif choice == 1:
        base = [201, 197, 186]
    elif choice == 2:
        base = [133, 137, 139]
    else:
        base = [172, 183, 189]
    return np.asarray(np.clip(light[..., None] + np.asarray(base) + rng.uniform(-14, 14), 0, 255), dtype=np.uint8)


@lru_cache(maxsize=24)
def _style(seed, camera, focus, width, height):
    rng = np.random.default_rng(seed)
    # Keep table and light fixed across different camera poses of a scene.
    texture = _texture(rng)
    light = _unit(np.array([rng.uniform(-.45, .55), rng.uniform(-.55, -.22), 1.]))
    tint = rng.uniform(.985, 1.035, 3)
    cam = _camera(rng, camera, focus, width, height)
    points, _ = cam.project(_TABLE)
    h, w = texture.shape[:2]
    transform = cv2.getPerspectiveTransform(np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]],
                                                     dtype=np.float32), points.astype(np.float32))
    backdrop = cv2.warpPerspective(texture, transform, (width, height), flags=cv2.INTER_LINEAR,
                                   borderValue=(104, 106, 109))
    return cam, backdrop, light, tint


def _draw(bodies, camera, backdrop, light, with_masks):
    height, width = backdrop.shape[:2]
    image = backdrop.copy()
    soft_shadow = np.zeros((height, width), dtype=np.uint8)
    faces, depths, colors, labels = [], [], [], []
    for index, body in enumerate(bodies, 1):
        vertices, material = body.mesh()
        shadow = vertices - vertices[..., 2:] * light / light[2]
        shadow_projection, _ = camera.project(shadow)
        hull = cv2.convexHull(np.round(shadow_projection.reshape(-1, 2) * 16).astype(np.int32))
        cv2.fillConvexPoly(soft_shadow, hull, 76, cv2.LINE_AA, shift=4)

        normal = _unit(np.cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0]))
        facing = np.einsum("ij,ij->i", normal, camera.eye - vertices[:, 0]) > 0
        points, distance = camera.project(vertices[facing])
        visible = np.all(distance > .02, axis=1)
        if not visible.any():
            continue
        points = points[visible]
        normal = normal[facing][visible]
        lambert = np.maximum(0, normal @ light)
        luminance = (.64 + .37 * lambert) * material[facing][visible]
        highlights = (lambert ** 9 * 5.)[:, None]
        rgb = np.round(np.clip(luminance[:, None] * body.rgb + highlights, 0, 255)).astype(np.uint8)
        faces.extend(np.round(points * 16).astype(np.int32))
        depths.extend(distance[visible].mean(axis=1))
        colors.extend(rgb.tolist())
        labels.extend([index if body.obj_id else 0] * len(rgb))

    blurred = cv2.GaussianBlur(soft_shadow, (0, 0), 2.)
    image = np.asarray(image * (1. - blurred[..., None] / 255.), dtype=np.uint8)
    ownership = np.zeros((height, width), dtype=np.int32) if with_masks else None
    for i in np.argsort(depths)[::-1]:
        cv2.fillConvexPoly(image, faces[i], colors[i], cv2.LINE_AA, shift=4)
        if ownership is not None:
            cv2.fillConvexPoly(ownership, faces[i], labels[i], cv2.LINE_8, shift=4)
    if ownership is None:
        return image
    return image, {body.obj_id: ownership == i for i, body in enumerate(bodies, 1) if body.obj_id}


def render(state, scene_seed, *, camera="head", focus_id=None, width=336, height=252, with_masks=False):
    """Render a deterministic head or wrist frame and optionally visible instance masks."""
    if camera not in ("head", "left_wrist", "right_wrist"):
        raise ValueError(f"Unknown camera {camera!r}")
    if not 96 <= width <= 1024 or not 72 <= height <= 1024:
        raise ValueError("Image dimensions outside supported range")
    by_id = {obj.id: obj for obj in state.objects}
    target = by_id.get(focus_id or getattr(state, "focus_id", None))
    focus = (target.x, target.y, target.z + target.size[2] / 2.) if target else (0., .275, .035)
    cam, backdrop, light, tint = _style(scene_seed, camera, None if camera == "head" else focus,
                                       width, height)
    bodies = [_body(obj, tint) for obj in by_id.values()]
    held = by_id.get(state.held)
    if held is not None:
        bodies.extend(_gripper(held))
    elif getattr(state, "grip", None) == "miss" and target is not None:
        bodies.extend(_gripper(target, empty_arm=state.arm))
    blocked = getattr(state, "occluder", None)
    if type(blocked) is int:
        blocked = (blocked,)
    if blocked and camera != "head":
        head_camera, _, _, _ = _style(scene_seed, "head", None, width, height)
    else:
        head_camera = cam
    for key in blocked or ():
        if key not in by_id:
            continue
        obj = by_id[key]
        center = np.array([obj.x, obj.y, obj.z + obj.size[2] / 2.])
        # The physical obstruction is the same object in both camera views.
        palm = .77 * center + .23 * head_camera.eye
        bodies.extend(_gripper(obj, blocked=palm))
    return _draw(bodies, cam, backdrop, light, with_masks)
