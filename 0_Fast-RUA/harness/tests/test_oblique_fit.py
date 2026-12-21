"""Synthetic pinhole views of complete upright cylinders and flared vessels."""
from dataclasses import replace

import cv2
import numpy as np
import pytest

from rua_harness.vision.cameras import Camera, HEAD_FOCAL, HEAD_POSE, WRIST_FOCAL
from rua_harness.xpl.rim_fit import fit
from rua_harness.xpl.rim_vision import Rim


TABLE = .7
HEAD = Camera("head", HEAD_FOCAL, HEAD_POSE)


def wrist_view(prior, tilt, bearing):
    t, a = np.deg2rad([tilt, bearing])
    right = np.array([np.cos(a), np.sin(a), 0.])
    back = np.array([np.sin(a) * np.sin(t), -np.cos(a) * np.sin(t), np.cos(t)])
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack((right, np.cross(back, right), back))
    pose[:3, 3] = (prior.x, prior.y, prior.top) + max(.25, 3.6 * prior.radius) * back
    return Camera("wrist", WRIST_FOCAL, pose)


def silhouette(camera, rim, base_ratio):
    theta = np.linspace(0., 2 * np.pi, 360, endpoint=False)
    circles = []
    for radius, z in ((rim.radius, rim.top), (rim.radius * base_ratio, TABLE)):
        circles.append(np.column_stack((rim.x + radius * np.cos(theta),
                                        rim.y + radius * np.sin(theta), np.full(len(theta), z))))
    pixels, _ = camera.project(np.vstack(circles))
    outline = cv2.convexHull(np.rint(pixels).astype(np.int32))
    mask = np.zeros((camera.height, camera.width), np.uint8)
    cv2.fillConvexPoly(mask, outline, 1)
    return mask.astype(bool)


@pytest.mark.parametrize("tilt,bearing,radius,height,base_ratio", [
    (25, -90, .035, .09, 1.),
    (40, 115, .065, .12, .55),
    (50, 90, .090, .08, 1.),
    (50, -120, .055, .11, .5),
])
def test_oblique_full_body(tilt, bearing, radius, height, base_ratio):
    rim = Rim(.04, -.06, radius, TABLE + height, "container")
    prior = replace(rim, x=rim.x + .008, y=rim.y - .006, radius=radius * 1.09, top=rim.top - .012)
    wrist = wrist_view(prior, tilt, bearing)
    near = silhouette(wrist, rim, base_ratio)
    far = silhouette(HEAD, rim, base_ratio)
    for notch in (False, True):
        if notch:
            y, x = np.argwhere(near)[0]
            near[y:y + 10, x - 10:x + 10] = False
        out = fit(prior, wrist, HEAD, near, far, TABLE)
        assert out.label == rim.label
        assert (out.x, out.y, out.radius) == pytest.approx((rim.x, rim.y, radius), abs=.002)
        assert out.top == pytest.approx(rim.top, abs=.004)


def test_reject_ambiguous_or_inconsistent_views():
    rim = Rim(.04, -.06, .06, .8)
    wrist = wrist_view(rim, 35, -90)
    near = silhouette(wrist, rim, 1.)
    far = silhouette(HEAD, rim, 1.)
    with pytest.raises(ValueError, match="disagree"):
        fit(rim, wrist, wrist, near, near, TABLE)
    with pytest.raises(ValueError, match="disagree"):
        fit(rim, wrist, HEAD, near, np.roll(far, 60, axis=1), TABLE)
    with pytest.raises(ValueError, match="disagree"):
        fit(rim, wrist, HEAD, near, np.zeros_like(far), TABLE)
    with pytest.raises(ValueError, match="Incomplete"):
        fit(rim, wrist, HEAD, np.ones_like(near), far, TABLE)
    rectangle = np.zeros_like(near)
    rectangle[170:330, 210:440] = True
    with pytest.raises(ValueError, match="circular"):
        fit(rim, wrist, HEAD, rectangle, far, TABLE)
