"""Synthetic pinhole views of oblique rim and tabletop measurements."""
from dataclasses import replace

import cv2
import numpy as np
import pytest

from rua_harness.robot.results import Mask
from rua_harness.vision import hull
from rua_harness.vision.cameras import Camera, HEAD_FOCAL, HEAD_POSE, WRIST_FOCAL
from rua_harness.vision.oblique_fit import refine_tabletop
from rua_harness.vision.scene import View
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


def _pair(family="box", arm="left", tilt=35, base_ratio=.80):
    """Independent pinhole render of an oriented prism or a flared vessel."""
    obj = Rim(.04, -.06, .045, TABLE + .038)
    wrist = replace(wrist_view(obj, tilt, -95 if arm == "left" else 95), name=f"{arm}_wrist")
    if family == "bowl":
        masks = [silhouette(replace(cam, focal=5 * cam.focal, width=5 * cam.width, height=5 * cam.height),
                            obj, base_ratio)[2::5, 2::5] for cam in (HEAD, wrist)]
    else:
        masks = []
        corners = np.array([[x, y, z] for x in (-.04, .04) for y in (-.02, .02)
                            for z in (TABLE, obj.top)])
        angle = np.deg2rad(23.)
        c, s = np.cos(angle), np.sin(angle)
        corners[:, :2] = corners[:, :2] @ [[c, s], [-s, c]] + [obj.x, obj.y]
        for cam in (HEAD, wrist):
            xy, _ = cam.project(corners)
            image = np.zeros((cam.height, cam.width), dtype=np.uint8)
            cv2.fillConvexPoly(image, cv2.convexHull(np.rint(xy).astype(np.int32)), 1)
            masks.append(image.astype(bool))
    views, segments, sights = [], [], []
    for i, (cam, pixels) in enumerate(zip((HEAD, wrist), masks)):
        image = np.zeros((*pixels.shape, 3), dtype=np.uint8)
        image[pixels] = [210, 160, 34]
        views.append(View(cam.name, 5, cam, image, {}, _robot=np.zeros_like(pixels)))
        y, x = np.nonzero(pixels)
        segments.append(Mask(i, cam.name, "object", .9, pixels, (x.min(), y.min(), x.max(), y.max()),
                             (x.mean(), y.mean()), len(x), seq=5))
        sights.append(hull.Sight(cam.name, cam, pixels))
    return (*views, *segments, hull.shape(sights, TABLE))


@pytest.mark.parametrize("arm", ["left", "right"])
@pytest.mark.parametrize("family", ["box", "bowl"])
def test_refine_tabletop_with_actual_visual_hull(arm, family):
    h, w, a, b, shape = _pair(family, arm)
    before = (shape.center, shape.size, shape.top, shape.yaw)
    original_pixels = (a.pixels.copy(), b.pixels.copy())
    out = refine_tabletop(h, w, a, b, shape, TABLE)
    assert out is not None and out is not shape
    assert out.center == pytest.approx((.04, -.06, TABLE + .019), abs=.001)
    assert out.bottom == TABLE
    assert out.top == pytest.approx(TABLE + .038, abs=.001)
    expected = (.09, .09, .038) if family == "bowl" else (.08, .04, .038)
    assert out.size == pytest.approx(expected, abs=.0015)
    assert np.linalg.norm(np.subtract(expected, out.size)) < np.linalg.norm(np.subtract(expected, shape.size))
    assert out.round == shape.round == (family == "bowl")
    assert out.err_mm == shape.err_mm
    if family == "bowl":
        assert out.yaw == shape.yaw
        other = refine_tabletop(h, w, a, b, replace(shape, yaw=None), TABLE)
        assert other is not None and other.grip_yaw is None
    else:
        assert out.grip_yaw == pytest.approx(-67., abs=.3)
    assert before == (shape.center, shape.size, shape.top, shape.yaw)
    for mask, pixels in zip((a, b), original_pixels):
        np.testing.assert_array_equal(mask.pixels, pixels)


@pytest.mark.parametrize("tilt", [0., 15., 65.])
def test_reject_bad_wrist_angles(tilt):
    assert refine_tabletop(*_pair(tilt=tilt), TABLE) is None


def test_reject_rim_with_invisible_base_even_if_prior_assumes_table():
    h, w, a, b, _ = _pair("bowl", base_ratio=.25)
    *_, prior = _pair("bowl")
    assert refine_tabletop(h, w, a, b, prior, TABLE) is None


def test_reject_unreliable_support_conflicting_prior_and_class_changes():
    h, w, a, b, shape = _pair()
    for table in (None, np.nan, TABLE - .01, TABLE + .01):
        assert refine_tabletop(h, w, a, b, shape, table) is None
    for change in (
        dict(bottom=TABLE + .03), dict(kind="one view"), dict(single=True), dict(guessed=True),
        dict(views=["head", "right_wrist"]), dict(center=(.11, -.06, .72)), dict(top=TABLE + .1),
        dict(explained={"head": 1., w.cam: .42}), dict(size=(.16, .04, .038)),
        dict(round=True), dict(yaw=None), dict(yaw=-45.), dict(yaw=np.nan),
    ):
        assert refine_tabletop(h, w, a, b, replace(shape, **change), TABLE) is None


def test_reject_inconsistent_or_occluded_views():
    h, w, a, b, shape = _pair()
    assert refine_tabletop(h, replace(w, seq=6), a, replace(b, seq=6), shape, TABLE) is None
    for bad in (replace(b, seq=7), replace(b, cam="right_wrist"), replace(b, robot_share=.06),
                replace(b, pixels=np.zeros_like(b.pixels)), replace(b, pixels=b.pixels[:-1])):
        assert refine_tabletop(h, w, a, bad, shape, TABLE) is None
    assert refine_tabletop(h, replace(w, _blind=b.pixels), a, b, shape, TABLE) is None
    other = np.zeros_like(w.image)
    other[b.pixels] = [20, 30, 200]
    assert refine_tabletop(h, replace(w, image=other), a, b, shape, TABLE) is None

    # A large internal gap leaves the convex hull and tangent residual unchanged.
    # Its missing pixels must veto a fit when projected back into the wrist.
    gap = b.pixels.copy()
    x, y = np.rint(b.centroid).astype(int)
    gap[y - 20:y + 20, x - 25:x + 25] = False
    split = b.pixels.copy()
    split[30:35, 30:35] = True
    for pixels in (gap, split, np.roll(b.pixels, -b.box[0], axis=1), np.roll(b.pixels, 22, axis=1)):
        altered = replace(b, pixels=pixels, area=int(pixels.sum()))
        view = replace(w, image=np.full_like(w.image, [210, 160, 34]))
        assert refine_tabletop(h, view, a, altered, shape, TABLE) is None
