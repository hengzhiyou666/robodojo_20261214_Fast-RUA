"""Static display for bowl-07. Use the uncentred world PLY, never GLB display coordinates."""
from __future__ import annotations

import json

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .gallery import CAMERAS, CELL, INK, MUTED, TEAL, W, XS, _overlay, label


COLORS = [(103, 64, 180), (15, 124, 159), (212, 91, 21)]


def _read_ply(file):
    head, data = file.read_bytes().split(b"end_header\n", 1)
    n = int(head.split(b"element vertex ")[1].splitlines()[0])
    points = np.frombuffer(data, dtype=[("xyz", "<f4", (3,)), ("rgb", "u1", (3,))])
    if len(points) != n or b"binary_little_endian" not in head:
        raise ValueError("Expected native XYZRGB point cloud")
    return points["xyz"].astype(float), points["rgb"]


def _world(xyz, rgb, pose, intrinsics, center, zoom):
    """Draw cameras with short pinhole frustums and world samples in a common orthographic view."""
    w, h = (432, 410) if zoom else (664, 410)
    scale, tilt = (2010.0, 0.54) if zoom else (630.0, 0.26)
    canvas = np.full((h, w, 3), (241, 245, 247), np.uint8)
    s, c = np.sin(tilt), np.cos(tilt)
    a, b = np.cos(0.78), np.sin(0.78)
    rot = np.array([[a, b, 0.0], [b * s, -a * s, -c], [b * c, -a * c, s]])
    anchor = np.array([w / 2, h / 2 + 12 if zoom else 319])

    def project(p):
        return np.rint((p - center) @ rot[:2].T * scale + anchor).astype(np.int32)

    radius = 0.072 if zoom else 0.29
    keep = (abs(xyz[:, :2] - center[:2]) <= radius).all(axis=1)
    p, colors = xyz[keep], rgb[keep]
    u, v = project(p).T
    order = np.argsort(p @ rot[2])
    rank = np.arange(len(order))
    owner = np.full((h, w), -1, dtype=np.int32)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            x, y = u[order] + dx, v[order] + dy
            ok = (x >= 0) & (x < w) & (y >= 0) & (y < h)
            np.maximum.at(owner, (y[ok], x[ok]), rank[ok])
    shown = owner >= 0
    canvas[shown] = colors[order[owner[shown]]]
    camera_labels = []
    if not zoom:
        offsets = [(-5, -21), (-10, -23), (18, -22)]
        for name, ext, k, color, offset in zip(CAMERAS.values(), pose, intrinsics, COLORS, offsets):
            origin = ext[:3, 3]
            start = project(origin)
            xy = np.array([[0, 0, 1], [639, 0, 1], [639, 479, 1], [0, 479, 1]])
            corners = project(origin + 0.043 * (xy @ np.linalg.inv(k).T) @ ext[:3, :3].T)
            for point in corners:
                cv2.line(canvas, start, point, color, 1, cv2.LINE_AA)
            cv2.polylines(canvas, [corners], True, color, 2, cv2.LINE_AA)
            cv2.circle(canvas, start, 5, color, -1, cv2.LINE_AA)
            camera_labels.append((tuple(start + offset), name, color))
    img = Image.fromarray(canvas)
    for pt, name, col in camera_labels:
        label(img, pt, name, 19, col, True, "mm")
    return img


def _profile(points, counts, truth):
    """Along +X looking towards −X. All points shown. Pixel colours denote their input view."""
    w, h = CELL, 216
    canvas = np.full((h, w, 3), (244, 247, 248), np.uint8)
    origin = np.array([truth["center_xy"][1], truth["table_z"]])

    def project(yz):
        return np.rint(yz * [2190.0, -2190.0] + [135, 145]).astype(np.int32)

    for z in range(-20, 61, 20):
        line = project(np.array([[-0.060, z / 1000], [0.101, z / 1000]]))
        cv2.line(canvas, *line, (113, 133, 143) if not z else (218, 225, 229), 1, cv2.LINE_AA)
    for y in range(-60, 101, 20):
        cv2.line(
            canvas, *project(np.array([[y / 1000, -0.020], [y / 1000, 0.060]])), (218, 225, 229), 1, cv2.LINE_AA
        )
    # The native projector concatenates each view's valid points in camera order.
    if sum(counts) != len(points):
        raise ValueError("Camera point totals do not match the unfiltered reconstruction")
    colors = np.repeat(np.asarray(COLORS, np.uint8), counts, axis=0)
    order = np.argsort(points[:, 0])
    x, y = project(points[order, 1:3] - origin).T
    if not ((x >= 0) & (y >= 0) & (x < w - 1) & (y < h - 1)).all():
        raise ValueError("Expand profile axes for this fixture")
    for i, j in [(0, 0), (0, 1), (1, 0), (1, 1)]:
        canvas[y + j, x + i] = colors[order]
    r = truth["size_xyz"][0] / 2
    z = truth["top_z"] - truth["table_z"]
    b = r - z * truth["taper"]
    poly = project(np.array([[-r, z], [-b, 0], [b, 0], [r, z]]))
    cv2.polylines(canvas, [poly], True, (18, 36, 61), 2, cv2.LINE_AA)
    out = Image.fromarray(canvas)
    label(out, (CELL - 9, 156), "桌面", 15, MUTED, False, "rm")
    return out


def native_board(root):
    folder = root / "scenes" / "bowl-07"
    record = json.loads((folder / "native.json").read_text())
    truth = json.loads((folder / "truth.json").read_text())
    pose = np.linalg.inv(record["input_world_to_camera"])
    intrinsics = np.array(record["input_K"])
    xyz, rgb = _read_ply(folder / "native_scene.ply")
    origin = [*truth["center_xy"], truth["table_z"]]
    page = Image.new("RGB", (W, 1652), "white")
    draw = ImageDraw.Draw(page)
    label(page, (28, 41), "DA3 原生三视角重建", 32, INK, True)
    label(page, (W - 28, 43), "独立合成场景    /    碗形容器    ·    bowl-07", 21, MUTED, False, "rm")

    def section(y, text, desc):
        label(page, (28, y), text, 22, TEAL, True)
        label(page, (W - 28, y), desc, 18, MUTED, False, "rm")

    section(96, "01    一次联合推理", "3 张 RGB    +    3 组内参 K    +    3 组世界到相机的外参")
    for i, (key, name) in enumerate(CAMERAS.items()):
        x = XS[i]
        with Image.open(folder / f"{key}.png") as frame:
            page.paste(frame.resize((CELL, 270), Image.Resampling.LANCZOS), (x, 124))
            masks = [cv2.imread(str(folder / f"{key}_{tag}.png"), 0) > 127 for tag in ("mask", "guided")]
            page.paste(_overlay(np.asarray(frame), *masks), (x, 997))
        draw.rectangle((x, 124, x + 68, 157), fill=COLORS[i])
        label(page, (x + 34, 140), name, 18, "white", True, "mm")
        pos = ", ".join(f"{v:.0f}" for v in pose[i, :3, 3] * 1000)
        label(page, (x + CELL / 2, 419), f"光心 ({pos}) mm", 18, MUTED, False, "mm")
    section(473, "02    相机位姿与原生彩色点云", f"置信度筛选后全景共 {len(xyz):,} 点    /    下图以碗为中心裁剪")
    for x, zoom in [(XS[0], False), (708, True)]:
        page.paste(_world(xyz, rgb, pose, intrinsics, origin, zoom), (x, 503))
    label(page, (360, 929), "世界坐标    /    水平范围 58 × 58 cm", 17, MUTED, False, "mm")
    label(page, (924, 929), "局部放大    /    水平范围 14.4 × 14.4 cm", 17, MUTED, False, "mm")
    section(965, "03    SAM3 跨视角补检", "推理后提取目标    /    浅黄线为渲染真值，青色为补检后的掩码")
    total = sum(record["target_pixels"])
    section(1240, "04    同一组目标像素的侧视对照", f"各 {total:,} 点，未按置信度删点    /    深色线为真值外轮廓，网格 20 mm")
    with np.load(folder / "native.npz", allow_pickle=False) as data:
        for x, key, title in zip(
            XS, ("guided_native", "guided_common", "guided_rescaled"), ("DA3 原生尺度", "统一桌面校准", "逐视角桌面校准")
        ):
            label(page, (x + CELL / 2, 1284), title, 21, INK, True, "mm")
            page.paste(_profile(data[key], record["target_pixels"], truth), (x, 1312))
            m = record["methods"][key]
            xy = np.linalg.norm(np.subtract(m["center_xy"], truth["center_xy"])) * 1000
            z = abs(m["top_z"] - truth["top_z"]) * 1000
            label(page, (x + CELL / 2, 1556), f"中心偏差 {xy:.2f} mm  ·  顶高偏差 {z:.2f} mm", 17, INK, False, "mm")
    for i, name in enumerate(CAMERAS.values()):
        label(page, (28 + 82 * i, 1612), "● " + name, 18, COLORS[i], True)
    label(page, (W - 28, 1612), "沿 X 轴观察，同色点来自同一台相机。中心按点云外接矩形估计。", 18, MUTED, False, "rm")
    page.save(root / "native-bowl.png")
