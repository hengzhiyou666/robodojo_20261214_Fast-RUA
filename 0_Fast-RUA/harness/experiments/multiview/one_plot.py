"""Compact single-arm diagnostic figure for an existing measurement."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .gallery import _cloud, _overlay, label, TEAL, MUTED, INK, FRAME


def plot(root, name):
    folder = root / "scenes" / name
    truth = json.loads((folder / "truth.json").read_text())
    rows = json.loads((root / "one-wrist.json").read_text())["rows"]
    row = next(rec for rec in rows if rec["name"] == name)
    fit = row["methods"]["assigned"]["head_outline"]
    e = row["errors"]["assigned"]["head_outline"]
    wrist = row["chosen"]
    if not fit:
        raise ValueError("Choose a scene with a measured exterior")
    with np.load(folder / "clouds.npz", allow_pickle=False) as clouds:
        points = clouds["sam_" + wrist]
    title = "左腕" if wrist == "left_wrist" else "右腕"
    pic = Image.new("RGB", (1168, 520), "white")
    label(pic, (28, 33), "单腕斜拍与固定主摄的外形测量", 28, INK, True)
    label(pic, (1138, 33), f"独立合成场景　/　{name}", 19, MUTED, anchor="rm")
    for x, cam, caption in [(28, "head", "固定主摄"), (404, wrist, title + "斜拍 35°")]:
        rgb = np.array(Image.open(folder / f"{cam}.png"))
        true = np.array(Image.open(folder / f"{cam}_mask.png")) > 127
        sam = np.array(Image.open(folder / f"{cam}_sam.png")) > 127
        label(pic, (x, 87), caption + "　·　局部放大", 21, TEAL, True)
        pic.paste(_overlay(rgb, true, sam), (x, 118))
    label(pic, (780, 87), "俯视外缘拟合", 21, TEAL, True)
    top = _cloud(points, dict(truth, opening_xy=None), top=True, fit=fit)
    pic.paste(top.crop((0, 18, 360, 220)), (780, 118))
    label(pic, (28, 349), "浅黄线为真实轮廓，青色为 SAM3 分割", 19, MUTED)
    label(pic, (780, 349), "深色为真值，玫红为拟合", 19, MUTED)
    pic.paste(FRAME, (28, 381, 1140, 454))
    for x, key, title in [(48, "xy_mm", "中心偏差"), (427, "z_mm", "顶高偏差"), (804, "size_mm", "外形尺寸偏差")]:
        label(pic, (x, 416), f"{title}　{e[key]:.2f} mm", 23, INK, True)
    label(pic, (28, 487), "拟合仅使用两幅轮廓与已知桌面高度。右图淡色点为单腕 DA3 输出，仅用于对照。", 18, MUTED)
    pic.save(root / f"one-{name}.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--name", default="bowl-06")
    args = parser.parse_args()
    plot(args.root, args.name)
