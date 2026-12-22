"""Read-only diagnostic plots for the synthetic experiment. Run after evaluation.

Diagnostic plots never feed inference. Truth is used to frame the plots,
draw outlines and score errors. All plotted points are measured samples.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from html import escape
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


FAMILIES = dict(
    box="长方体", cylinder="圆柱", thin="薄片", bowl="碗形容器", tray="矩形凹槽", socket="圆形凹槽", ring="通孔环", rod="横杆"
)
CAMERAS = dict(head="主摄", left_wrist="左腕", right_wrist="右腕")
INK, MUTED, TEAL, RED = "#162d40", "#4a626e", "#006c68", "#aa3524"
FRAME = "#f1f5f7"
GT, FIT = (18, 36, 61), (204, 36, 86)
CELL = 360
XS = (28, 404, 780)
W = 1168
RAMP = np.array([[48, 62, 126], [35, 128, 159], [38, 187, 144], [226, 190, 55], [217, 74, 50]])


@lru_cache
def _font(size, bold):
    file = "NotoSansCJK-" + ("Bold" if bold else "Regular") + ".ttc"
    try:
        return ImageFont.truetype(file, size, index=2)
    except OSError as exc:
        raise RuntimeError("Install fonts-noto-cjk for Chinese diagnostic figures") from exc


def label(pic, xy, text, size=19, color=INK, bold=False, anchor="lm"):
    ImageDraw.Draw(pic).text(xy, text, fill=color, font=_font(size, bold), anchor=anchor)


def _overlay(rgb, true, sam):
    """Show the entire union, including a wrongly selected nearby object."""
    y, x = np.nonzero(true | sam)
    if not len(x):
        raise ValueError("Empty fixture")
    h, w = rgb.shape[:2]
    zoom = min(CELL / (1.26 * (np.ptp(x) + 1)), 202 / (1.3 * (np.ptp(y) + 1)))
    xy = np.array([(x.min() + x.max()) / 2, (y.min() + y.max()) / 2])
    dims = np.array([CELL, 202]) / zoom
    offset = [w, h] - dims
    start = np.where(offset > 0, np.clip(xy - dims / 2, 0, offset), offset / 2)
    transform = np.column_stack([np.eye(2) * zoom, -start * zoom])
    img = cv2.warpAffine(rgb, transform, (CELL, 202), borderValue=(241, 245, 247))
    for mask, color in ((true, (255, 248, 213)), (sam, (0, 218, 235))):
        area = cv2.warpAffine(mask.astype("uint8"), transform, (CELL, 202), flags=cv2.INTER_NEAREST)
        lines = cv2.findContours(area, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]
        if mask is sam:
            img[area > 0] = img[area > 0] * 0.78 + np.array(color) * 0.22
        cv2.drawContours(img, lines, -1, color, 2, cv2.LINE_AA)
    iou = (true & sam).sum() / len(x)
    result = Image.fromarray(img)
    text = f"IoU  {iou:.3f}" if sam.any() else "未检出"
    ImageDraw.Draw(result).rectangle((0, 0, 108, 33), fill=INK)
    label(result, (54, 16), text, 17, "white", True, "mm")
    return result


def _colors(z_mm):
    v = np.clip(z_mm / 15.0, 0.0, 4.0)
    return np.stack([np.interp(v, np.arange(5), values) for values in RAMP.T], axis=1).astype("uint8")


def _loop(center, widths, yaw):
    if yaw is None:
        t = np.linspace(0, 2 * np.pi, 181)
        xy = np.stack([np.cos(t), np.sin(t)], axis=1)
    else:
        c, s = np.cos(np.deg2rad(yaw)), np.sin(np.deg2rad(yaw))
        xy = np.array([[1.0, 1.0], [-1.0, 1.0], [-1.0, -1.0], [1.0, -1.0], [1.0, 1.0]])
        return xy * widths / 2 @ np.array([[c, s], [-s, c]]) + center
    return xy * widths / 2 + center


def _bounds(truth, fit):
    true = [_loop(truth["center_xy"], truth["size_xyz"][:2], truth["yaw_deg"])]
    if truth["opening_xy"] is not None:
        true.append(_loop(truth["center_xy"], truth["opening_xy"], truth["yaw_deg"]))
    pred = [_loop(d["center_xy"], d["size_xy"], d["yaw_deg"]) for d in (fit, fit and fit.get("opening")) if d]
    return true, pred


def _cloud(points, truth, *, top=False, fit=None):
    """Metric orthographic view. Grid spacing 20 mm, colour shows world Z above table."""
    height = 240 if top else 216
    panel = np.full((height, CELL, 3), (241, 245, 247), dtype=np.uint8)
    origin = np.array([*truth["center_xy"], truth["table_z"]])
    xy = np.array([CELL / 2, height / 2 if top else height / 2 + 23])
    rot = (
        np.diag([1.0, -1.0, 1.0])
        if top
        else np.array([[0.866, 0.50, 0.0], [0.300, -0.520, -0.800], [0.4, -0.693, 0.6]])
    )
    true, pred = _bounds(truth, fit)
    extent = abs(np.vstack(true + pred) - origin[:2]).max() * 1000
    scale = min(2.25, 106 / extent) if top else 2.0

    def project(xyz_mm):
        return np.rint(xyz_mm @ rot[:2].T * scale + xy).astype(np.int32)

    for g in range(-80, 81, 20):
        line = np.array([[-80, g, 0], [80, g, 0]])
        for coords in (line, line[:, [1, 0, 2]]):
            cv2.line(panel, *project(coords), (212, 223, 227), 1, cv2.LINE_AA)
    p = (np.asarray(points)[:, :3] - origin) * 1000
    if len(p):
        x, y = project(p).T
        color = _colors(p[:, 2])
        # Keep the nearest sample at each image pixel in the orthographic frame.
        order = np.argsort(p @ rot[2])
        owner = np.full((height, CELL), -1, dtype=np.int32)
        rank = np.arange(len(p), dtype=np.int32)
        for dx, dy in ((0, 1), (1, 0), (-1, 0), (0, -1), (0, 0)):
            u, v = x[order] + dx, y[order] + dy
            good = (u >= 0) & (u < CELL) & (v >= 0) & (v < height)
            np.maximum.at(owner, (v[good], u[good]), rank[good])
        visible = owner >= 0
        panel[visible] = color[order[owner[visible]]]
    if top:
        panel = cv2.addWeighted(panel, 0.47, np.full_like(panel, 251), 0.53, 0.0)
        for loops, col, width in ((true, GT, 5), (pred, FIT, 2)):
            for ring in loops:
                uv = np.rint((ring - origin[:2]) * [1000, -1000] * scale + xy).astype(np.int32)
                cv2.polylines(panel, [uv], True, col, width, cv2.LINE_AA)
    result = Image.fromarray(panel)
    if top and not fit:
        label(result, (CELL / 2, 15), "未通过联合检查", 17, RED, True, "mm")
    elif not len(p):
        label(result, (CELL / 2, 16), "无有效点云", 17, RED, True, "mm")
    return result


def metrics(gt, fit):
    if not fit:
        return ["未给出结果"] + ["—"] * 4

    def distance(item):
        return f'{np.linalg.norm(np.subtract(item["center_xy"], gt["center_xy"]))*1000:.2f}'

    angle = fit["yaw_deg"]
    opening = fit.get("opening")
    floor = opening and opening["floor_z"]
    return [
        distance(fit),
        f'{abs(fit["top_z"]-gt["top_z"])*1000:.2f}',
        "—" if gt["yaw_deg"] is None or angle is None else f'{abs((angle-gt["yaw_deg"]+90)%180-90):.2f}°',
        distance(opening)
        if opening and gt["opening_xy"]
        else ("误检" if opening else "未检出" if gt["opening_xy"] else "—"),
        f'{abs(floor-gt["floor_z"])*1000:.2f}'
        if floor and gt["floor_z"]
        else ("误检" if floor else "未知" if gt["floor_z"] else "—"),
    ]


def board(folder, source="sam"):
    cv2.setNumThreads(1)
    gt = json.loads((folder / "truth.json").read_text())
    results = json.loads((folder / "estimates.json").read_text())
    guided = source == "guided"
    mask_name = "SAM3 补检" if guided else "SAM3"
    with np.load(folder / "clouds.npz", allow_pickle=False) as data:
        clouds = {key: data[key] for key in (*CAMERAS, "fused", "hybrid", source + "_hybrid")}
    page = Image.new("RGB", (W, 1410), "white")
    draw = ImageDraw.Draw(page)
    split = "校准集" if gt["index"] < 6 else "测试集"
    title = FAMILIES[gt["family"]]
    label(page, (28, 42), f"{title}   /   三视角测量", 32, INK, True)
    label(page, (W - 28, 44), f"独立合成场景   ·   {split}   ·   {folder.name}", 21, MUTED, False, "rm")

    def section(y, text, note):
        label(page, (28, y), text, 22, TEAL, True)
        label(page, (W - 28, y), note, 18, MUTED, False, "rm")

    section(99, "01    原始 RGB", "主摄、左腕、右腕依次排列    /    腕摄偏离竖直方向 35°")
    section(432, f"02    {mask_name} 分割局部放大", "浅黄线为渲染真值，青色为预测掩码    /    IoU 为两区域的交并比")
    section(697, "03    DA3 单图重建    ·    渲染掩码", "60 mm    /    网格 20 mm")
    label(page, (795, 697), "相对桌面高度      0", 18, MUTED, False, "rm")
    gradient = np.tile(_colors(np.linspace(0, 60, 128)), (14, 1, 1))
    page.paste(Image.fromarray(gradient), (805, 690))
    for x, name in zip(XS, CAMERAS):
        with Image.open(folder / f"{name}.png") as frame:
            rgb = np.asarray(frame.convert("RGB"))
            page.paste(frame.resize((CELL, 270), Image.Resampling.LANCZOS), (x, 125))
        true, sam = [cv2.imread(str(folder / f"{name}_{s}.png"), 0) > 127 for s in ("mask", source)]
        page.paste(_overlay(rgb, true, sam), (x, 459))
        page.paste(_cloud(clouds[name], gt), (x, 725))
        draw.rectangle((x, 125, x + 68, 158), fill=INK)
        label(page, (x + 34, 141), CAMERAS[name], 18, "white", True, "mm")
        label(page, (x + 12, 744), f"{len(clouds[name]):,} 点", 16, MUTED)
    section(979, "04    融合点云与几何精修", "俯视轮廓    /    深色粗线为真值，玫红细线为拟合")
    for x, text in zip(XS, ("三图独立融合  ·  渲染掩码", "联合精修  ·  渲染掩码", f"联合精修  ·  {mask_name} 掩码")):
        label(page, (x + CELL / 2, 1019), text, 19, INK, True, "mm")
    page.paste(_cloud(clouds["fused"], gt), (XS[0], 1054))
    for j, (key, cloud_key) in enumerate((("render", "hybrid"), (source, source + "_hybrid"))):
        fit = results[key]["methods"].get("hybrid")
        page.paste(_cloud(clouds[cloud_key], gt, top=True, fit=fit), (XS[j + 1], 1041))
        y = 1346 + 36 * j
        label(page, (32, y), ("渲染掩码", mask_name + " 掩码")[j], 18, INK)
        for i, text in enumerate(metrics(gt, fit)):
            label(page, (323 + 180 * i, y), text, 19, INK, False, "mm")
    draw.rectangle((28, 1290, W - 28, 1328), fill=FRAME)
    label(page, (32, 1309), "绝对误差（mm）", 18, MUTED)
    for i, text in enumerate(("水平中心", "顶高", "长轴方向", "开口中心", "内底高度")):
        label(page, (323 + 180 * i, 1309), text, 18, MUTED, False, "mm")
    if guided:
        page.save(folder / "guided.png", compress_level=3)
        return folder
    page.save(folder / "overview.png", compress_level=3)
    page.thumbnail((500, 650))
    page.save(folder / "thumb.jpg", quality=88)
    if "guided" in results and any(
        not np.array_equal(
            cv2.imread(str(folder / f"{cam}_sam.png"), 0), cv2.imread(str(folder / f"{cam}_guided.png"), 0)
        )
        for cam in CAMERAS
    ):
        board(folder, "guided")
    return folder


def _article(folder):
    path = escape(folder.name)
    base = f"scenes/{path}"
    links = [
        ("RGB", ".png"),
        ("真值", "_mask.png"),
        ("桌面", "_table.png"),
        ("SAM3", "_sam.png"),
        ("SAM3 桌面", "_sam_table.png"),
        ("补检", "_guided.png"),
    ]
    parts = []
    for cam, title in CAMERAS.items():
        items = []
        for name, ext in links:
            source = cam + ext
            if (folder / source).exists():
                items.append(f'<a href="{base}/{source}">{name}</a>')
        parts.append(f'<p><b>{title}</b>　{"　".join(items)}</p>')
    native = {
        "scene.glb": "官方 GLB（含相机）",
        "native_scene.ply": "世界坐标全景 PLY",
        "native.json": "相机与结果",
        "native.npz": "目标点云合集",
        "native.ply": "渲染掩码",
        "guided_native.ply": "SAM3 原生",
        "guided_kept.ply": "置信度筛选",
        "guided_common.ply": "统一标尺",
        "guided_rescaled.ply": "分视角标尺",
    }
    native_links = "　".join(
        f'<a href="{base}/{key}">{title}</a>' for key, title in native.items() if (folder / key).is_file()
    )
    if native_links:
        parts.insert(0, f"<p><b>DA3 原生三视角</b>　{native_links}</p>")
    files = sorted(
        f for f in folder.iterdir() if f.suffix in (".ply", ".json", ".npz") and f.name not in native
    )
    other = "　".join(f'<a href="{base}/{escape(f.name)}">{escape(f.name)}</a>' for f in files)
    extra = f'<a href="{base}/guided.png">查看补检对照</a>' if (folder / "guided.png").is_file() else ""
    return f"""<article id="{path}"><h3>{path}　<small>{"测试集" if int(path[-2:]) >= 6 else "校准集"}</small></h3>
<a href="{base}/overview.png"><img src="{base}/thumb.jpg" loading="lazy" alt="{path} 三视角测量图板"></a>
{extra}<details><summary>查看原图、掩码和点云</summary>{"".join(parts)}<p>{other}</p></details></article>"""


def index(root, folders):
    nav, parts = [], []
    for family, label_cn in FAMILIES.items():
        group = [_article(path) for path in folders if path.name.startswith(family + "-")]
        if group:
            nav.append(f'<a href="#{family}">{label_cn}</a>')
            parts.append(
                f'<h2 id="{family}">{label_cn} <small>{len(group)} 组</small></h2>'
                f'<section>{"".join(group)}</section>'
            )
    html = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>多视角测量图集</title>
<style>
body{font:16px/1.55 system-ui,sans-serif;margin:20px auto;padding:0 14px;max-width:1150px;color:#162d40}
a,summary{color:#006c68;text-underline-offset:4px}summary{cursor:pointer}details{margin-top:6px}
section{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(330px,100%),1fr));gap:22px}
article{border-top:2px solid #d2dee3;overflow-wrap:anywhere}img{width:100%;display:block}
nav{display:flex;gap:12px 22px;flex-wrap:wrap}small{font-size:15px;color:#4a626e;font-weight:400}
h3{margin:10px 0}h2{margin:25px 0 10px}
</style><body><h1>多视角测量图集</h1>
<p>独立合成场景，未执行抓放。每类 00 至 05 用于校准，06 至 09 用于测试。点击小图查看大图。</p>
<p>无前缀的点云使用渲染掩码，sam_ 使用 SAM3 预测掩码，guided_ 尝试跨相机补检。掩码变化的样本另附补检对照图。</p>
<p>单视角点云和 fused 为独立推理，joint 为联合推理，hybrid 增加轮廓约束，外形由多视角轮廓拟合。PLY 坐标单位为米。</p>
<p>点云图按网格显示局部范围，颜色在高度 0 和 60 毫米处饱和。误差栏的横线表示不适用或无可比较结果。</p>
"""
    if (root / "native-bowl.png").is_file():
        html += '<p><a href="native-bowl.png">查看 DA3 原生三视角重建图解 · 碗形容器 07</a></p>'
    if (root / "native.json").is_file():
        html += '<p><a href="native.json">原生三视角全量记录</a> · 官方 GLB 经过显示变换，测量请用世界坐标 PLY。</p>'
    html += f'<nav>{"".join(nav)}</nav>{"".join(parts)}</body></html>'
    (root / "gallery.html").write_text(html, encoding="utf-8")


def montage(root):
    """One predetermined held-out fixture per family, including any failures."""
    page = Image.new("RGB", (1128, 1390), "white")
    label(page, (28, 38), "八类几何测量   /   独立合成场景", 30, INK, True)
    label(page, (1098, 41), "每类固定取测试集 06 号", 20, MUTED, False, "rm")
    for j, text in enumerate(("右腕 SAM3 分割", "独立融合 · 渲染掩码", "精修 · 渲染掩码", "精修 · SAM3 掩码")):
        label(page, (254 + 242 * j, 93), text, 20, TEAL, True, "mm")
    for i, (family, title) in enumerate(FAMILIES.items()):
        y = 120 + 151 * i
        label(page, (68, y + 70), title, 21, INK, True, "mm")
        with Image.open(root / "scenes" / f"{family}-06" / "overview.png") as overview:
            for j, (x, t) in enumerate(((XS[2], 459), (XS[0], 1054), (XS[1], 1041), (XS[2], 1041))):
                tile = overview.crop((x, t, x + CELL, t + (202 if j == 0 else 216 if j == 1 else 240)))
                tile.thumbnail((232, 146), Image.Resampling.LANCZOS)
                page.paste(tile, (254 + 242 * j - tile.width // 2, y + 73 - tile.height // 2))
    label(page, (28, 1355), "浅黄线与青色区域分别为渲染与预测掩码。俯视图中深色为几何真值，玫红为拟合结果。", 19, MUTED)
    page.save(root / "montage.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    manifest = json.loads((args.root / "manifest.json").read_text())
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        folders = list(pool.map(board, [args.root / "scenes" / row["name"] for row in manifest]))
    if (args.root / "scenes" / "bowl-07" / "native.json").is_file():
        from .native_plot import native_board

        native_board(args.root)
    index(args.root, folders)
    montage(args.root)
    print(f"Generated {len(folders)} overviews, montage.png and gallery.html")


if __name__ == "__main__":
    main()
