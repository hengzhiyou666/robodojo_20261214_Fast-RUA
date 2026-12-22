"""Contact sheet of the independent MuJoCo renders."""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def render_sheet(directory: Path):
    def font(size, weight="Regular"):
        return ImageFont.truetype(f"/usr/share/fonts/opentype/noto/NotoSansCJK-{weight}.ttc", size)

    title = font(38, "Bold")
    header = font(25, "Bold")
    body = font(21)
    ink, accent = "#183242", "#00746f"
    page = Image.new("RGB", (1320, 1400), "#f6f6f2")
    draw = ImageDraw.Draw(page)
    draw.text((38, 20), "三件物体的遮挡、重识别与叠放复查", fill=ink, font=title)
    draw.text((40, 86), "MuJoCo 独立模拟  /  斜视图展示各阶段，位置和高度由俯视、侧视 RGB 轮廓测得。", fill=ink, font=body)
    captions = [
        ("visible", "相邻物体", "橙色 11 号与蓝色 12 号之间仅有约 12 毫米。"),
        ("occluded", "暂时遮挡", "11 号没有有效坐标，12 号仍可见。"),
        ("recovered", "遮挡解除", "橙色方块在原处重新出现，检测编号改为 21。"),
        ("partial", "仍有待办", "已叠两层，红色 13 号还在桌面。"),
        ("complete", "连续复查", "三层稳定，顶面距桌面约 192 毫米。"),
        ("slipped", "滑落反例", "顶层受到侧向推力后掉落，只剩两层。"),
    ]
    for i, (stage, label, note) in enumerate(captions):
        x, y = 40 + (i % 2) * 630, 154 + (i // 2) * 402
        draw.text((x, y), f"{i + 1:02}", font=header, fill=accent)
        draw.text((x + 50, y), label, font=header, fill=ink)
        with Image.open(directory / f"{stage}_overview.png") as rgb:
            crop = rgb.crop((50, 46, 764, 391)).resize((608, 294), Image.Resampling.LANCZOS)
        page.paste(crop, (x, y + 48))
        draw.text((x, y + 350), note, font=body, fill=ink)
    draw.line((40, 136, 1278, 136), fill="#a4bbc0", width=2)
    draw.text((40, 1350), "观测编号由实验指定。放置起点由脚本设定，接触和滑落由物理引擎计算。", font=body, fill="#485e6a")
    page.save(directory / "overview.png")


if __name__ == "__main__":
    import sys
    render_sheet(Path(sys.argv[1]))
