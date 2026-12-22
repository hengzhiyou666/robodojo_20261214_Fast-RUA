"""Read synthetic RGB measurements without importing the simulator."""
from __future__ import annotations

import json
from pathlib import Path

import cv2

from rua_harness.robot.results import Mask, Thing


def _attach_head(objects: list[Thing], image: Path):
    """Pair observed footprints with the same saturated components used in generate.py."""
    bgr = cv2.imread(str(image))
    if bgr is None:
        raise ValueError(f"Cannot read head image {image}")
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    saturated = cv2.inRange(hsv, (0, 84, 40), (179, 255, 255))
    _, labels, stats, centers = cv2.connectedComponentsWithStats(saturated)
    components = sorted((tuple(map(int, s)), i) for i, s in enumerate(stats) if i and s[4] > 500)
    groups = {}
    for obj in objects:
        if obj.found:
            groups.setdefault(obj.center[:2], []).append(obj)
    if len(groups) != len(components):
        raise ValueError(f"Unresolved RGB footprints in {image.name}")
    for xy, ((x, y, w, h, area), index) in zip(sorted(groups), components):
        pixels = labels == index
        for obj in groups[xy]:
            obj.masks["head"] = Mask(obj.id, "head", obj.label, 1., pixels,
                                     (x, y, x + w - 1, y + h - 1), tuple(centers[index]), area,
                                     seq=obj.seq, frame_id=image.stem)
            obj.frame_ids["head"] = image.stem


def load_frames(directory: str | Path) -> dict[str, list[Thing]]:
    """Return independent per-frame measurements. A missing object has no coordinates."""
    directory = Path(directory)
    raw = json.loads((directory / "observations.json").read_text())
    result = {}
    for stage, rows in raw.items():
        objects = []
        for row in rows:
            for key in ("center_xyz", "size"):
                if key in row:
                    row[key] = tuple(row[key])
            objects.append(Thing(**row))
        _attach_head(objects, directory / f"{stage}_head.png")
        result[stage] = objects
    return result
