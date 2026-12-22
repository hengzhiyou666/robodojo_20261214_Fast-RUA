"""A bounded second look at one RGB image after an empty text search.

SAM3 resizes each crop to its own encoder resolution. Keep the original
pixels so image-space coordinates need only an integer translation. No
object class, remembered locations, or new language prompt are used.
"""
from __future__ import annotations

from collections.abc import Callable
from itertools import combinations

import numpy as np

from .sam3_client import Segment


def _windows(h, w):
    """Overlap both axes so small objects on a quadrant boundary can be whole."""
    height, width = (2*h+2)//3, (2*w+2)//3
    for y in (0, h-height):
        for x in (0, w-width):
            yield x, y, np.s_[y:y+height, x:x+width]


def _merge(candidates):
    """Retain the strongest complete outline, never union conflicting shapes."""
    conflicts = set()
    duplicates = set()
    ranked = sorted(candidates, key=lambda item: -item.score)
    for i, j in combinations(range(len(ranked)), 2):
        a, b = ranked[i], ranked[j]
        x0, y0 = max(a.box[0], b.box[0]), max(a.box[1], b.box[1])
        x1, y1 = min(a.box[2], b.box[2]), min(a.box[3], b.box[3])
        if x1 < x0 or y1 < y0:
            continue
        region = np.s_[y0:y1+1, x0:x1+1]
        common = int(np.count_nonzero(a.mask[region] & b.mask[region]))
        if common / (a.area + b.area - common) >= .70:
            duplicates.add(j)
        elif common >= .25 * min(a.area, b.area):
            conflicts.update((i, j))
    return [item for i, item in enumerate(ranked) if i not in conflicts and i not in duplicates]


def recover_text(image: np.ndarray, text: str, segment: Callable, *, min_score: float,
                 max_masks: int = 8, blind: np.ndarray | None = None) -> list[Segment]:
    """Recover complete detections from at most four crops. Caller checks for a full-frame miss."""
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected an RGB uint8 image")
    h, w = image.shape[:2]
    if blind is not None and (blind.shape != (h, w) or blind.dtype != bool):
        raise ValueError("Expected a registered boolean occlusion mask")
    if not isinstance(text, str) or not text.strip() or not 0 <= min_score <= 1:
        raise ValueError("Expected nonempty text and a valid score threshold")
    if min(h, w) < 16 or max_masks < 1:
        return []
    limit = min(max_masks, 8)
    candidates = []
    for x, y, region in _windows(h, w):
        if blind is not None and blind[region].all():
            continue
        crop = np.ascontiguousarray(image[region])
        found = segment(crop, text=text, min_score=min_score, max_masks=limit)
        for item in found[:limit]:
            mask = item.mask
            if (mask.shape != crop.shape[:2] or mask.dtype != bool
                    or not min_score <= item.score <= 1):
                continue
            ys, xs = np.nonzero(mask)
            n = len(xs)
            if n < 12 or n > .30 * mask.size:
                continue
            x0, y0, x1, y1 = map(int, (xs.min(), ys.min(), xs.max(), ys.max()))
            if x0 == 0 or y0 == 0 or x1 == mask.shape[1]-1 or y1 == mask.shape[0]-1:
                continue
            if blind is not None and np.count_nonzero(blind[region] & mask) > .25 * n:
                continue
            pixels = np.zeros((h, w), dtype=bool)
            pixels[region] = mask
            candidates.append(Segment(pixels, float(item.score), (x0+x, y0+y, x1+x, y1+y), n))
    return _merge(candidates)[:limit]
