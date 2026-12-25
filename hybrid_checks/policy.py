"""Rank likely foreground omissions using only RGB and the first-pass mask."""
import math

import cv2
import numpy as np


def rank(rgb, masks, threshold, budget):
    """Budget is a per-shot ceiling, never a minimum. The 3D fade covers the top half."""
    h = masks.shape[1]
    band = slice(round(.05*h), round(.50*h))
    area = masks[:, band].mean(axis=(1, 2))
    rows = []
    for i, (frame, mask) in enumerate(zip(rgb, masks)):
        y = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        edges = cv2.morphologyEx(y, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        outside = 1. - cv2.dilate(mask, np.ones((7, 7), np.uint8))
        detail = np.minimum(.4, edges[band])
        missed = float((detail * outside[band]).mean())
        # Ignore the thin anti-aliased rim. Broad fractional interiors may be holes.
        uncertain = cv2.erode(4 * mask * (1 - mask), np.ones((3, 3), np.uint8))
        soft = float(uncertain[band].mean())
        near = area[max(0, i-1):i+2]
        gap = float(near.max() - area[i])
        jump = float(np.max(np.abs(near-area[i])))
        signal = min(1., float(detail.mean()) / .055)
        parts = {
            "未覆盖纹理": .55 * min(1., missed / .06),
            "内部半透明": .40 * min(1., soft / .085),
            "相邻帧缺失": .24 * min(1., gap / .26),
            "面积突变": .12 * min(1., jump / .28),
            "近空遮罩": .22 if mask.mean() < .015 else 0.,
            "近满遮罩": .50 if mask.mean() > .97 else 0.,
        }
        score = min(1., signal * sum(parts.values()))
        rows.append(dict(index=i, score=round(score, 4),
                         reasons=[k for k, v in parts.items() if v >= .10]))
    candidates = sorted((r for r in rows if r["score"] >= threshold), key=lambda r: -r["score"])
    limit = math.ceil(len(rows)*budget)
    selected = sorted(row["index"] for row in candidates[:limit])
    return rows, selected

def evaluate(ben, candidate):
    """Reject blank, solid, or destructive replacements. Preserve BEN3 when unsure."""
    if not np.isfinite(candidate).all():
        return "数值异常"
    coverage = float(candidate.mean())
    if coverage < .001 or coverage > .975:
        return "接近空白或满屏"
    solid = ben > .85
    if solid.mean() > .012 and candidate[solid].mean() < .60:
        return "丢失已有主体"
    if ben.mean() < .04 and coverage > .80:
        return "从近空跳到满屏"
    return "采用"
