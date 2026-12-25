"""Low-resolution, per-shot quality estimates. No learned confidence is assumed."""
import cv2
import numpy as np

from .gradient import area as visible_area, importance, ratio as weighted_ratio


def unit(x):
    return min(1., max(0., float(x)))


def similarity(x, y, weight=None):
    if weight is not None:
        return weighted_ratio(np.minimum(x,y),np.maximum(x,y),weight)
    return float(np.minimum(x, y).sum() / max(1., float(np.maximum(x, y).sum())))


def thumbnail(x, size):
    return cv2.resize(x.detach().float().cpu().numpy(), size, interpolation=cv2.INTER_AREA)


def mask_stats(mask):
    fg = (mask >= .45).astype(np.uint8)
    area = int(fg.sum())
    if not area:
        return 0., 0., 0.
    # Keep separate objects. Only very small islands count as fragmentation.
    _, _, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    sizes = stats[1:, cv2.CC_STAT_AREA]
    tiny = sizes[sizes < max(4, area * .001)].sum() / area
    border = np.concatenate((fg[0], fg[-1], fg[:, 0], fg[:, -1]))
    return area / fg.size, unit(1. - border.mean() * 3), unit(1. - 3 * tiny)


def estimate(frames, masks, indices, upper_priority=None):
    h, w = masks.shape[-2:]
    scale = min(1., 224 / max(h, w))
    size = (max(16, round(w * scale)), max(16, round(h * scale)))
    weight = importance(upper_priority,size)
    rgb = [thumbnail(frames[i, :, :, :3], size) for i in indices]
    gray = [(cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) * 255).clip(0, 255).astype(np.uint8) for x in rgb]
    matte = [np.clip(thumbnail(m, size), 0., 1.) for m in masks]
    count = len(matte)
    levels = [x.max(axis=-1) for x in rgb]
    dark_border = [np.mean(np.concatenate([v[0], v[-1], v[:, 0], v[:, -1]]) < .07) for v in levels]
    dark = bool(np.median(dark_border) > .70)
    if weight is None:
        measures = [mask_stats(m) for m in matte]
    else:
        # Do not count the artificial midline as a clipped object boundary.
        dark = False
        measures = []
        for m in matte:
            _, complete, clean = mask_stats(m*(weight>.02))
            measures.append((visible_area(m>=.45,weight), complete, clean))
        if max(a for a,_,_ in measures)<.02:
            # Nothing to correct in the visible area. Still keep a valid tracking seed.
            return estimate(frames,masks,indices)
    areas = np.array([x[0] for x in measures])
    reference = max(.015, float(np.percentile(areas, 70)))
    consistency = [[] for _ in indices]
    if count > 1:
        y, x = np.mgrid[:size[1], :size[0]].astype(np.float32)
        grid = np.dstack([x, y])
        flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST) if min(size) >= 48 else None
        for i in range(count - 1):
            j = i + 1
            pair = [similarity(matte[i], matte[j], weight)]
            if flow is not None:
                for a, b in [(i, j), (j, i)]:
                    shift = flow.calc(gray[a], gray[b], None)
                    warped = cv2.remap(matte[b], grid + shift, None, cv2.INTER_LINEAR)
                    pair.append(similarity(matte[a], warped, weight))
            agreement = max(pair[0], float(np.mean(pair)))
            consistency[i].append(agreement)
            consistency[j].append(agreement)
    rows = []
    for j, (m, img, value) in enumerate(zip(matte, gray, levels)):
        area, complete, clean = measures[j]
        support = m >= .45
        contrast = cv2.morphologyEx(img, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        boundary = cv2.morphologyEx(support.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
        edge = unit(float(contrast[boundary].mean()) / 62) if boundary.any() else 0.
        crisp = unit(float(np.percentile(contrast[support], 80)) / 65) if support.any() else 0.
        if weight is not None:
            sw = weight * support
            ew = weight * boundary
            edge = unit(float((contrast*ew).sum())/max(1.,float(ew.sum()))/62)
            crisp = unit(float((contrast*sw).sum())/max(1.,float(sw.sum()))/42)
        sharp = .65 * edge + .35 * crisp
        temporal = float(np.mean(consistency[j])) if count > 1 else .75
        coverage = unit(area / reference)
        # Slight preference for the interior; entering and exiting objects often truncate at endpoints.
        center = 1. - abs(2*j - (count-1)) / max(1, count-1)
        visibility = .75 * coverage + .25 * center
        score = .35*temporal + .25*complete + .15*sharp + .15*clean + .10*visibility
        if count >= 3 and j in (0, count-1):
            score *= .91
        valid = bool(area >= .0005 and area < .985 and np.isfinite(m).all())
        if weight is not None and area>=.985 and (m>=.45).mean()<.985:
            valid = bool(np.isfinite(m).all())
        if not valid:
            score = 0.
        score *= .48 + .52 * unit(area / (.38 * reference))
        light = None
        if dark:
            # This is a quality test only. Never inject bright pixels into the output.
            energy = np.maximum(value - .17, 0.)
            light = float((energy*m).sum() / max(.001, float(energy.sum())))
            score *= .32 + .68 * light
            valid = valid and light >= .40
        if not valid:
            score = min(score, .18)
        rows.append(dict(frame=indices[j], area=round(area, 5), visible=round(visibility,4),
                         temporal=round(temporal,4), completeness=round(complete,4),
                         sharpness=round(sharp,4), structure=round(clean,4),
                         light_coverage=round(light,4) if dark else None,
                         valid=bool(valid), score=round(score,5)))
    return rows, matte, levels, size


def gate(row, predicted, candidate, level, best, weight=None):
    """Keep the prediction unless there is positive evidence for changing it."""
    if not row["valid"] or row["score"] < max(.36, best * .60):
        return False, "weak_checkpoint"
    old_area = visible_area(predicted > .45,weight)
    ratio = row["area"] / max(.0001, old_area)
    overlap = similarity(predicted, candidate, weight)
    if row["light_coverage"] is not None:
        e = np.maximum(level - .17, 0.)
        old = float((predicted*e).sum() / max(.001, float(e.sum())))
        gain = row["light_coverage"] - old
        if old > .60 and (gain < .025 or ratio < .70):
            return False, "better_source_support"
        if gain < .015:
            return False, "no_visible_gain"
        return True, "source_recovery"
    if row["temporal"] < .30 and old_area > .01 and ratio < .65:
        return False, "unconfirmed_shrink"
    if row["temporal"] < .20 and old_area > .01:
        return False, "low_neighbor_agreement"
    if ratio < .46 and row["temporal"] < .65:
        return False, "unexpected_shrink"
    if ratio > 2.25 and row["temporal"] < .47:
        return False, "unconfirmed_growth"
    if overlap < .18 and old_area > .02 and row["temporal"] < .64:
        return False, "identity_conflict"
    if row["score"] < .78*best and .65 < ratio < 1.45:
        return False, "prefer_track"
    return True, "trusted_checkpoint"
