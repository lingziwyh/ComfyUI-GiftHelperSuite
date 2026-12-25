"""Recover missed transitions in the upper-priority gift composite."""
import cv2
import numpy as np
import comfy.model_management as mm

from .quality import thumbnail


def transition_windows(images, rows, indices, thumbs, weight):
    """Check RGB only after a clipped scene mask and two much smaller keys."""
    if weight is None:
        return [], set()
    suspect = []
    for p in range(1, len(indices)-2):
        r = rows[p]
        if (r['area'] < .55 or r['completeness'] > .35 or r['temporal'] > .45
                or r['score'] >= .60 or r['area'] < rows[p-1]['area'] + .15
                or (thumbs[p] >= .45).mean() < .70):
            continue
        if all(k['valid'] and k['area'] < r['area']*.35 for k in rows[p+1:p+3]):
            suspect.append(p)
    if not suspect:
        return [], set()

    # Only scan short neighborhoods of suspect keys. A fast pan has high
    # adjacent deltas; an isolated flash returns to the previous appearance.
    h, w = images.shape[1:3]
    size = (max(8, round(64*w/max(h,w))), max(8, round(64*h/max(h,w))))
    samples, changes = {}, {}

    def sample(i):
        if i not in samples:
            mm.throw_exception_if_processing_interrupted()
            samples[i] = thumbnail(images[i, :, :, :3], size)
        return samples[i]

    def distance(a, b):
        return float(cv2.absdiff(sample(a), sample(b)).mean())

    def delta(i):
        if i not in changes:
            changes[i] = distance(i, i-1)
        return changes[i]

    def is_cut(i):
        if i < 3 or i+2 >= len(images) or delta(i) <= .12:
            return False
        adjacent = [delta(k) for k in range(max(1,i-3), min(len(images),i+4)) if k != i]
        if delta(i) <= 2.1 * np.median(adjacent):
            return False
        return min(distance(i-2,i+1), distance(i-3,i+2)) > .55 * delta(i)

    cuts, blocked = set(), set()
    for p in suspect:
        t = indices[p]
        radius = min(6, max(2, (indices[p+1]-t)//3))
        start = next((i for i in range(t,max(t-radius-1,indices[p-1]),-1) if is_cut(i)), None)
        if start is None:
            continue
        limit = min(indices[-1], t+120, indices[min(p+8,len(indices)-1)])
        stop = next((i for i in range(t+1,limit+1) if is_cut(i)), len(images))
        if stop <= indices[p+2] or not any(
                r['valid'] and r['score'] >= .55 for r in rows[p+1:] if r['frame'] < stop):
            continue
        cuts.add(start)
        if stop < len(images):
            cuts.add(stop)
        blocked.add(t)
    if not blocked:
        return [], set()
    bounds = [0, *sorted(cuts), len(images)]
    windows = []
    for lo, hi in zip(bounds, bounds[1:]):
        keys = [j for j,t in enumerate(indices) if lo <= t < hi and
                t not in blocked and rows[j]['valid']]
        if not keys:
            return [], set()
        j = max(keys, key=lambda k: rows[k]['score'])
        windows.append((lo,hi-1,indices[j]))
    return windows, blocked


def restore_windows(restore, images, seeds, out, indices, rows, windows, best, report, interrupt, priority):
    """Keep detail repair within the same boundaries as the tracker."""
    if len(windows) == 1:
        restore(images, seeds, out, indices, rows, windows[0][2], best, report, interrupt, priority)
        return
    report['structure_checks'] = []
    for lo, hi, key in windows:
        local = [j for j,t in enumerate(indices) if lo <= t <= hi]
        times = [indices[j] for j in local]
        detail = dict(checks=report['checks'], rejected=report['rejected'])
        window_best = max(rows[j]['score'] for j in local if rows[j]['valid']
                          and indices[j] not in report['scene_masks'])
        restore(images, seeds, out, times, [rows[j] for j in local], key,
                window_best, detail, interrupt, priority)
        report['structure_checks'].extend(detail['structure_checks'])
        for name in ('key_protections','local_corrections','reinforced_frames'):
            if name in detail:
                report[name] = report.get(name,0) + detail[name]
        if lo > 0:
            hold_detail(images, seeds, out, times, key, lo, hi, report, interrupt)


def hold_detail(images, seeds, out, times, key, lo, hi, report, interrupt):
    """Retain an isolated narrow structure only while its own edges stay put."""
    # Do not carry the old identity through a new accepted seed.
    lo = max([lo] + [e['frame']+1 for e in report['checks'] if e['reset'] and lo <= e['frame'] < key])
    hi = min([hi] + [e['frame']-1 for e in report['checks'] if e['reset'] and key < e['frame'] <= hi])
    future = [t for t in times if key < t <= hi]
    if len(future) < 2:
        return
    h, w = out.shape[-2:]
    scale = min(1., 320 / max(h,w))
    size = (round(w*scale),round(h*scale))
    if min(size) < 48:
        return
    sw, sh = size
    seed = thumbnail(seeds[key],size)
    _, labels, boxes, _ = cv2.connectedComponentsWithStats((seed > .45).astype(np.uint8))
    for label,(x,y,bw,bh,count) in enumerate(boxes[1:],1):
        if not (.002*seed.size <= count <= .06*seed.size and bh >= 2.3*bw
                and bh > .12*sh and y < .4*sh and y > 1 and x > 3
                and x+bw < sw-3 and y+bh < sh-1):
            continue
        component = labels == label
        if any(thumbnail(seeds[t],size)[component].mean() > .25 for t in future[:2]):
            continue
        pad = max(2,round(.15*bw))
        base = np.s_[y+bh//2:y+bh, max(0,x-pad):min(sw,x+bw+pad)]

        def edges(t):
            rgb = thumbnail(images[t,:,:,:3],size)
            gray = cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
            return cv2.Sobel(cv2.GaussianBlur(gray,(5,5),1.),cv2.CV_32F,1,0)

        ref = edges(key)
        def agreement(g):
            return float(cv2.matchTemplate(g[base],ref[base],cv2.TM_CCOEFF_NORMED)[0,0])

        if ref[base].std() < .04 or any(agreement(edges(t)) < .85 for t in future[:2]):
            continue
        # A local gradient projection fades weak edges independently during a
        # flash. Never synthesize foreground outside the original soft seed.
        def smooth(v):
            return cv2.GaussianBlur(v,(0,0),max(2.,.012*sh))

        norm = np.maximum(smooth(ref*ref),.00008)
        region = cv2.dilate(component.astype(np.uint8),np.ones((3,3),np.uint8))
        support = seed*region
        first, end = key, key
        for timespan in (range(key,hi+1), range(key-1,lo-1,-1)):
            for t in timespan:
                interrupt()
                g = edges(t)
                if agreement(g) < .65:
                    break
                strength = np.clip((smooth(ref*g)/norm-.12)/.55,0.,1.)
                floor = np.minimum(support,.12+.48*strength)
                dst = out[t].numpy()[:h//2]
                np.maximum(dst,cv2.resize(floor,(w,h))[:h//2],out=dst)
                first, end = min(first,t), max(end,t)
        if end > first:
            report.setdefault('stable_details',[]).append(dict(start=first, end=end,
                fraction=round(float(count/seed.size),5)))
