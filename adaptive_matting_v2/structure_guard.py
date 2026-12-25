"""Structure-aware initialization and local foreground repair for MatAnyone2."""
import cv2
import numpy as np

from .gradient import importance
from .quality import similarity, thumbnail


def deficits(ref, pred, weight=None):
    """Find supported foreground losses in overlapping windows, independent of subject size."""
    core = (ref >= .84).astype(np.float32)
    if weight is not None:
        core *= weight > .07
    loss = core * (pred < .48)
    window = max(9, round(min(ref.shape) * .075) | 1)
    def count(x):
        return cv2.boxFilter(x, -1, (window, window), normalize=False,
                             borderType=cv2.BORDER_CONSTANT)
    support = count(core)
    missing = count(loss)
    relative = missing / np.maximum(support, 1.)
    # Thin anti-aliased outlines can differ by one pixel without losing a part.
    interior = cv2.erode(loss, np.ones((3, 3), np.uint8))
    strong = (missing >= max(7, window*window*.03)) & (count(interior) >= 2)
    if weight is not None:
        # Local ratios alone cancel the gradient. Preserve the absolute influence too.
        relative *= np.sqrt(weight)
        strong &= weight > .07
    peak = float(np.max(relative, where=strong, initial=0.))
    return strong, relative, peak


def initialize(backend, model, core, frame, seed, limit, start, memo, records, upper_priority, interrupt):
    """Probe the real first-frame predictions. Replay only if the memory has drifted."""
    def fresh(rounds):
        batch = frame.unsqueeze(0).expand(rounds, -1, -1, -1)
        p = backend.warming_up2(seed, core, rounds, batch)
        return core, p

    if start in memo:
        return fresh(memo[start])
    h, w = seed.shape
    scale = min(1., 256 / max(h, w))
    size = (max(1, round(w*scale)), max(1, round(h*scale)))
    weight = importance(upper_priority,size)
    ref = thumbnail(seed, size) / 255.
    core, p = fresh(1)
    trials = []
    best, choice = -1., 1
    reason = 'limit'
    previous = None
    for step in range(1,limit+1):
        interrupt()
        if step > 1:
            p = core.step(frame, first_frame_pred=True)
        pred = thumbnail(core.output_prob_to_mask(p), size)
        _, _, peak = deficits(ref, pred, weight)
        iou = similarity(ref, pred, weight)
        score = iou - .18*peak
        trials.append(dict(step=step, iou=round(iou,5), local_loss=round(peak,5)))
        if score > best:
            best, choice = score, step
        if peak >= .27 or iou < .86:
            reason = 'structure_loss'
            break
        if score < best - .004:
            reason = 'drift'
            break
        if previous is not None and similarity(previous, pred, weight) >= .992:
            reason = 'converged'
            # Within tolerance keep the current state instead of another inference.
            if best-score <= .001:
                choice = step
            break
        previous = pred
    if choice != step:
        side = core.max_internal_size
        del core, p
        core = backend.InferenceCore(model, cfg=model.cfg)
        core.max_internal_size = side
        core, p = fresh(choice)
    memo[start] = choice
    records.append(dict(frame=start, steps=choice, reason=reason, trials=trials))
    return core, p


def restore(images, seeds, output, indices, rows, anchor, best, report, interrupt, upper_priority=None):
    """Repair local omissions after backfill. Never copy foreground RGB or remove a tracked part."""
    h, w = output.shape[-2:]
    scale = min(1., 320/max(h,w))
    size = (max(1,round(w*scale)),max(1,round(h*scale)))
    priority = importance(upper_priority,size)
    limit = h//2 if priority is not None else h
    trusted = {anchor} | {event['frame'] for event in report['checks'] if event['reset']}
    blocked = set(report['rejected'])
    patches = {}
    events = report['structure_checks'] = []
    for pos,t in enumerate(indices):
        interrupt()
        row = rows[pos]
        seed_frame = t in trusted
        event = dict(frame=t, seed=seed_frame, action='unchanged')
        events.append(event)
        if t in blocked or not row['valid'] or row['score'] < max(.44, .67*best):
            event['action'] = 'untrusted'
            continue
        ref = thumbnail(seeds[t],size)
        pred = thumbnail(output[t],size)
        strong, frac, peak = deficits(ref,pred,priority)
        event['peak_loss'] = round(peak,4)
        # A trusted seed is our reference. Other checks need evidence that the
        # tracked subject and the fresh mask still describe the same layer.
        if not seed_frame and (similarity(ref,pred,priority)<.61 or row['temporal']<.27):
            event['action'] = 'uncertain_match'
            continue
        threshold = .12 if seed_frame else .22
        hot = strong & (frac>=threshold)
        if not hot.any():
            continue
        radius = max(2, round(min(ref.shape)*.035))
        region = cv2.dilate(hot.astype(np.uint8),np.ones((radius*2+1,)*2,np.uint8))
        # Expand only through confident, missing mask pixels. Don't fill real openings.
        region = region * ((ref > .62) & (pred < .78)).astype(np.uint8)
        if row['light_coverage'] is not None:
            region *= (thumbnail(images[t,:,:,:3],size).max(axis=2) > .10)
        if priority is not None:
            region *= priority>.07
            # Keep the global guard as well: concentrating weight near the top
            # must not legitimize a large unsupported change of identity.
            if not seed_frame and region.sum() > max(1.,ref.sum())*.08:
                event['action'] = 'too_broad'
                continue
        if not region.any():
            continue
        if priority is None:
            fraction = float(region.sum()/max(1.,ref.sum()))
        else:
            fraction = float((region*priority).sum()/max(.05*float(priority.sum()), (ref*priority).sum()))
        if not seed_frame and fraction > (.08 if priority is None else .16):
            event['action'] = 'too_broad'
            continue
        support = cv2.dilate(region,np.ones((3,3),np.uint8)).astype(np.float32)
        event.update(action='key_protection' if seed_frame else 'local_correction',
                     fraction=round(fraction,5))
        if priority is not None:
            support *= priority>.05
        patches[t] = support*ref
        # Use original resolution at the trusted checkpoint.
        dst = output[t].numpy()
        gate = cv2.resize(support,(w,h))
        src = seeds[t].detach().float().cpu().numpy()
        np.maximum(dst[:limit],src[:limit]*gate[:limit],out=dst[:limit])
    report['key_protections'] = sum(e['action']=='key_protection' for e in events)
    report['local_corrections'] = sum(e['action']=='local_correction' for e in events)
    if not patches or min(size)<48:
        return

    # Transport only missing detail, stopping at cuts, failed motion matches or
    # the next key. Complementary weights prevent a single-frame mask flash.
    gray = {}
    def luminance(i):
        if i not in gray:
            rgb = thumbnail(images[i,:,:,:3],size)
            gray[i] = (cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)*255).clip(0,255).astype(np.uint8)
        return gray[i]
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    y,x = np.indices((size[1],size[0]),dtype=np.float32)
    grid = np.dstack((x,y))
    for a,b in zip(indices,indices[1:]):
        if b-a<2 or (a not in patches and b not in patches):
            continue
        fills = {}
        for u,v,d in ((a,b,1),(b,a,-1)):
            if u not in patches:
                continue
            patch = patches[u]
            for t in range(u+d,v,d):
                interrupt()
                dist = abs(t-u)
                if dist>=16:
                    break
                now, prev = luminance(t),luminance(t-d)
                coords = grid+flow.calc(now,prev,None)
                diff = cv2.absdiff(now,cv2.remap(prev,coords,None,cv2.INTER_LINEAR))
                patch = cv2.remap(patch,coords,None,cv2.INTER_LINEAR)
                patch *= np.clip((60.-diff.astype(np.float32))/36.,0.,1.)
                if priority is not None:
                    patch *= priority>.05
                if patch.max()<.15:
                    break
                weight = 1.-dist/min(16,b-a)
                if t not in fills:
                    fills[t] = np.zeros_like(patch)
                fills[t] += patch * (weight*weight*(3.-2.*weight))
        for t,floor in fills.items():
            dst = output[t].numpy()
            np.maximum(dst[:limit],cv2.resize(floor,(w,h))[:limit],out=dst[:limit])

    consecutive = any(a in patches and b in patches for a,b in zip(indices,indices[1:]))
    if consecutive:
        report['reinforced_frames'] = reinforce(patches, indices, seeds, size, luminance,
                                                 output, events, interrupt, priority)


def reinforce(patches, indices, seeds, size, gray, output, events, interrupt, priority):
    """Two-sided evidence for persistent detail that fades between local fixes."""
    trusted = {e['frame'] for e in events if e['action'] in ('key_protection','local_correction','unchanged')}
    changed = 0
    h,w = output.shape[1:]
    for a,b in zip(indices,indices[1:]):
        if (a not in trusted or b not in trusted or b-a>16 or b-a<2
                or (a not in patches and b not in patches)):
            continue
        # In regions that stay put, both masks and both source appearances must
        # agree before extending a repair. No forward projection across a cut.
        left = thumbnail(seeds[a],size)
        right = thumbnail(seeds[b],size)
        ref = np.minimum(left,right)
        loc = np.maximum(patches.get(a,0.),patches.get(b,0.))
        reach = cv2.dilate(loc,np.ones((11,11),np.uint8))
        la,lb=gray(a),gray(b)
        stable = (ref>.85) & (reach>.5) & (cv2.absdiff(la,lb)<32)
        if priority is not None:
            stable &= priority>.05
        if not stable.any():
            continue
        floor = ref*stable
        for t in range(a+1,b):
            interrupt()
            now = gray(t)
            drift = np.maximum(cv2.absdiff(now,la),cv2.absdiff(now,lb))
            confirmed = floor*np.clip((45.-drift.astype(np.float32))/24.,0.,1.)
            dst = output[t].numpy()
            if np.max(confirmed-cv2.resize(dst,size,interpolation=cv2.INTER_AREA)) > .15:
                limit = h//2 if priority is not None else h
                np.maximum(dst[:limit],cv2.resize(confirmed,(w,h))[:limit],out=dst[:limit])
                changed += 1
    return changed
