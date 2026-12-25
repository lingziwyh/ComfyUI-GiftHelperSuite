"""Shot-local, quality-guided MatAnyone2 propagation for GiftHelperSuite."""
import json
import logging
import time
from pathlib import Path

import cv2
import numpy as np
import torch

import comfy.model_management as mm
import comfy.utils
import folder_paths
from comfy_api.latest import io

from .gradient import area, disagreement, importance, ratio
from .structure_guard import initialize, restore
from .transition_guard import transition_windows, restore_windows
from .quality import estimate, gate, similarity, thumbnail

MISSING = object()


def parse_indices(images, masks, raw):
    indices = json.loads(raw)
    if not isinstance(indices, list) or not indices or any(type(i) is not int for i in indices):
        raise ValueError("Expected a nonempty JSON list of integer check indices.")
    if indices != sorted(set(indices)) or indices[0] < 0 or indices[-1] >= len(images):
        raise ValueError("Check indices must be strictly increasing and inside this shot.")
    if tuple(masks.shape) != (len(indices), *images.shape[1:3]):
        raise ValueError("Supply one original-size mask per check index.")
    return indices


def best_score(rows):
    return max((r['score'] for r in rows if r['valid']), default=0.)


def propagate(backend, model, frames, seeds, start, direction, stop, warmup, resolution, adaptive=None):
    """Yield one direction, with new memory for each independent pass."""
    processor = backend.InferenceCore(model, cfg=model.cfg)
    processor.max_internal_size = resolution
    device = processor.device
    mm.throw_exception_if_processing_interrupted()
    seed = (seeds[start].float().clamp(0, 1) * 255).to(torch.uint8).to(device, dtype=torch.float32)
    frame = frames[start].to(device)
    if adaptive is None:
        probability = backend.warming_up2(seed, processor, warmup, frame.unsqueeze(0).expand(warmup,-1,-1,-1))
    else:
        processor, probability = initialize(backend, model, processor, frame, seed, warmup,
                                            start, *adaptive, mm.throw_exception_if_processing_interrupted)
    yield start, processor.output_prob_to_mask(probability).cpu().clamp_(0,1)
    for t in range(start + direction, stop + direction, direction):
        mm.throw_exception_if_processing_interrupted()
        prob = processor.step(frames[t].to(device))
        yield t, processor.output_prob_to_mask(prob).cpu().clamp_(0,1)


def choose_anchor(rows, indices, thumbs, size, run, warmup, resolution, weight=None):
    candidates = sorted((j for j,r in enumerate(rows) if r['valid']), key=lambda j: -rows[j]['score'])
    # A one-off layer may otherwise win the anchor ranking by area alone.
    # Ignore it for selection only when a reliable alternative is available.
    excluded = set()
    if weight is not None and len(candidates) > 1:
        suspicious = {j for j in candidates if rows[j]['temporal'] < .18
                      and any(persistent_subject(j,rows,thumbs,weight,d) is not None
                              for d in (1,-1))}
        if suspicious:
            remaining = [j for j in candidates if j not in suspicious]
            if remaining and rows[remaining[0]]['score'] >= max(.44,.82*rows[candidates[0]]['score']):
                candidates, excluded = remaining, suspicious
                for j in excluded:
                    rows[j]['selection_reason'] = 'transient_border_layer'
    first = candidates[0]
    if len(candidates) < 2:
        return first
    second = next((j for j in candidates[1:] if abs(j-first)>1), candidates[1])
    if weight is not None:
        # If the visible structure is already stable, avoid propagating two
        # low-resolution trial tracks. Keep the probe for ambiguous entrances.
        stable = (len(indices)>2 and rows[first]['score']>=.90
                  and rows[first]['temporal']>=.75)
        clear = (rows[first]['score']>=.58 and rows[second]['score']<.32
                 and len(candidates)==2)
        if stable or clear:
            rows[first]['selection_reason'] = 'stable_upper' if stable else 'one_clear_candidate'
            return first
    if len(indices) > 2 and rows[first]['score'] - rows[second]['score'] > .085:
        return first
    trials = []
    for j in (first, second):
        start = indices[j]
        evidence = []
        for d in (-1,1):
            adj = j + d
            if not 0 <= adj < len(rows) or adj in excluded or not rows[adj]['valid']:
                continue
            end = indices[adj]
            if abs(end - start) > 24:
                continue
            for _, pred in run(start, d, end, min(warmup, 3), min(320, resolution)):
                pass
            projected = thumbnail(pred, size)
            evidence.append(similarity(projected, thumbs[adj], weight))
            if len(indices)==2:
                contained = ratio(np.minimum(projected, thumbs[adj]), thumbs[adj], weight)
                rows[j]['target_recall'] = round(float(contained), 5)
                rows[j]['projected_area'] = round(area(projected >= .45,weight), 5)
        if evidence:
            rows[j]['probe_iou'] = round(float(np.mean(evidence)), 5)
            trials.append(j)
    if len(trials)==2:
        for j in trials:
            r = rows[j]
            blend = .45 if len(indices)==2 else .24
            r['probe_score'] = round((1-blend)*r['score'] + blend*r['probe_iou'], 5)
        if len(indices)==2 and rows[first]['light_coverage'] is None:
            # A cropped foreground may be only partly segmented on one endpoint.
            # Require containment in both directions before favouring more coverage.
            big, small = sorted(trials, key=lambda j: -rows[j]['area'])
            a, b = rows[big], rows[small]
            if (a['area'] > 1.6*b['area'] and a['temporal'] < .35
                    and a['score'] >= .8*b['score'] and a['projected_area'] > 1.6*b['area']
                    and a['projected_area'] < .90 and a['target_recall'] >= .70 and b['probe_iou'] >= .60):
                a['selection_reason'] = 'two_key_containment'
                a['probe_score'] = round(.55*a['score']+.45*min(a['target_recall'],b['probe_iou']),5)
                return big
        return max(trials, key=lambda j: rows[j]['probe_score'])
    return first


def fade_whiteout(images, out, windows, blocked, report):
    """Let a genuine fade to white dissolve the matte before a recovered cut."""
    h, w = out.shape[-2:]
    size = (max(8,round(96*w/max(h,w))), max(8,round(96*h/max(h,w))))
    for lo, hi, _ in windows:
        if hi+1 not in blocked or hi-lo < 4:
            continue
        tail = []
        for t in range(hi, max(lo-1,hi-8), -1):
            gray = cv2.cvtColor(thumbnail(images[t,:,:,:3],size), cv2.COLOR_RGB2GRAY)
            mean, contrast = float(gray.mean()), float(gray.std())
            if tail and (mean > tail[-1][1]+.01 or contrast < tail[-1][2]-.01):
                break
            tail.append((t,mean,contrast,gray))
            if contrast >= .11 or mean < .76:
                break
        if (len(tail) < 3 or tail[0][1] < .86 or tail[0][2] > .06
                or tail[-1][1] - tail[0][1] > -.07 or tail[-1][2] < 2*tail[0][2]):
            continue
        for t,mean,contrast,gray in tail:
            if contrast >= .11 or mean < .76:
                continue
            # Keep locally distinct edges even against a nearly white field.
            local = np.sqrt(np.maximum(0.,cv2.blur(gray*gray,(7,7))-cv2.blur(gray,(7,7))**2))
            u = np.clip((np.maximum(local,contrast)-.03)/.08,0.,1.)
            gain = cv2.resize(u*u*(3.-2.*u), (w,h))
            out[t].numpy()[:] *= gain
            report.setdefault('whiteout_fade',[]).append(t)


def persistent_subject(pos, rows, thumbs, weight, step=1):
    """Separate a continuing subject from unsupported additions at the border."""
    if weight is None or not (0 <= pos-step < len(thumbs) and 0 <= pos+2*step < len(thumbs)):
        return None
    row = rows[pos]
    if row['temporal'] >= .18 or row['area'] < .04:
        return None
    # Use full masks: the true subject can be below the compositor's midline.
    main = thumbs[pos] >= .45
    h, w = main.shape
    _, labels, boxes, _ = cv2.connectedComponentsWithStats(main.astype(np.uint8))
    if len(boxes) < 3:
        return None
    other = [thumbs[j] >= .45 for j in (pos-step,pos+step,pos+2*step)]
    if min(o.sum() for o in other[1:]) < .003*main.size:
        return None
    cut, stable = [], []
    for k,(x,y,bw,bh,n) in enumerate(boxes[1:],1):
        if n < .002*main.size:
            continue
        comp = labels == k
        old, future, later = [np.count_nonzero(o & comp) / n for o in other]
        if future >= .15 and max(old,later) >= .12:
            stable.append(k)
        elif (min(x,y,w-x-bw,h-y-bh) <= 1 and old <= .12
              and max(future,later) < .04):
            cut.append(k)
        else:
            # Ambiguous or multi-object scene. Keep the ordinary reset.
            return None
    if len(stable) != 1 or not cut:
        return None
    excess = np.isin(labels,cut)
    if area(excess,weight) < .65 * row['area']:
        return None
    core = labels == stable[0]
    if np.count_nonzero(core & other[1]) < .18 * other[1].sum():
        return None
    # Verify that the two following checks continue the same layer.
    if np.count_nonzero(other[1] & other[2]) < .15 * min(other[1].sum(),other[2].sum()):
        return None
    support = cv2.dilate(core.astype(np.uint8),np.ones((5,5),np.uint8))
    return support, main & ~core


def prune_backfill(out, start, stop, support, excess):
    """Block disconnected remnants of a rejected layer in an opposing track."""
    h, w = out.shape[-2:]
    sh, sw = support.shape
    kernel = np.ones((7,7),np.uint8)
    suspect = cv2.dilate(excess.astype(np.uint8),kernel).astype(bool)
    changed = 0
    direction = 1 if stop > start else -1
    for offset in range(1, min(abs(stop-start),49)):
        t = start + offset*direction
        mm.throw_exception_if_processing_interrupted()
        mask = thumbnail(out[t],(sw,sh))
        active = (mask > .16).astype(np.uint8)
        count, labels = cv2.connectedComponents(active)
        previous = cv2.dilate(support,kernel)
        overlap = np.bincount(labels[previous>0],minlength=count)
        sizes = np.bincount(labels.ravel(),minlength=count)
        matched = overlap > .15 * sizes
        matched[0] = False
        if not matched.any():
            break
        keep = matched[labels]
        if np.count_nonzero(keep & (support>0)) < .30 * support.sum():
            break
        support = keep.astype(np.uint8)
        if count <= 2:
            continue
        hits = np.bincount(labels[suspect],minlength=count)
        stray = (~matched) & (hits > .25*sizes)
        stray[0] = False
        if not stray.any():
            continue
        erase = cv2.dilate(stray[labels].astype(np.uint8),kernel)
        erase[cv2.dilate(support,kernel)>0] = 0
        if erase.any():
            suspect |= erase > 0
            out[t].numpy()[cv2.resize(erase,(w,h),interpolation=cv2.INTER_NEAREST)>0] = 0.
            changed += 1
    return changed


def bridge_flash(image, merged, alternate, size):
    """Limit one-sided matte growth near a dark, empty checkpoint."""
    # Keep anything supported by the opposing track. Scale only the excess
    # through the same .12 to .60 ramp that will harden the foreground.
    rgb = thumbnail(image[..., :3], size)
    value = cv2.GaussianBlur(rgb.max(axis=2), (0,0), 1.5)
    if (value[:size[1]//2] < .45).mean() < .025:
        return False
    ceiling = .12 + .48 * np.clip((value-.22)/.50, 0., 1.)
    h,w = merged.shape
    limits = cv2.resize(ceiling, (w,h))
    np.maximum(limits, alternate.numpy(), out=limits)
    dst = merged.numpy()
    np.minimum(dst, limits, out=dst)
    return True


def fade_to_gap(original, revised, size, fraction):
    """Feather a disappearing track without softening the part both passes see."""
    dst = original.numpy()
    np.minimum(dst, revised.numpy(), out=dst)
    small = thumbnail(revised, size)
    sigma = max(1., min(size)*.075*(1.-fraction))
    soft = cv2.GaussianBlur(small, (0,0), sigma)
    # Encode the fade before hardening so it does not turn into a hard cut.
    h,w = dst.shape
    np.maximum(dst, cv2.resize(.12 + .48*fraction*soft, (w,h)), out=dst)


class GiftAdaptiveMattingV2(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="GiftAdaptiveMattingV2", display_name="自适应视频抠像 V2｜MatAnyone2",
            category="Gift/Video Matting",
            description="自动选帧、双向传播、自适应预热、局部结构纠错和关键帧保护。3D 可启用上半幅渐变权重。分数为镜头内质量估计。",
            inputs=[
                io.Image.Input("images"),
                io.Mask.Input("check_masks"),
                io.String.Input("check_indices", force_input=True),
                io.Float.Input("disagreement_threshold", default=.025, min=.001, max=1., step=.005),
                io.Float.Input("focus_ratio", default=.60, min=.1, max=1., step=.05),
                io.Int.Input("n_warmup", default=10, min=1, max=30,
                             tooltip="预热次数上限。根据结构损失和收敛情况自动提前停止。"),
                io.Int.Input("max_internal_size", default=1024, min=256, max=4096, step=32),
                io.Boolean.Input("auto_download", default=True, optional=True),
                io.Boolean.Input("protect_foreground", default=False, optional=True,
                                 tooltip="中价 3D 前景保护。允许新进入的近景遮挡物和前景主体一同保留。黑底建议关闭。"),
                io.Boolean.Input("gradient_priority", default=False, optional=True,
                               tooltip="用于前景实心保护。上半幅按渐变加权，下半幅仅参与完整视频跟踪。开启后替代 focus_ratio。"),
                io.Mask.Input("fallback_masks", optional=True, lazy=True,
                              tooltip="Optional second check-mask provider, requested only if no strong primary seed exists."),
            ],
            outputs=[io.Mask.Output(display_name="alpha"), io.String.Output(display_name="quality_report"),
                     io.Int.Output(display_name="anchor_index"), io.Float.Output(display_name="quality_score")],
        )

    @classmethod
    def check_lazy_status(cls, images, check_masks, check_indices, fallback_masks=MISSING, **kwargs):
        if fallback_masks is None:
            ids = parse_indices(images, check_masks, check_indices)
            upper_priority = kwargs.get('gradient_priority') if kwargs.get('protect_foreground') else None
            if best_score(estimate(images, check_masks, ids, upper_priority)[0]) < .44:
                return ["fallback_masks"]
        return []

    @classmethod
    def execute(cls, images, check_masks, check_indices, disagreement_threshold, focus_ratio,
                n_warmup, max_internal_size, auto_download=True, fallback_masks=None, protect_foreground=False,
                gradient_priority=False):
        started = time.perf_counter()
        indices = parse_indices(images, check_masks, check_indices)
        upper_priority = protect_foreground and gradient_priority is True
        scores = estimate(images, check_masks, indices, upper_priority)
        report = dict(structure_revision=2, temporal_revision=5, warmups=[], frames=len(images), protect_foreground=bool(protect_foreground), check_indices=indices, provider="primary",
                      checks=[], rejected=[], reset_count=0, primary_best=best_score(scores[0]))
        if fallback_masks is not None and report['primary_best'] < .44:
            parse_indices(images, fallback_masks, check_indices)
            alternate = estimate(images, fallback_masks, indices, upper_priority)
            report['fallback_best'] = best_score(alternate[0])
            if report['fallback_best'] > report['primary_best']:
                scores, check_masks = alternate, fallback_masks
                report['provider'] = 'fallback'
        rows, thumbs, levels, size = scores
        weight = importance(upper_priority,size)
        if weight is not None:
            report['gradient_importance'] = dict(profile='shared_top_half', revision=2, upper_fraction=.5,
                mean=round(float(weight.mean()),5), lower_max=float(weight[size[1]//2:].max()))
        report['candidates'] = rows
        best = best_score(rows)

        def finish(result, anchor, quality):
            report.update(anchor_index=anchor, quality_score=quality,
                          seconds=round(time.perf_counter()-started, 3))
            logging.info("[GiftAdaptiveMattingV2] anchor=%d quality=%.3f resets=%d time=%.2fs",
                         anchor, quality, report['reset_count'], report['seconds'])
            summary = dict(anchor_index=anchor, quality_score=quality, status=report['status'],
                           reset_count=report['reset_count'], seconds=report['seconds'])
            return io.NodeOutput(result, json.dumps({**summary, **report},ensure_ascii=False), anchor, quality)

        if not best:
            report['status'] = 'no_valid_anchor'
            return finish(torch.zeros(images.shape[:3], dtype=torch.float32), -1, 0.)

        from .. import gift_video_matting as helper
        backend = helper.matanyone_backend(Path(folder_paths.models_dir), auto_download)
        legacy = Path(backend.__file__).parent / "checkpoint" / "matanyone2.pth"
        checkpoint = helper.ensure_model('matanyone2', Path(folder_paths.models_dir), extra_paths=(legacy,),
                                         auto_download=auto_download, cancelled=mm.throw_exception_if_processing_interrupted)
        device = mm.get_torch_device()
        mm.free_memory(8 * 1024**3,device)
        model = helper.load_matanyone2(backend, checkpoint, device)
        model.cfg.max_internal_size = max_internal_size
        model.cfg.max_mem_frames = 5
        model.cfg.use_long_term = False
        frames = images[..., :3].permute(0,3,1,2)
        seeds = dict(zip(indices,check_masks))
        positions = {t:j for j,t in enumerate(indices)}
        adaptive = ({}, report['warmups'],upper_priority)
        def run(start,d,stop,warmup=None,side=max_internal_size):
            # Anchor ranking uses the same fixed, short probes as before.
            return propagate(backend,model,frames,seeds,start,d,stop,
                             n_warmup if warmup is None else warmup,side,
                             adaptive if warmup is None else None)

        anchor_weight = weight
        if weight is not None and max(area(m >= .45, weight) for m in thumbs) < .02:
            # No stable upper reference: first acquire the moving object in the
            # whole frame so it remains tracked as it enters the visible half.
            anchor_weight = None
            report['gradient_importance']['seed_context'] = 'sparse_upper'
        windows, blocked = transition_windows(images, rows, indices, thumbs, weight)
        if windows:
            # Keep the original probe budget. Probe only within the best window
            # and use the highest valid check as the other windows' seed.
            k = max(range(len(windows)), key=lambda i: rows[positions[windows[i][2]]]['score'])
            lo, hi, _ = windows[k]
            local = [i for i,t in enumerate(indices) if lo <= t <= hi and t not in blocked]
            pick = choose_anchor([rows[i] for i in local], [indices[i] for i in local],
                                 [thumbs[i] for i in local], size, run, n_warmup,
                                 max_internal_size, anchor_weight)
            j = local[pick]
            windows[k] = (lo, hi, indices[j])
            report['windows'] = windows
            report['rejected'].extend(sorted(blocked))
            report['scene_masks'] = sorted(blocked)
        else:
            j = choose_anchor(rows, indices, thumbs, size, run, n_warmup, max_internal_size, anchor_weight)
            windows = [(0, len(images)-1, indices[j])]
        original_anchor = indices[j]
        quality = rows[j].get('probe_score',rows[j]['score'])
        report['status'] = 'ok' if best >= .44 else 'low_quality'
        report['selection_seconds'] = round(time.perf_counter()-started,3)
        out = torch.empty(images.shape[:3],dtype=torch.float32,device="cpu")
        progress = comfy.utils.ProgressBar(len(images))
        repairs = []
        passes = [(lo,hi,key,d,end) for lo,hi,key in windows
                  for d,end in ((1,hi),(-1,lo)) if end!=key or (lo==hi and d==1)]
        for lo,hi,anchor,d,end in passes:
            j = positions[anchor]
            local_best = best if not blocked else best_score(
                [r for r in rows if lo <= r['frame'] <= hi and r['frame'] not in blocked])
            stream = run(anchor,d,end)
            _, seed_output = next(stream)
            if d==1 or anchor==hi:
                out[anchor].copy_(seed_output)
                progress.update(1)
            last = anchor
            previous_area = rows[j]["area"]
            dark_gap = None
            for t in range(anchor+d, end+d, d):
                _, predicted = next(stream)
                if t in positions and t not in blocked:
                    pos = positions[t]
                    row = rows[pos]
                    current = thumbnail(predicted,size) if weight is not None else None
                    if weight is None:
                        error = helper.disagreement_score(predicted, seeds[t].cpu(), focus_ratio)
                    else:
                        error = disagreement(current,thumbs[pos],weight)
                    correct = False
                    reason = 'consistent'
                    if error >= disagreement_threshold:
                        if current is None:
                            current = thumbnail(predicted,size)
                        correct, reason = gate(row, current, thumbs[pos],
                                               levels[pos], local_best, weight)
                        if protect_foreground and row['valid'] and row['light_coverage'] is None:
                            track = current
                            tracked_area = area(track >= .45,weight)
                            intersection = np.minimum(track, thumbs[pos])
                            keep = ratio(intersection,track,weight)
                            contained = ratio(intersection,thumbs[pos],weight)
                            # Allow near-layer additions even if the new occluder was
                            # absent on adjacent keys. Reject solid scene plates.
                            if (row['area'] > tracked_area + .025 and row['area'] < .86
                                    and row['score'] >= .36 and row['structure'] > .70
                                    and (keep >= .60 or (tracked_area < .01 and row['temporal'] > .18))):
                                correct, reason = True, 'protect_new_foreground'
                            elif (row['area'] < .76*tracked_area and contained > .82
                                  and tracked_area < .87 and row['temporal'] < .65):
                                correct, reason = False, 'retain_visible_layers'
                            # Recover the subject after a near-empty track, even
                            # when the adjacent scene has very little overlap.
                            elif (weight is not None and reason == 'low_neighbor_agreement'
                                  and previous_area < .015 and row['score'] >= .55
                                  and row['structure'] >= .80 and .04 < row['area'] < .80
                                  and contained >= .90 and keep >= .68):
                                correct, reason = True, 'recover_after_gap'
                        # Guard a single shrunken mask between two larger ones when the
                        # continuous track still covers the candidate. Avoid a false reset.
                        if (correct and row['light_coverage'] is None and 0 < pos < len(rows)-1
                                and lo <= indices[pos-1] and indices[pos+1] <= hi
                                and indices[pos-1] not in blocked and indices[pos+1] not in blocked
                                and row['area'] < .82 * min(rows[pos-1]['area'], rows[pos+1]['area'])):
                            track = current
                            recall = ratio(np.minimum(track,thumbs[pos]),thumbs[pos],weight)
                            if area(track >= .45,weight) > row['area'] * 1.16 and recall >= .80:
                                correct, reason = False, 'isolated_shrink'
                    if (weight is not None and error >= disagreement_threshold and row['valid']
                            and anchor_weight is None and row['score'] >= .52):
                        # Full context only resolves identity when the upper part is tiny.
                        full = current
                        overlap = float(np.minimum(full, thumbs[pos]).sum())
                        if (thumbs[pos].mean() > full.mean() + .035
                                and overlap > .35 * min(full.sum(),thumbs[pos].sum())):
                            correct, reason = True, 'entering_foreground'
                    if (correct and reason == 'protect_new_foreground' and weight is not None
                            and error >= .50 and row['temporal'] < .18):
                        # Check both directions without looking outside this window.
                        for step in (1,-1):
                            neighbors = (pos-step, pos+step, pos+2*step)
                            if any(not 0 <= k < len(rows) or not lo <= indices[k] <= hi
                                   or indices[k] in blocked for k in neighbors):
                                continue
                            parts = persistent_subject(pos, rows, thumbs, weight, step)
                            if parts is None:
                                continue
                            support, excess = parts
                            src = seeds[t]
                            keep = cv2.resize(support,(src.shape[1],src.shape[0]),interpolation=cv2.INTER_NEAREST)
                            seeds[t] = src.masked_fill(torch.as_tensor(keep==0,device=src.device),0.)
                            report.setdefault('scene_extras', []).append(t)
                            if step == -d and abs(indices[pos+2*step]-t) < abs(last-t):
                                repairs.append((t,last,support,excess))
                            reason = 'persistent_subject'
                            break
                    reacquire = reason == 'recover_after_gap'
                    if weight is not None:
                        previous_area = row['area'] if correct else area(current >= .45,weight)
                        if reason == 'persistent_subject':
                            previous_area = area((thumbs[pos] >= .45) & (support > 0),weight)
                        if (not correct and error >= max(.30,disagreement_threshold) and row['area'] < .01
                                and previous_area > .08 and area(levels[pos] < .20,weight) > .80):
                            dark_gap = t
                    event = dict(frame=t,direction=d,disagreement=round(error,5),reason=reason,
                                 reset=correct,backfill_start=last if correct else None)
                    report['checks'].append(event)
                    if correct:
                        stream.close()
                        stream=run(t,d,end)
                        _,predicted=next(stream)
                        report['reset_count']+=1
                        boundary = indices[pos-d] if reacquire else last
                        span = abs(t-boundary)
                        if span > 1:
                            # Omit the tail with zero blend weight. The next
                            # propagation always starts with independent memory.
                            count = span-1 if reacquire else (4*span-1)//5
                            flash = (dark_gap is not None and not reacquire
                                     and area(levels[pos] > .30,weight) > .50
                                     and area(levels[positions[last]] > .30,weight) > .50)
                            event['backfill_start'] = boundary
                            if flash:
                                event['dark_gap'] = dark_gap
                            for earlier,revised in run(t,-d,t-d*count):
                                if earlier==t:
                                    continue
                                u = abs(earlier-boundary)/span
                                # Trust the new seed until close to the observed gap.
                                if reacquire and u < 1./3:
                                    fade_to_gap(out[earlier], revised, size, 3.*u)
                                    continue
                                mix = 1. if reacquire else (u-.20)/.60
                                mix = min(1.,max(0.,mix))
                                out[earlier].lerp_(revised, mix*mix*(3-2*mix))
                                if flash:
                                    active = bridge_flash(images[earlier], out[earlier], revised, size)
                                    if not active and (earlier-dark_gap)*d < 0:
                                        flash = False
                    elif error >= disagreement_threshold:
                        report['rejected'].append(t)
                    if correct or error < disagreement_threshold:
                        last=t
                        dark_gap = None
                out[t].copy_(predicted)
                progress.update(1)
            stream.close()
        anchor = original_anchor
        repair_start = time.perf_counter()
        restore_windows(restore, images, seeds, out, indices, rows, windows, best, report,
                        mm.throw_exception_if_processing_interrupted, upper_priority)
        for start,stop,support,excess in repairs:
            report.setdefault('pruned_backfill', {})[start] = prune_backfill(out,start,stop,support,excess)
        report['repair_seconds'] = round(time.perf_counter()-repair_start, 3)
        if protect_foreground:
            # Harden only the pre-composite matte. Keep the original overlay's
            # guard, scaling, spatial falloff and bottom fill entirely intact.
            for chunk in out.split(8):
                mm.throw_exception_if_processing_interrupted()
                x = ((chunk - .12) / .48).clamp_(0,1)
                chunk.copy_(x.square() * (3 - 2*x))
            report['solid_ramp'] = [.12, .60]
            if blocked:
                fade_whiteout(images, out, windows, blocked, report)
        return finish(out,anchor,quality)


NODE_CLASS_MAPPINGS = {"GiftAdaptiveMattingV2": GiftAdaptiveMattingV2}
NODE_DISPLAY_NAME_MAPPINGS = {"GiftAdaptiveMattingV2":"自适应视频抠像 V2｜MatAnyone2"}
