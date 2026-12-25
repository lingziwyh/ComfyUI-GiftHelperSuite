"""Conservative correction of a fast near-camera occlusion at a known shot cut.

The original masks are retained everywhere except for the supported moving
region in the upper half. No image colours are copied between shots.
"""
import cv2
import numpy as np

_W, _H = 192, 128


def _upper(a):
    return cv2.resize(a[:len(a)//2], (_W, _H), interpolation=cv2.INTER_AREA)


def _shape(m):
    region = m[:round(.82*_H), _W//12:-_W//12] > .78
    return region.mean(), ((region.sum(axis=0) > .025*_H).mean())


def _signature(image):
    rgb = np.clip(_upper(image[:, :, :3])*255.+.5, 0, 255).astype(np.uint8)
    y = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if y.max() < 16 or y.min() > 240 or y.std() < 7.:
        return None
    hist = cv2.calcHist([rgb], [0,1,2], None, [10]*3, [0,256]*3)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    texture = np.abs(cv2.Laplacian(y,cv2.CV_32F)).mean()
    return lab, hist / (_W*_H), texture


def _delta(a, b):
    distance = np.linalg.norm(a[0]-b[0], axis=2)
    return (distance>28).mean(), np.minimum(a[1],b[1]).sum()


def _region(lab, background, seed):
    diff = np.linalg.norm(lab-background,axis=2)
    cover = (diff>22).astype(np.uint8)
    for mode,d in ((cv2.MORPH_CLOSE,7),(cv2.MORPH_OPEN,5)):
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(d,d))
        cover = cv2.morphologyEx(cover,mode,kernel)
    n, cc, boxes, _ = cv2.connectedComponentsWithStats(cover,8)
    if n < 2:
        return None
    best = 1+int(boxes[1:,4].argmax())
    if boxes[best,2] < .73*_W:
        return None
    sel = cc == best
    overlap = np.count_nonzero(sel&seed)/max(1,np.count_nonzero(seed))
    if overlap < .72:
        return None
    # Reserve edge softness and small real gaps; only fill tiny residual pinholes.
    near_full = sel.mean() > .90
    n, cc, boxes, _ = cv2.connectedComponentsWithStats((~sel).astype(np.uint8),8)
    for j,(x,y,w,h,area) in enumerate(boxes[1:],1):
        internal = x>0 and y>0 and x+w<_W and y+h<_H
        if area < .016*_H*_W and (internal or (near_full and area<.010*_H*_W)):
            block=sel[y:y+h,x:x+w]
            block[cc[y:y+h,x:x+w]==j] = True
    return sel


def _sweep(images, masks, cut, prev_cut, next_cut):
    # A wide, established foreground disappears from *both* sides of a cut.
    if cut-prev_cut<10 or next_cut-cut<4:
        return None
    upper = {j:_upper(masks[j]) for j in range(cut-5,cut+1)}
    geom = {j:_shape(x) for j,x in upper.items()}
    start = None
    for j in range(cut-3,cut):
        if (all(.045<geom[t][0]<.40 and geom[t][1]>.65 for t in (j-2,j-1))
                and all(geom[t][0]<.035 and geom[t][1]<.22 for t in range(j,cut+1))):
            start=j
            break
    if start is None:
        return None

    # Learn a local background from the steadier frames before the crossing.
    begin=max(prev_cut,start-8)
    sig={j:_signature(images[j]) for j in range(begin,cut+1)}
    if any(v is None for v in sig.values()):
        return None
    history=[_delta(sig[j-1],sig[j]) for j in range(begin+1,start-1)]
    if np.median(history,axis=0)[0]>.21 or np.median(history,axis=0)[1]<.79:
        return None
    changed,shared=np.asarray([_delta(sig[j-1],sig[j]) for j in range(start,cut+1)]).T
    texture=np.median([sig[j][2] for j in range(begin,start)])
    if (texture<5 or min(shared)<.38 or max(shared)>.89
            or min(changed)<.20 or changed[-1]<.48 or changed[-1]-changed[0]<.13
            or min(np.diff(changed))<-.09 or max(sig[j][2] for j in range(start,cut+1))>.74*texture):
        return None
    background=np.median([sig[j][0] for j in range(begin,start-4)],axis=0)
    seed=upper[start-1]>.78
    seed[round(.82*_H):] = False
    layers={}
    for j in range(start,cut+1):
        result=_region(sig[j][0],background,seed)
        if result is None:
            return None
        area=result.mean()
        if j==start and not .28<area<.86:
            return None
        if j>start and area < seed.mean()-.04:
            return None
        layers[j]=result
        seed=result
    if seed.mean()<.72 or seed.mean()-layers[start].mean()<.12:
        return None

    # Allow at most one continuing frame beyond the cut, as a soft release.
    after = _signature(images[cut+1])
    if after is not None and after[2]<.64*texture and _shape(_upper(masks[cut+1]))[0]<.035:
        change,common = _delta(sig[cut],after)
        if .32 < change < .93 and .38 < common < .88:
            last=_region(after[0],background,seed)
            if last is not None and last.mean()>.72:
                layers[cut+1]=last
    return layers, dict(cut=cut, start=start, end=max(layers),
                        changed=[round(float(s),3) for s in changed],
                        shared=[round(float(s),3) for s in shared],
                        areas=[round(float(r.mean()),3) for r in layers.values()])


def repair_sweep(images,masks,cuts):
    """Return input masks unless a brief, well-supported sweep is detected."""
    if images.shape[:3]!=masks.shape or images.ndim!=4 or masks.ndim!=3:
        raise ValueError("Expected matching image and matte batches")
    n,h,w=masks.shape
    boundaries=[0]+[int(t) for t in cuts]+[n]
    if any(a>=b for a,b in zip(boundaries,boundaries[1:])):
        raise ValueError("Expected strictly increasing shot starts without frame zero")
    report={"active":False,"repaired":[],"events":[]}
    output=masks
    for prev,cut,end in zip(boundaries,boundaries[1:],boundaries[2:]):
        hit=_sweep(images,masks,cut,prev,end)
        if hit is None:
            continue
        regions,details=hit
        if output is masks:
            output=masks.copy()
        report["active"]=True
        report["events"].append(details)
        y=np.arange(h//2,dtype=np.float32)/(h//2)
        fade=np.clip((1-y)/.15,0,1)
        fade=fade*fade*(3-2*fade)
        for t,region in regions.items():
            # Fade the last two supported masks; stop before the next stable view.
            u=min(1.,(max(regions)+1-t)/2.7)
            strength=u*u*(3-2*u)
            soft=cv2.GaussianBlur(region.astype(np.float32),(9,9),1.5)
            alpha=cv2.resize(soft,(w,h//2),interpolation=cv2.INTER_LINEAR)
            alpha*=(fade*strength)[:,None]
            dest=output[t,:h//2]
            np.maximum(dest,alpha,out=dest)
            report['repaired'].append(t)
    return output, report
