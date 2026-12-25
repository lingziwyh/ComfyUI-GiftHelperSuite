"""Source-space importance shared by both 3D compositing presets."""
from functools import lru_cache

import cv2
import numpy as np


@lru_cache(maxsize=16)
def importance(enabled, size):
    if not enabled:
        return None
    w,h = size
    # A common top fade in source coordinates. Output scaling and edge
    # feathering belong exclusively to the compositor.
    y = (np.arange(h, dtype=np.float32)+.5)/h
    weight = np.broadcast_to(np.maximum(1.-2.*y[:,None],0.), (h,w))
    return weight


def area(mask,weight):
    if weight is None:
        return float(mask.mean())
    return float(np.sum(mask*weight)/max(1e-6,float(weight.sum())))


def ratio(num,den,weight):
    if weight is None:
        return float(num.sum()/max(1.,float(den.sum())))
    return float((num*weight).sum()/max(1.,float((den*weight).sum())))


def disagreement(track, candidate, weights):
    mismatch = ((track<.2)&(candidate>.9)) | ((track>.8)&(candidate<.1))
    interior = cv2.erode(mismatch.astype(np.uint8),np.ones((3,3),np.uint8))
    union = (track>.5)|(candidate>.5)
    return float((interior*weights).sum()) / max(1.,float((union*weights).sum()),
                                                    .005*float(weights.sum()))
